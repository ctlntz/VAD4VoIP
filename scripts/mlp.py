import argparse
import copy
import json
import random
from pathlib import Path
 
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
 
NUM_MELS = 20
WINDOW_FRAMES = 5
FRAME_MS = 32
FEATURE_COLS = [f"energy_{i}" for i in range(NUM_MELS)]
THRESHOLD = 0.5
 
LABEL_SMOOTHING = 0.05
POSITIVE_WEIGHT = 0.57
BETAS = (0.9, 0.999)
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-5
WARMUP_FRACTION = 0.05
 
TIMIT_SPLIT = (0.70, 0.30)          # after holding out one test speaker
CENSREC_SPLIT = (0.55, 0.35, 0.10)  # train / val / test
 
 
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
 
 
# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
 
 
def load_corpus(path, name):
    frame = pd.read_csv(path)
    frame.columns = [str(c).strip().lstrip("﻿") for c in frame.columns]
    if "speaker_id" not in frame and "file_id" in frame:
        frame["speaker_id"] = frame["file_id"]
    missing = sorted({"speaker_id", "file_id", "frame_idx", "label", *FEATURE_COLS} - set(frame))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    if not set(frame["label"].unique()) <= {0, 1}:
        raise ValueError(f"{path}: labels must be binary")
    frame["dataset"] = name
    if "subset" not in frame:
        frame["subset"] = name
    frame["speaker_id"] = name + "::" + frame["speaker_id"].astype(str)
    return frame
 
 
def split_by_speaker(frame, fractions, seed):
    rng = np.random.default_rng(seed)
    dominant = frame.groupby("speaker_id")["subset"].agg(lambda s: s.mode()[0])
    assignment = {}
    for _, speakers in dominant.groupby(dominant):
        names = speakers.index.to_numpy()
        rng.shuffle(names)
        cuts = np.round(np.cumsum(fractions)[:-1] * len(names)).astype(int)
        for part, chunk in enumerate(np.split(names, cuts)):
            assignment.update(dict.fromkeys(chunk, part))
    part_ids = frame["speaker_id"].map(assignment)
    return [frame[part_ids == i].copy() for i in range(len(fractions))]
 
 
def build_splits(args):
    timit = load_corpus(args.timit_csv, "timit")
    censrec = load_corpus(args.censrec_csv, "censrec")
 
    test_speaker = np.random.default_rng(args.seed).choice(timit["speaker_id"].unique())
    timit_test = timit[timit["speaker_id"] == test_speaker]
    timit_train, timit_val = split_by_speaker(
        timit[timit["speaker_id"] != test_speaker], TIMIT_SPLIT, args.seed
    )
    censrec_train, censrec_val, censrec_test = split_by_speaker(censrec, CENSREC_SPLIT, args.seed + 1)
    return {
        "train": pd.concat([timit_train, censrec_train], ignore_index=True),
        "val": pd.concat([timit_val, censrec_val], ignore_index=True),
        "test": pd.concat([timit_test, censrec_test], ignore_index=True),
    }
 
 
class WindowDataset(Dataset):
 
    def __init__(self, frame):
        ordered = frame.sort_values(["file_id", "frame_idx"], kind="stable").reset_index(drop=True)
        self.features = ordered[FEATURE_COLS].to_numpy(np.float32, copy=True)
        labels = ordered["label"].to_numpy(np.float32)
        files = pd.factorize(ordered["file_id"].astype(str))[0]
        frame_idx = ordered["frame_idx"].to_numpy(np.int64)
 
        valid = np.ones(len(ordered), bool)
        for offset in range(1, WINDOW_FRAMES):
            ok = np.zeros(len(ordered), bool)
            ok[offset:] = (files[offset:] == files[:-offset]) & (
                frame_idx[offset:] - frame_idx[:-offset] == offset
            )
            valid &= ok
        self.end_indices = np.flatnonzero(valid)
        if not len(self.end_indices):
            raise ValueError("No complete 5-frame windows in this split")
        votes = np.convolve(labels, np.ones(WINDOW_FRAMES), mode="full")[: len(labels)]
        self.labels = (votes[self.end_indices] * 2 > WINDOW_FRAMES).astype(np.float32)
 
    def __len__(self):
        return len(self.end_indices)
 
    def __getitem__(self, index):
        end = self.end_indices[index]
        x = torch.from_numpy(self.features[end - WINDOW_FRAMES + 1 : end + 1])
        return x, torch.tensor(self.labels[index])
 
 
def make_loader(dataset, args, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )
 
 
# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
 
 
class MLP(nn.Module):
 
    def __init__(self, hidden_sizes, dropout=0.30):
        super().__init__()
        layers, previous = [nn.Flatten()], WINDOW_FRAMES * NUM_MELS
        for size in hidden_sizes:
            layers += [nn.Linear(previous, size), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            previous = size
        layers += [nn.Linear(previous, 1), nn.Sigmoid()]
        self.network = nn.Sequential(*layers)
 
    def forward(self, x):
        return self.network(x).squeeze(-1)
 
 
MODELS = {
    "64-32": (64, 32),
    "64-64": (64, 64),
    "128-64-32": (128, 64, 32),
    "128-128": (128, 128),
    "256-128-64": (256, 128, 64),
    "512-256": (512, 256),
    "512-256-128": (512, 256, 128),
}
BEST_CONFIG = {"lr": 1e-3, "gamma": 1.0, "w_speech": 1.5, "clip_grad": 1.0}
 
 
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
 
 
def count_macs(model):
    return sum(m.in_features * m.out_features for m in model.modules() if isinstance(m, nn.Linear))
 
 
# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
 
 
class SpeechFocalBCE(nn.Module):
 
    def __init__(self, speech_weight, gamma):
        super().__init__()
        if not 1.0 <= speech_weight <= 2.0:
            raise ValueError("w_speech must be in [1, 2]")
        if not 1.0 <= gamma <= 2.0:
            raise ValueError("gamma must be in [1, 2]")
        self.positive_weight = POSITIVE_WEIGHT * speech_weight
        self.gamma = gamma
 
    def forward(self, probabilities, targets):
        p = probabilities.clamp(1e-6, 1 - 1e-6)
        t = targets.float().view_as(p) * (1 - LABEL_SMOOTHING) + 0.5 * LABEL_SMOOTHING
        bce = -(self.positive_weight * t * torch.log(p) + (1 - t) * torch.log1p(-p))
        p_target = p * t + (1 - p) * (1 - t)
        return ((1 - p_target).pow(self.gamma) * bce).mean()
 
 
# --------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------
 
 
@torch.no_grad()
def evaluate(model, dataset, device, args):
    model.eval()
    probabilities = []
    for x, _ in make_loader(dataset, args):
        probabilities.append(model(x.to(device)).cpu().numpy())
    predictions = np.concatenate(probabilities) >= THRESHOLD
    targets = dataset.labels.astype(bool)
    return {
        "accuracy": float((predictions == targets).mean()),
        "speech_recall": float(predictions[targets].mean()) if targets.any() else float("nan"),
    }
 
 
def evaluate_report(model, frame, device, args):
    report = {"overall": evaluate(model, WindowDataset(frame), device, args)}
    for (dataset, subset), part in frame.groupby(["dataset", "subset"]):
        key = dataset if dataset == subset else f"{dataset}/{subset}"
        report[key] = evaluate(model, WindowDataset(part), device, args)
    return report
 
 
def train_epoch(model, loader, optimizer, scheduler, loss_fn, device, clip_grad):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(x)
    return total / len(loader.dataset)
 
 
def train(name, splits, device, args, config):
    model = MLP(MODELS[name]).to(device)
    train_ds, val_ds = WindowDataset(splits["train"]), WindowDataset(splits["val"])
    loader = make_loader(train_ds, args, shuffle=True)
 
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], betas=BETAS, weight_decay=WEIGHT_DECAY)
    div_factor = 25.0
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config["lr"],
        epochs=args.epochs,
        steps_per_epoch=len(loader),
        pct_start=WARMUP_FRACTION,
        anneal_strategy="cos",
        div_factor=div_factor,
        final_div_factor=config["lr"] / (div_factor * ETA_MIN),
    )
    loss_fn = SpeechFocalBCE(config["w_speech"], config["gamma"])
 
    best_score, best_state, stale, history = -float("inf"), None, 0, []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, scheduler, loss_fn, device, config["clip_grad"])
        metrics = evaluate(model, val_ds, device, args)
        score = metrics["accuracy"] + 1e-3 * metrics["speech_recall"]
        history.append({"epoch": epoch, "train_loss": loss, "lr": optimizer.param_groups[0]["lr"], **metrics})
        print(f"{name} epoch {epoch:03d} loss={loss:.5f} "
              f"val acc={metrics['accuracy']:.4f} recall={metrics['speech_recall']:.4f}")
        if score > best_score + 1e-6:
            best_score, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"{name} early stopping after epoch {epoch}")
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)
 
 
# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
 
 
def export(model, name, config, metrics, out_dir):
    torch.save(
        {"model": name, "hidden_sizes": MODELS[name], "state_dict": model.state_dict(), "config": config},
        out_dir / f"mlp_{name}.pt",
    )
    metadata = {
        "model": f"mlp_{name}",
        "hidden_sizes": MODELS[name],
        "dropout": 0.30,
        "input_shape": [1, WINDOW_FRAMES, NUM_MELS],
        "input_layout": "batch, frame (oldest to newest), mel_bin; flattened to 100 features",
        "frame_ms": FRAME_MS,
        "window_ms": WINDOW_FRAMES * FRAME_MS,
        "prediction_target": "majority label of the 5-frame window",
        "normalization": None,
        "threshold": THRESHOLD,
        "parameters": count_parameters(model),
        "macc_per_frame": count_macs(model),
        "config": config,
        "metrics": metrics,
    }
    with (out_dir / f"mlp_{name}_metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)
 
 
# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
 
 
def parse_args():
    parser = argparse.ArgumentParser(description="Train MLP VAD baselines")
    parser.add_argument("--timit_csv", type=Path, required=True)
    parser.add_argument("--censrec_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, help="override best config, in [1e-4, 1e-3]")
    parser.add_argument("--gamma", type=float, help="override best config, in [1, 2]")
    parser.add_argument("--w_speech", type=float, help="override best config, in [1, 2]")
    parser.add_argument("--clip_grad", type=float, help="override best config")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
 
    if args.lr is not None and not 1e-4 <= args.lr <= 1e-3:
        parser.error("--lr must be in [1e-4, 1e-3]")
    return args
 
 
def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = build_splits(args)
 
    for name in MODELS if args.model == "all" else (args.model,):
        set_seed(args.seed)
        out_dir = args.out_dir / f"mlp_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        config = dict(BEST_CONFIG)
        config.update({k: getattr(args, k) for k in config if getattr(args, k) is not None})
        print(f"MLP {name}: {config}")
 
        model, history = train(name, splits, device, args, config)
        history.to_csv(out_dir / "history.csv", index=False)
        results = {s: evaluate_report(model, splits[s], device, args) for s in ("val", "test")}
        export(model, name, config, results, out_dir)
        with (out_dir / "results.json").open("w") as f:
            json.dump(results, f, indent=2)
        print(f"MLP {name} val acc={results['val']['overall']['accuracy']:.4f} "
              f"recall={results['val']['overall']['speech_recall']:.4f} | "
              f"test acc={results['test']['overall']['accuracy']:.4f}")
 
 
if __name__ == "__main__":
    main()
 
