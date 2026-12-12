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
CONTEXT_FRAMES = 5
FRAME_MS = 32
BLOCK_FRAMES = 5  # 160 ms decision window
FEATURE_COLS = [f"energy_{i}" for i in range(NUM_MELS)]
 
STAGE1_THRESHOLD = 0.5
STAGE2_LOW, STAGE2_HIGH = 0.35, 0.65
HOLDOFF_FRAMES = 5  # 160 ms
 
LABEL_SMOOTHING = 0.05
POSITIVE_WEIGHT = 0.57
BETAS = (0.9, 0.999)
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-5
WARMUP_FRACTION = 0.05
 
TIMIT_SPLIT = (0.70, 0.30)          # after holding out one test speaker
CENSREC_SPLIT = (0.55, 0.35, 0.10)  # train / val / test
ATCO2_SPLIT = (0.50, 0.45, 0.05)    # fine-tune / evaluation / test
 
 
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
    atco2 = load_corpus(args.atco2_csv, "atco2")
 
    test_speaker = np.random.default_rng(args.seed).choice(timit["speaker_id"].unique())
    timit_test = timit[timit["speaker_id"] == test_speaker]
    timit_train, timit_val = split_by_speaker(
        timit[timit["speaker_id"] != test_speaker], TIMIT_SPLIT, args.seed
    )
    censrec_train, censrec_val, censrec_test = split_by_speaker(censrec, CENSREC_SPLIT, args.seed + 1)
    atco2_tune, atco2_eval, atco2_test = split_by_speaker(atco2, ATCO2_SPLIT, args.seed + 2)
 
    source_val = pd.concat([timit_val, censrec_val], ignore_index=True)
    return {
        "train": pd.concat([timit_train, censrec_train], ignore_index=True),
        "val": source_val,
        "atco2_tune": atco2_tune,
        "atco2_eval": atco2_eval,
        "combined_eval": pd.concat([source_val, atco2_eval], ignore_index=True),
        "test": pd.concat([timit_test, censrec_test, atco2_test], ignore_index=True),
    }
 
 
def normalization(frame):
    values = frame[FEATURE_COLS].to_numpy(np.float64)
    mean, std = float(values.mean()), float(values.std())
    if not np.isfinite([mean, std]).all() or std < 1e-8:
        raise ValueError(f"Invalid normalization: mean={mean}, std={std}")
    return {"mean": mean, "std": std}
 
 
class CausalWindowDataset(Dataset):
 
    def __init__(self, frame, norm):
        ordered = frame.sort_values(["file_id", "frame_idx"], kind="stable").reset_index(drop=True)
        features = ordered[FEATURE_COLS].to_numpy(np.float32)
        self.features = (features - np.float32(norm["mean"])) / np.float32(norm["std"])
        self.labels = ordered["label"].to_numpy(np.float32)
        files = pd.factorize(ordered["file_id"].astype(str))[0]
        frame_idx = ordered["frame_idx"].to_numpy(np.int64)
 
        valid = np.ones(len(ordered), bool)
        for offset in range(1, CONTEXT_FRAMES):
            ok = np.zeros(len(ordered), bool)
            ok[offset:] = (files[offset:] == files[:-offset]) & (
                frame_idx[offset:] - frame_idx[:-offset] == offset
            )
            valid &= ok
        self.end_indices = np.flatnonzero(valid)
        if not len(self.end_indices):
            raise ValueError("No complete 5-frame windows in this split")
        self.file_ids = files[self.end_indices]
 
    def __len__(self):
        return len(self.end_indices)
 
    def __getitem__(self, index):
        end = self.end_indices[index]
        x = torch.from_numpy(self.features[end - CONTEXT_FRAMES + 1 : end + 1])
        return x, torch.tensor(self.labels[end])
 
 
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
 
 
class CBNR(nn.Sequential):
 
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )
 
 
class CNN1D(nn.Module):
 
    def __init__(self, channels, hidden, kernel_sizes=None, extra_hidden=(), dropout=0.0):
        super().__init__()
        self.frozen_backbone = False
        kernel_sizes = kernel_sizes or (3,) * len(channels)
        layers, in_channels, width = [], CONTEXT_FRAMES, NUM_MELS
        for stage, (out_channels, k) in enumerate(zip(channels, kernel_sizes)):
            layers.append(CBNR(in_channels, out_channels, k))
            if stage < 2:
                layers.append(nn.MaxPool1d(2, 2))
                width //= 2
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
 
        head = [nn.Flatten(), nn.Linear(channels[-1] * width, hidden), nn.ReLU(inplace=True)]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        previous = hidden
        for size in extra_hidden:
            head += [nn.Linear(previous, size), nn.ReLU(inplace=True)]
            if dropout > 0:
                head.append(nn.Dropout(dropout / 2))
            previous = size
        head += [nn.Linear(previous, 1), nn.Sigmoid()]
        self.classifier = nn.Sequential(*head)
        self._init_weights()
 
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
 
    def train(self, mode=True):
        super().train(mode)
        if self.frozen_backbone:
            self.features.eval()
        return self
 
    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(-1)
 
 
class Small1D(CNN1D):
 
    def __init__(self):
        super().__init__(channels=(8, 16), hidden=16)
 
 
class Medium1D(CNN1D):
 
    def __init__(self):
        super().__init__(channels=(12, 24, 32), hidden=24, dropout=0.10)
 
 
class Large1D(CNN1D):
 
    def __init__(self):
        super().__init__(channels=(16, 32, 48, 64), hidden=32, dropout=0.15)
 
 
class Reference1D(CNN1D):
 
    def __init__(self):
        super().__init__(
            channels=(64, 128, 256, 384, 384),
            hidden=384,
            kernel_sizes=(5, 3, 3, 3, 3),
            extra_hidden=(128,),
            dropout=0.25,
        )
 
 
MODELS = {"small": Small1D, "medium": Medium1D, "large": Large1D, "ref": Reference1D}
BEST_CONFIGS = {
    "ref":    {"lr": 1e-3, "gamma": 1.0, "w_speech": 1.0, "clip_grad": 0.25},
    "large":  {"lr": 1e-3, "gamma": 1.0, "w_speech": 1.0, "clip_grad": 0.375},
    "medium": {"lr": 1e-3, "gamma": 1.0, "w_speech": 1.0, "clip_grad": 1.0},
    "small":  {"lr": 1e-3, "gamma": 1.0, "w_speech": 1.5, "clip_grad": 0.5},
}
 
 
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
 
 
def count_macs(model):
    total = 0
 
    def hook(module, inputs, output):
        nonlocal total
        if isinstance(module, nn.Conv1d):
            total += output.numel() * module.kernel_size[0] * module.in_channels // module.groups
        else:
            total += output.numel() * module.in_features
 
    hooks = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, CONTEXT_FRAMES, NUM_MELS, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return total
 
 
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
# Postprocessing and metrics
# --------------------------------------------------------------------------

 
def recording_spans(file_ids):
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(file_ids)) + 1, [len(file_ids)]])
    return list(zip(bounds[:-1], bounds[1:]))
 
 
def causal_window(values, width=BLOCK_FRAMES):
    cumulative = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    idx = np.arange(1, len(values) + 1)
    start = np.maximum(idx - width, 0)
    return cumulative[idx] - cumulative[start], idx - start
 
 
def apply_holdoff(decisions, hold=HOLDOFF_FRAMES):
    held, remaining = np.zeros_like(decisions), 0
    for i, d in enumerate(decisions):
        if d:
            held[i], remaining = 1, hold
        elif remaining:
            held[i], remaining = 1, remaining - 1
    return held
 
 
def stage1_decisions(probabilities, file_ids):
    decisions = np.zeros(len(probabilities), np.int8)
    for start, end in recording_spans(file_ids):
        hard = probabilities[start:end] >= STAGE1_THRESHOLD
        votes, length = causal_window(hard)
        decisions[start:end] = apply_holdoff((votes * 2 > length).astype(np.int8))
    return decisions
 
 
def stage2_decisions(probabilities, file_ids):
    decisions = np.zeros(len(probabilities), np.int8)
    for start, end in recording_spans(file_ids):
        sums, length = causal_window(probabilities[start:end])
        state = 0
        for i, mean in enumerate(sums / length):
            if not state and mean > STAGE2_HIGH:
                state = 1
            elif state and mean < STAGE2_LOW:
                state = 0
            decisions[start + i] = state
    return decisions
 
 
def block_metrics(decisions, labels, file_ids):
    predictions, targets = [], []
    for start, end in recording_spans(file_ids):
        sums, length = causal_window(labels[start:end])
        full = length == BLOCK_FRAMES
        targets.append(sums[full] * 2 > BLOCK_FRAMES)
        predictions.append(decisions[start:end][full].astype(bool))
    targets, predictions = np.concatenate(targets), np.concatenate(predictions)
    if not len(targets):
        return float("nan"), float("nan")
    accuracy = float((targets == predictions).mean())
    recall = float(predictions[targets].mean()) if targets.any() else float("nan")
    return accuracy, recall
 
 
@torch.no_grad()
def predict(model, dataset, device, args):
    model.eval()
    outputs, labels = [], []
    for x, y in make_loader(dataset, args):
        outputs.append(model(x.to(device)).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(outputs), np.concatenate(labels).astype(np.int8)
 
 
def evaluate(model, dataset, device, args):
    probabilities, labels = predict(model, dataset, device, args)
    s1_acc, s1_recall = block_metrics(stage1_decisions(probabilities, dataset.file_ids), labels, dataset.file_ids)
    s2_acc, s2_recall = block_metrics(stage2_decisions(probabilities, dataset.file_ids), labels, dataset.file_ids)
    return {
        "stage1_accuracy": s1_acc,
        "stage1_speech_recall": s1_recall,
        "stage2_accuracy": s2_acc,
        "stage2_speech_recall": s2_recall,
    }
 
 
def evaluate_report(model, frame, norm, device, args):
    report = {"overall": evaluate(model, CausalWindowDataset(frame, norm), device, args)}
    for (dataset, subset), part in frame.groupby(["dataset", "subset"]):
        key = dataset if dataset == subset else f"{dataset}/{subset}"
        report[key] = evaluate(model, CausalWindowDataset(part, norm), device, args)
    return report
 
 
def selection_score(metrics):
    return metrics["stage1_accuracy"] + 1e-3 * metrics["stage1_speech_recall"]
 
 
# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
 
 
def train_epoch(model, loader, optimizer, loss_fn, device, clip_grad, scheduler=None):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * len(x)
    return total / len(loader.dataset)
 
 
def fit(model, train_ds, val_ds, optimizer, loss_fn, device, args, config, epochs,
        epoch_scheduler=None, batch_scheduler=None, tag=""):
    loader = make_loader(train_ds, args, shuffle=True)
    best_score, best_state, stale, history = -float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, loader, optimizer, loss_fn, device, config["clip_grad"], batch_scheduler)
        if epoch_scheduler is not None:
            epoch_scheduler.step()
        metrics = evaluate(model, val_ds, device, args)
        score = selection_score(metrics)
        history.append({"epoch": epoch, "train_loss": loss, "lr": optimizer.param_groups[0]["lr"], **metrics})
        print(f"{tag} epoch {epoch:03d} loss={loss:.5f} "
              f"val acc={metrics['stage1_accuracy']:.4f} recall={metrics['stage1_speech_recall']:.4f}")
        if score > best_score + 1e-6:
            best_score, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"{tag} early stopping after epoch {epoch}")
                break
    model.load_state_dict(best_state)
    return pd.DataFrame(history)
 
 
def train_base(name, splits, device, args, config):
    model = MODELS[name]().to(device)
    norm = normalization(splits["train"])
    train_ds = CausalWindowDataset(splits["train"], norm)
    val_ds = CausalWindowDataset(splits["val"], norm)
 
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], betas=BETAS, weight_decay=WEIGHT_DECAY)
    div_factor = 25.0
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config["lr"],
        epochs=args.epochs,
        steps_per_epoch=len(make_loader(train_ds, args)),
        pct_start=WARMUP_FRACTION,
        anneal_strategy="cos",
        div_factor=div_factor,
        final_div_factor=config["lr"] / (div_factor * ETA_MIN),
    )
    loss_fn = SpeechFocalBCE(config["w_speech"], config["gamma"])
    history = fit(model, train_ds, val_ds, optimizer, loss_fn, device, args, config,
                  args.epochs, batch_scheduler=scheduler, tag=name)
    return model, norm, history
 
 
def fine_tune(name, base_model, norm, splits, device, args, config):
    model = copy.deepcopy(base_model)
    for p in model.features.parameters():
        p.requires_grad = False
    model.frozen_backbone = True
 
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.fine_tune_lr, betas=BETAS, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.fine_tune_epochs, eta_min=ETA_MIN)
    loss_fn = SpeechFocalBCE(config["w_speech"], config["gamma"])
    history = fit(model, CausalWindowDataset(splits["atco2_tune"], norm),
                  CausalWindowDataset(splits["val"], norm), optimizer, loss_fn, device, args,
                  config, args.fine_tune_epochs, epoch_scheduler=scheduler, tag=f"{name}-ft")
    return model, history
 
 
# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
 
 
def precision_map(model):
    return {
        key: "ap_fixed<16,6>" if (tensor.abs() >= 0.25).float().mean() > 0.5 else "ap_fixed<8,-1>"
        for key, tensor in model.state_dict().items()
        if tensor.is_floating_point()
    }
 
 
class ProbabilityOutput(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
 
    def forward(self, x):
        return self.model(x).unsqueeze(-1)
 
 
def export(model, name, norm, config, metrics, out_dir):
    model.eval()
    checkpoint = {"model": name, "state_dict": model.state_dict(), "normalization": norm, "config": config}
    torch.save(checkpoint, out_dir / f"{name}.pt")
 
    onnx_path = out_dir / f"{name}.onnx"
    try:
        torch.onnx.export(
            ProbabilityOutput(copy.deepcopy(model).cpu()),
            torch.zeros(1, CONTEXT_FRAMES, NUM_MELS),
            str(onnx_path),
            input_names=["log_mel_context"],
            output_names=["speech_probability"],
            opset_version=11,
            dynamo=False,
        )
    except Exception as error:
        print(f"ONNX export skipped: {error}")
        onnx_path = None
 
    metadata = {
        "model": name,
        "input_shape": [1, CONTEXT_FRAMES, NUM_MELS],
        "input_layout": "batch, frame (oldest to newest), mel_bin",
        "frame_ms": FRAME_MS,
        "context_ms": CONTEXT_FRAMES * FRAME_MS,
        "prediction_target": "newest input frame",
        "normalization": {"type": "global scalar z-score", **norm},
        "stage1": {"threshold": STAGE1_THRESHOLD, "vote_frames": BLOCK_FRAMES, "holdoff_frames": HOLDOFF_FRAMES},
        "stage2": {"mean_frames": BLOCK_FRAMES, "theta_low": STAGE2_LOW, "theta_high": STAGE2_HIGH},
        "parameters": count_parameters(model),
        "macc_per_frame": count_macs(model),
        "precision": precision_map(model),
        "config": config,
        "onnx": str(onnx_path) if onnx_path else None,
        "metrics": metrics,
    }
    with (out_dir / f"{name}_metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)
 
 
# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
 
def parse_args():
    parser = argparse.ArgumentParser(description="Train and export CNN-1D VAD models")
    parser.add_argument("--timit_csv", type=Path, required=True)
    parser.add_argument("--censrec_csv", type=Path, required=True)
    parser.add_argument("--atco2_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, help="override best config, in [1e-4, 1e-3]")
    parser.add_argument("--gamma", type=float, help="override best config, in [1, 2]")
    parser.add_argument("--w_speech", type=float, help="override best config, in [1, 2]")
    parser.add_argument("--clip_grad", type=float, help="override best config")
    parser.add_argument("--fine_tune_epochs", type=int, default=30)
    parser.add_argument("--fine_tune_lr", type=float, default=1e-4, help="in [1e-5, 1e-4]")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
 
    if args.lr is not None and not 1e-4 <= args.lr <= 1e-3:
        parser.error("--lr must be in [1e-4, 1e-3]")
    if not 1e-5 <= args.fine_tune_lr <= 1e-4:
        parser.error("--fine_tune_lr must be in [1e-5, 1e-4]")
    return args
 
 
def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = build_splits(args)
    report_splits = ("val", "atco2_eval", "combined_eval", "test")
 
    for name in MODELS if args.model == "all" else (args.model,):
        set_seed(args.seed)
        out_dir = args.out_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)
        config = dict(BEST_CONFIGS[name])
        config.update({k: getattr(args, k) for k in config if getattr(args, k) is not None})
        print(f"{name}: {config}")
 
        model, norm, history = train_base(name, splits, device, args, config)
        history.to_csv(out_dir / "history.csv", index=False)
        results = {"base": {s: evaluate_report(model, splits[s], norm, device, args) for s in report_splits}}
        export(model, name, norm, config, results["base"], out_dir)
 
        if name != "ref":  # Reference-1D is too large to fine-tune on ATCO2
            tuned, history = fine_tune(name, model, norm, splits, device, args, config)
            history.to_csv(out_dir / "fine_tune_history.csv", index=False)
            results["fine_tuned"] = {s: evaluate_report(tuned, splits[s], norm, device, args) for s in report_splits}
            export(tuned, f"{name}_atco2", norm, config, results["fine_tuned"], out_dir)
 
        with (out_dir / "results.json").open("w") as f:
            json.dump(results, f, indent=2)
        for stage, splits_metrics in results.items():
            print(f"{name} {stage}: " + ", ".join(
                f"{s} acc={m['overall']['stage1_accuracy']:.4f}" for s, m in splits_metrics.items()))
 
 
if __name__ == "__main__":
    main()
 
