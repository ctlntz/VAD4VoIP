import argparse
import numpy        as np
import pandas       as pd
import torch 
import mlp
import CNN_1D       as cnn1d
import CNN_2D       as cnn2d

from pathlib        import Path
from types          import SimpleNamespace
 
CONDITIONS = {
    "timit": "TIMIT",
    "censrec/clean": "clean",
    "censrec/-5dB": "-5 dB",
    "censrec/0dB": "0 dB",
    "censrec/5dB": "5 dB",
    "censrec/10dB": "10 dB",
    "censrec/15dB": "15 dB",
    "censrec/20dB": "20 dB",
    "censrec/close": "Close",
    "censrec/remote": "Remote",
    "atco2": "ATCO2",
}

def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    name = checkpoint["model"]
    if "hidden_sizes" in checkpoint:
        family, label = "mlp", f"MLP {name}"
        model = mlp.MLP(checkpoint["hidden_sizes"])
    elif name.endswith("_2d"):
        base = name.removesuffix("_2d")
        family, label = "cnn2d", f"CNN-2D {base}"
        model = cnn2d.MODELS[base]()
    else:
        base = name.removesuffix("_atco2")
        family = "cnn1d"
        label = f"CNN-1D {base}" + (" + ATCO2 FT" if name.endswith("_atco2") else "")
        model = cnn1d.MODELS[base]()
    model.load_state_dict(checkpoint["state_dict"])
    return family, label, model.to(device).eval(), checkpoint.get("normalization")

def evaluate(family, model, norm, frame, device, args):
    if family == "cnn1d":
        report = cnn1d.evaluate_report(model, frame, norm, device, args)
        acc, recall = "stage1_accuracy", "stage1_speech_recall"
    else:
        module = cnn2d if family == "cnn2d" else mlp
        report = module.evaluate_report(model, frame, device, args)
        acc, recall = "accuracy", "speech_recall"
    return {key: (m[acc], m[recall]) for key, m in report.items()}

def find_checkpoints(paths):
    found = []
    for path in paths:
        found += sorted(path.rglob("*.pt")) if path.is_dir() else [path]
    if not found:
        raise FileNotFoundError("No .pt checkpoints found")
    return found

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VAD checkpoints per condition")
    parser.add_argument("checkpoints", type=Path, nargs="+", help=".pt files or folders to search")
    parser.add_argument("--timit_csv", type=Path, required=True)
    parser.add_argument("--censrec_csv", type=Path, required=True)
    parser.add_argument("--atco2_csv", type=Path, required=True)
    parser.add_argument("--split", choices=["eval", "test"], default="test")
    parser.add_argument("--seed", type=int, default=42, help="same seed as used for training")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out_csv", type=Path, help="optionally save accuracy and recall per condition")
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = cnn1d.build_splits(args)
    frame = splits["combined_eval" if args.split == "eval" else "test"]
 
    rows = []
    for path in find_checkpoints(args.checkpoints):
        family, label, model, norm = load_checkpoint(path, device)
        print(f"evaluating {label} ({path})")
        metrics = evaluate(family, model, norm, frame, device, SimpleNamespace(**vars(args)))
        present = [key for key in CONDITIONS if key in metrics]
        row = {"model": label}
        row.update({CONDITIONS[k]: metrics[k][0] for k in CONDITIONS if k in metrics})
        row["weighted acc"], row["weighted recall"] = metrics["overall"]
        row["unweighted acc"] = float(np.mean([metrics[k][0] for k in present]))
        row["unweighted recall"] = float(np.mean([metrics[k][1] for k in present]))
        row.update({f"{CONDITIONS[k]} recall": metrics[k][1] for k in present})
        rows.append(row)
 
    table = pd.DataFrame(rows).set_index("model")
    missing = [name for key, name in CONDITIONS.items() if name not in table]
    if missing:
        print(f"warning: no data in this split for: {', '.join(missing)}")
 
    columns = [c for c in CONDITIONS.values() if c in table]
    columns += ["weighted acc", "weighted recall", "unweighted acc", "unweighted recall"]
    print(f"\n{args.split.upper()} accuracy per condition [%] (CENSREC: clean, SNR, close, remote)")
    print((table[columns] * 100).to_string(float_format=lambda v: f"{v:.2f}", na_rep="n/a"))
 
    if args.out_csv:
        table.to_csv(args.out_csv)

if __name__ == "__main__":
    main()
