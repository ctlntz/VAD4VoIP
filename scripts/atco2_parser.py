import argparse
import os
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

TARGET_SR   = 8_000
FRAME_MS    = 32
FRAME_SAMP  = int(TARGET_SR * FRAME_MS / 1000)
N_MELS      = 20
FMIN        = 0.0
FMAX        = TARGET_SR / 2
EPS         = 1e-8

SPEECH_SPEAKERS = {"pilot", "atco"}

def parse_xml(xml_path: Path) -> list[dict]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    segments = []
    for seg in root.iter("segment"):
        label_el = seg.find("speaker_label")
        if label_el is None or label_el.text is None:
            continue
        label_lower = label_el.text.strip().lower()
        is_speech = (
            label_lower == "pilot" or
            any(kw in label_lower for kw in SPEECH_SPEAKERS)
        )
        if not is_speech:
            continue
        start_el = seg.find("start")
        end_el   = seg.find("end")
        if start_el is None or end_el is None:
            continue
        try:
            start = float(start_el.text)
            end   = float(end_el.text)
        except (ValueError, TypeError):
            continue
        if end > start:
            segments.append({"start": start, "end": end})
    return segments

def compute_log_mel(y: np.ndarray, sr: int) -> np.ndarray:
    mel_basis = librosa.filters.mel(
        sr=sr, n_fft=FRAME_SAMP, n_mels=N_MELS,
        fmin=FMIN, fmax=FMAX, norm=None
    )
    n_frames = len(y) // FRAME_SAMP
    y_trimmed = y[: n_frames * FRAME_SAMP]
    frames = y_trimmed.reshape(n_frames, FRAME_SAMP)
    power  = (frames ** 2).mean(axis=1, keepdims=True)
    fft_mag = np.abs(np.fft.rfft(frames, n=FRAME_SAMP, axis=1)) ** 2
    mel_en  = fft_mag @ mel_basis.T
    log_mel = np.log(mel_en + EPS)
    return log_mel.astype(np.float32)

def build_label_array(n_frames: int, speech_segs: list[dict]) -> np.ndarray:
    frame_dur = FRAME_MS / 1000.0
    labels = np.zeros(n_frames, dtype=np.int8)
    for f in range(n_frames):
        midpoint = (f + 0.5) * frame_dur
        for seg in speech_segs:
            if seg["start"] <= midpoint < seg["end"]:
                labels[f] = 1
                break
    return labels

def process_file(wav_path: Path, xml_path: Path) -> pd.DataFrame | None:
    try:
        y, sr = librosa.load(wav_path, sr=TARGET_SR, mono=True)
    except Exception as e:
        print(f"  [WARN] Could not load {wav_path}: {e}")
        return None

    speech_segs = parse_xml(xml_path)
    log_mel     = compute_log_mel(y, TARGET_SR)
    n_frames    = log_mel.shape[0]
    labels      = build_label_array(n_frames, speech_segs)

    frame_idx = np.arange(n_frames)
    start_s   = frame_idx * (FRAME_MS / 1000.0)

    df = pd.DataFrame(log_mel, columns=[f"energy_{i}" for i in range(N_MELS)])
    df.insert(0, "start_s",   start_s.astype(np.float32))
    df.insert(0, "frame_idx", frame_idx)
    df.insert(0, "file_id",   wav_path.stem)
    df["label"] = labels
    cols = ["file_id", "frame_idx", "start_s", "label"] + [f"energy_{i}" for i in range(N_MELS)]
    return df[cols]

def main():
    parser = argparse.ArgumentParser(description="ATCO2 feature extraction pipeline")
    parser.add_argument("--corpus",  required=True,  help="Root directory of ATCO2 corpus")
    parser.add_argument("--out_dir", required=True,  help="Output directory for CSVs")
    parser.add_argument("--train",   type=float, default=0.50)
    parser.add_argument("--val",     type=float, default=0.45)
    parser.add_argument("--test",    type=float, default=0.05)
    parser.add_argument("--seed",    type=int,   default=42)
    args = parser.parse_args()

    assert abs(args.train + args.val + args.test - 1.0) < 1e-6, \
        "train + val + test must sum to 1.0"

    corpus_root = Path(args.corpus)
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(corpus_root.rglob("*.wav"))
    pairs = []
    for wav in wav_files:
        xml = wav.with_suffix(".xml")
        if xml.exists():
            pairs.append((wav, xml))
        else:
            print(f"[WARN] No XML for {wav.name}, skipping")

    print(f"Found {len(pairs)} paired WAV/XML files")
    if not pairs:
        raise SystemExit("No paired files found — check --corpus path")

    random.seed(args.seed)
    random.shuffle(pairs)
    n      = len(pairs)
    n_test = max(1, round(n * args.test))
    n_val  = max(1, round(n * args.val))
    n_train = n - n_val - n_test

    split_pairs = {
        "train": pairs[:n_train],
        "val":   pairs[n_train : n_train + n_val],
        "test":  pairs[n_train + n_val :],
    }
    for k, v in split_pairs.items():
        print(f"  {k:5s}: {len(v)} files")

    all_frames = []
    for split_name, file_pairs in split_pairs.items():
        for wav_path, xml_path in tqdm(file_pairs, desc=f"Processing {split_name}"):
            df = process_file(wav_path, xml_path)
            if df is not None:
                df.insert(0, "split", split_name)
                all_frames.append(df)

    if not all_frames:
        raise SystemExit("No data extracted — check corpus path and XML pairing")

    full_df  = pd.concat(all_frames, ignore_index=True)
    out_path = out_dir / "A.csv"
    full_df.to_csv(out_path, index=False)

    print(f"\n- {out_path}  |  {len(full_df):,} total frames")
    for split_name in ("train", "val", "test"):
        sub = full_df[full_df["split"] == split_name]
        n_speech = (sub["label"] == 1).sum()
        n_sil    = (sub["label"] == 0).sum()
        print(f"  {split_name:5s}: {len(sub):,} frames  (speech={n_speech:,}, silence={n_sil:,})")

    print("\nDone.")

if __name__ == "__main__":
    main()
