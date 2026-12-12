import argparse
import librosa
import numpy    as np
import pandas   as pd

from pathlib    import Path
from tqdm       import tqdm

TARGET_SR  = 8_000
FRAME_MS   = 32
FRAME_SAMP = int(TARGET_SR * FRAME_MS / 1000)
N_MELS     = 20
FMIN       = 0.0
FMAX       = TARGET_SR / 2
EPS        = 1e-8

SPLIT_DIRS = {
    "timit_train": "train",
    "timit_val":   "val",
    "timit_test":  "test",
}

def compute_log_mel(y: np.ndarray) -> np.ndarray:
    mel_basis = librosa.filters.mel(
        sr=TARGET_SR, n_fft=FRAME_SAMP, n_mels=N_MELS,
        fmin=FMIN, fmax=FMAX, norm=None
    )
    n_frames  = len(y) // FRAME_SAMP
    y_trimmed = y[: n_frames * FRAME_SAMP]
    frames    = y_trimmed.reshape(n_frames, FRAME_SAMP)
    fft_mag   = np.abs(np.fft.rfft(frames, n=FRAME_SAMP, axis=1)) ** 2
    mel_en    = fft_mag @ mel_basis.T
    log_mel   = np.log(mel_en + EPS)
    return log_mel.astype(np.float32)

def process_file(wav_path: Path, split: str) -> pd.DataFrame | None:
    try:
        y, _ = librosa.load(wav_path, sr=TARGET_SR, mono=True)
    except Exception as e:
        print(f"  [WARN] Could not load {wav_path}: {e}")
        return None

    log_mel  = compute_log_mel(y)
    n_frames = log_mel.shape[0]
    if n_frames == 0:
        return None

    frame_idx = np.arange(n_frames)
    start_s   = frame_idx * (FRAME_MS / 1000.0)

    file_id = f"{wav_path.parent.name}/{wav_path.stem}"

    df = pd.DataFrame(log_mel, columns=[f"energy_{i}" for i in range(N_MELS)])
    df.insert(0, "start_s",   start_s.astype(np.float32))
    df.insert(0, "frame_idx", frame_idx)
    df.insert(0, "file_id",   file_id)
    df.insert(0, "split",     split)
    df["label"] = 1

    cols = ["split", "file_id", "frame_idx", "start_s", "label"] + \
           [f"energy_{i}" for i in range(N_MELS)]
    return df[cols]

def main():
    parser = argparse.ArgumentParser(description="TIMIT feature extraction pipeline")
    parser.add_argument(
        "--corpus", required=True,
        help="Root dir containing timit_train/, timit_val/, timit_test/"
    )
    parser.add_argument("--out_dir", required=True, help="Output directory for CSV")
    args = parser.parse_args()

    corpus_root = Path(args.corpus)
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = [d for d in SPLIT_DIRS if not (corpus_root / d).is_dir()]
    if missing:
        raise SystemExit(
            f"Missing expected folders in corpus root: {missing}\n"
            f"Expected: {list(SPLIT_DIRS.keys())}"
        )

    all_frames = []

    for folder_name, split_label in SPLIT_DIRS.items():
        split_root = corpus_root / folder_name
        wav_files = sorted(split_root.rglob("*.wav"))

        wav_files += sorted(split_root.rglob("*.WAV"))
        wav_files  = sorted(set(wav_files))

        if not wav_files:
            print(f"[WARN] No WAV files found under {split_root}")
            continue

        print(f"\n{split_label}: {len(wav_files)} recordings in {split_root}")

        for wav_path in tqdm(wav_files, desc=f"  {split_label}"):
            df = process_file(wav_path, split_label)
            if df is not None:
                all_frames.append(df)

    if not all_frames:
        raise SystemExit("No data extracted — check --corpus path")

    full_df  = pd.concat(all_frames, ignore_index=True)
    out_path = out_dir / "T.csv"
    full_df.to_csv(out_path, index=False)

    print(f"\n- {out_path}  |  {len(full_df):,} total frames  (all label=1)")
    for split_label in ("train", "val", "test"):
        sub = full_df[full_df["split"] == split_label]
        print(f"  {split_label:5s}: {len(sub):,} frames  "
              f"({sub['file_id'].nunique()} speakers/recordings)")

    print("\nDone.")

if __name__ == "__main__":
    main()
