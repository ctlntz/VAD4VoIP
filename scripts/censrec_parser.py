import argparse
import random
import librosa
import numpy    as np
import pandas   as pd

from pathlib    import Path
from tqdm       import tqdm

TARGET_SR   = 8_000
FRAME_MS    = 32
FRAME_SAMP  = int(TARGET_SR * FRAME_MS / 1000)
N_MELS      = 20
FMIN        = 0.0
FMAX        = TARGET_SR / 2
EPS         = 1e-8
SEED        = 42

SNR_FOLDERS = ["N1_SNR-5", "N1_SNR0", "N1_SNR5", "N1_SNR10", "N1_SNR15", "N1_SNR20"]
SNR_PAIRS   = [
    ("N1_SNR-5",  "N1_SNR0"),
    ("N1_SNR5",   "N1_SNR10"),
    ("N1_SNR15",  "N1_SNR20"),
]

TESTB_ROOTS   = ["censrec_testb1", "censrec_testb2", "censrec_testb3", "censrec_testb4"]
CHANNEL_ROOTS = ["censrec_remote", "censrec_close"]

def parse_seg(seg_path: Path) -> list[tuple[float, float]]:
    raw = seg_path.read_text().split()
    samples = []
    for tok in raw:
        tok = tok.strip()
        if tok:
            try:
                samples.append(int(tok))
            except ValueError:
                pass 

    if len(samples) % 2 != 0:
        print(f"  [WARN] Odd token count in {seg_path.name} — dropping last value")
        samples = samples[:-1]

    intervals = []
    for i in range(0, len(samples), 2):
        s_start = samples[i]
        s_end   = samples[i + 1]
        if s_end <= s_start:
            print(f"  [WARN] Inverted pair ({s_start},{s_end}) in {seg_path.name} — skipping")
            continue
        intervals.append((s_start / TARGET_SR, s_end / TARGET_SR))
    return intervals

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
    return np.log(mel_en + EPS).astype(np.float32)

def build_label_array(n_frames: int, speech_segs: list[tuple[float, float]]) -> np.ndarray:
    frame_dur = FRAME_MS / 1000.0
    labels = np.zeros(n_frames, dtype=np.int8)
    for f in range(n_frames):
        mid = (f + 0.5) * frame_dur
        for s, e in speech_segs:
            if s <= mid < e:
                labels[f] = 1
                break
    return labels

def process_file(wav_path: Path, split: str, file_id: str | None = None) -> pd.DataFrame | None:
    seg_path = wav_path.with_suffix(".seg")

    if not seg_path.exists():
        print(f"  [WARN] No .seg for {wav_path.name} — skipping")
        return None

    try:
        y, _ = librosa.load(wav_path, sr=TARGET_SR, mono=True)
    except Exception as e:
        print(f"  [WARN] Could not load {wav_path}: {e}")
        return None

    speech_segs = parse_seg(seg_path)
    log_mel     = compute_log_mel(y)
    n_frames    = log_mel.shape[0]

    if n_frames == 0:
        return None

    labels    = build_label_array(n_frames, speech_segs)
    frame_idx = np.arange(n_frames)
    start_s   = frame_idx * (FRAME_MS / 1000.0)

    fid = file_id or wav_path.stem
    df  = pd.DataFrame(log_mel, columns=[f"energy_{i}" for i in range(N_MELS)])
    df.insert(0, "start_s",   start_s.astype(np.float32))
    df.insert(0, "frame_idx", frame_idx)
    df.insert(0, "file_id",   fid)
    df.insert(0, "split",     split)
    df["label"] = labels

    cols = ["split", "file_id", "frame_idx", "start_s", "label"] + \
           [f"energy_{i}" for i in range(N_MELS)]

    return df[cols]

def split_files_clean(files: list[Path], seed: int) -> dict[str, list[Path]]:
    files = sorted(files)
    random.seed(seed)
    random.shuffle(files)
    n      = len(files)
    n_test = max(1, round(n * 0.05))
    n_val  = max(1, round(n * 0.15))
    n_train = n - n_val - n_test
    return {
        "train": files[:n_train],
        "val":   files[n_train: n_train + n_val],
        "test":  files[n_train + n_val:],
    }

def split_files_channel(files: list[Path], seed: int) -> dict[str, list[Path]]:
    files = sorted(files)
    random.seed(seed)
    random.shuffle(files)
    n       = len(files)
    n_test  = max(1, round(n * 0.05))
    n_val   = max(1, round(n * 0.45))
    n_train = n - n_val - n_test
    return {
        "train": files[:n_train],
        "val":   files[n_train: n_train + n_val],
        "test":  files[n_train + n_val:],
    }

def assign_snr_splits(snr_folder: Path) -> dict[str, list[Path]]:
    files = sorted(snr_folder.glob("*.wav"))
    files += sorted(snr_folder.glob("*.WAV"))
    files  = sorted(set(files))

    train, val, test = [], [], []
    chunk_size = 5
    for i, f in enumerate(files):
        pos = i % chunk_size
        if pos < 2:
            train.append(f)
        elif pos < 4:
            val.append(f)
        else:
            test.append(f)
    return {"train": train, "val": val, "test": test}

def process_testb(testb_root: Path, all_frames: list, stats: dict):
    name = testb_root.name

    clean_dir = testb_root / "clean1"
    if clean_dir.is_dir():
        wav_files = sorted(clean_dir.glob("*.wav")) + sorted(clean_dir.glob("*.WAV"))
        wav_files = sorted(set(wav_files))
        splits = split_files_clean(wav_files, SEED)
        for split_label, files in splits.items():
            for f in tqdm(files, desc=f"  {name}/clean1 [{split_label}]", leave=False):
                fid = f"{name}/clean1/{f.stem}"
                df  = process_file(f, split_label, fid)
                if df is not None:
                    all_frames.append(df)
                    stats[split_label]["frames"] += len(df)
                    stats[split_label]["files"]  += 1
                    stats[split_label]["speech"] += int(df["label"].sum())
    else:
        print(f"  [WARN] {name}/clean1 not found")

    for snr_name in SNR_FOLDERS:
        snr_dir = testb_root / snr_name
        if not snr_dir.is_dir():
            continue
        split_map = assign_snr_splits(snr_dir)
        for split_label, files in split_map.items():
            for f in tqdm(files, desc=f"  {name}/{snr_name} [{split_label}]", leave=False):
                fid = f"{name}/{snr_name}/{f.stem}"
                df  = process_file(f, split_label, fid)
                if df is not None:
                    all_frames.append(df)
                    stats[split_label]["frames"] += len(df)
                    stats[split_label]["files"]  += 1
                    stats[split_label]["speech"] += int(df["label"].sum())


def process_channel(channel_root: Path, all_frames: list, stats: dict):
    name = channel_root.name
    for snr_level in ("high_snr", "low_snr"):
        snr_dir = channel_root / snr_level
        if not snr_dir.is_dir():
            continue

        noise_folders = sorted(d for d in snr_dir.iterdir() if d.is_dir())
        for noise_dir in noise_folders:
            wav_files = sorted(noise_dir.glob("*.wav")) + sorted(noise_dir.glob("*.WAV"))
            wav_files = sorted(set(wav_files))
            if not wav_files:
                continue
            splits = split_files_channel(wav_files, SEED)
            for split_label, files in splits.items():
                for f in tqdm(files, desc=f"  {name}/{snr_level}/{noise_dir.name} [{split_label}]", leave=False):
                    fid = f"{name}/{snr_level}/{noise_dir.name}/{f.stem}"
                    df  = process_file(f, split_label, fid)
                    if df is not None:
                        all_frames.append(df)
                        stats[split_label]["frames"] += len(df)
                        stats[split_label]["files"]  += 1
                        stats[split_label]["speech"] += int(df["label"].sum())

def main():
    parser = argparse.ArgumentParser(description="CENSREC-1C feature extraction pipeline")
    parser.add_argument(
        "--corpus", required=True,
        help="Root dir containing censrec_testb1..4, censrec_remote, censrec_close"
    )
    parser.add_argument("--out_dir", required=True, help="Output directory for CSV")
    args = parser.parse_args()

    corpus_root = Path(args.corpus)
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_frames: list[pd.DataFrame] = []
    stats = {
        "train": {"frames": 0, "files": 0, "speech": 0},
        "val":   {"frames": 0, "files": 0, "speech": 0},
        "test":  {"frames": 0, "files": 0, "speech": 0},
    }

    for tb in TESTB_ROOTS:
        tb_path = corpus_root / tb
        if tb_path.is_dir():
            print(f"\nProcessing {tb} …")
            process_testb(tb_path, all_frames, stats)
        else:
            print(f"[WARN] {tb} not found — skipping")

    for ch in CHANNEL_ROOTS:
        ch_path = corpus_root / ch
        if ch_path.is_dir():
            print(f"\nProcessing {ch} …")
            process_channel(ch_path, all_frames, stats)
        else:
            print(f"[WARN] {ch} not found — skipping")

    if not all_frames:
        raise SystemExit("No data extracted — check --corpus path")

    full_df  = pd.concat(all_frames, ignore_index=True)
    out_path = out_dir / "C.csv"
    full_df.to_csv(out_path, index=False)

    print("\n" + "=" * 60)
    print("CENSREC-1C  —  Extraction Statistics")
    print("=" * 60)
    total_frames  = len(full_df)
    total_speech  = int(full_df["label"].sum())
    total_silence = total_frames - total_speech
    print(f"Total frames  : {total_frames:>10,}")
    print(f"Total speech  : {total_speech:>10,}  ({100*total_speech/total_frames:.1f} %)")
    print(f"Total silence : {total_silence:>10,}  ({100*total_silence/total_frames:.1f} %)")
    print(f"Total files   : {full_df['file_id'].nunique():>10,}")
    print()
    print(f"{'Split':<8} {'Files':>7}  {'Frames':>10}  {'Speech%':>8}  {'Silence%':>9}")
    print("-" * 50)
    for split_label in ("train", "val", "test"):
        sub = full_df[full_df["split"] == split_label]
        nf  = len(sub)
        ns  = int(sub["label"].sum())
        nsi = nf - ns
        sp  = 100 * ns  / nf if nf else 0
        sip = 100 * nsi / nf if nf else 0
        nfiles = sub["file_id"].nunique()
        print(f"{split_label:<8} {nfiles:>7,}  {nf:>10,}  {sp:>7.1f}%  {sip:>8.1f}%")
    print("=" * 60)
    print(f"\n- {out_path}")
    print("Done.")


if __name__ == "__main__":
    main()
