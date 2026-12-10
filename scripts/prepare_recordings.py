"""Cut the recordings used in the paper from LibriSpeech and write data/recordings.npz.

The file is already in the repository, so this script is needed only to rebuild it. It reads the recordings listed in
data/recordings.csv from the test-clean subset (https://www.openslr.org/12): the part from 0.5 s to 2.5 s of each
utterance, resampled from 16 kHz to 8 kHz and scaled to the peak value 0.95.

Usage: python scripts/prepare_recordings.py PATH_TO/LibriSpeech/test-clean     (needs the package soundfile)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile
from scipy.signal import resample_poly

DATA = Path(__file__).resolve().parents[1] / "data"
RATE = 16000


def read(path: Path) -> np.ndarray:
    samples, rate = soundfile.read(path, start=RATE // 2, stop=RATE // 2 + 2 * RATE, dtype="float64")
    if rate != RATE:
        raise ValueError(f"{path}: sampling rate {rate}")
    samples = resample_poly(samples, 1, 2)
    return 0.95 * samples / np.max(np.abs(samples))


def main() -> None:
    root = Path(sys.argv[1])
    recordings = {}
    for utterance in pd.read_csv(DATA / "recordings.csv", dtype=str).utterance:
        speaker, chapter, _ = utterance.split("-")
        recordings[utterance] = read(root / speaker / chapter / f"{utterance}.flac")
    np.savez_compressed(DATA / "recordings.npz", **recordings)
    print(f"wrote {len(recordings)} recordings")


if __name__ == "__main__":
    main()
