"""Write the audio files of the listening page docs/ from results/speech_signals.npz (16-bit WAV, 8 kHz).

Usage: python scripts/make_audio.py
"""
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
SAMPLING_RATE = 8000


def main() -> None:
    audio = ROOT / "docs" / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    signals = np.load(ROOT / "results" / "speech_signals.npz")
    for test in ("declipping", "packet loss"):
        for sex in ("male", "female"):
            for signal, name in (("clean", "original"), ("observed", "observed"), ("output", "restored")):
                samples = np.clip(signals[f"{test}|{sex}|{signal}"], -1.0, 1.0)
                file = f"{test.replace(' ', '_')}_{sex}_{name}.wav"
                wavfile.write(audio / file, SAMPLING_RATE, np.round(32767 * samples).astype(np.int16))


if __name__ == "__main__":
    main()
