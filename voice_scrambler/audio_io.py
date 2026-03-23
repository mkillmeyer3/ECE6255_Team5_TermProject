"""Audio I/O — WAV file read/write, microphone recording, and scramble processing."""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf

from .permutation import PermutationScheduler
from .scrambler import VoiceScrambler
from .vad import VoiceActivityDetector


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV file and return (mono float64 signal, sample_rate)."""
    audio, sr = sf.read(str(path), dtype="float64", always_2d=True)
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1)
    else:
        audio = audio[:, 0]
    return audio, int(sr)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a mono float64 signal to a WAV file."""
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")


def process_file(
    input_path: str | Path,
    output_path: str | Path,
    n_bands: int,
    key: int,
    perm_rate: Fraction | None,
    descramble: bool = False,
    frame_size: int = 1024,
    vad_threshold: float | None = None,
    pauses_file: str | Path | None = None,
) -> None:
    """Scramble or descramble a WAV file end-to-end."""
    audio, sr = read_wav(input_path)

    # Pad to a full number of blocks so that both scrambler and
    # descrambler operate on identical block boundaries and the VAD
    # sees the same number of blocks (preserving energy per Parseval's).
    n_blocks = (len(audio) + frame_size - 1) // frame_size
    padded = np.zeros(n_blocks * frame_size, dtype=np.float64)
    padded[: len(audio)] = audio

    scrambler = VoiceScrambler(n_bands=n_bands, frame_size=frame_size)
    scheduler = PermutationScheduler(
        n_bands=n_bands, key=key, perm_rate=perm_rate,
        frame_size=frame_size, sample_rate=sr,
    )
    vad = VoiceActivityDetector(
        frame_size=frame_size, sample_rate=sr,
        threshold=vad_threshold, pauses_file=pauses_file,
    )
    vad.precompute(padded)

    result = scrambler.process(
        padded, scheduler, descramble=descramble,
        is_pause_func=lambda fi: vad.is_pause(fi),
    )

    write_wav(output_path, result, sr)
    action = "Descrambled" if descramble else "Scrambled"
    print(f"{action} audio written to {output_path}")


def record_wav(
    output_path: str | Path,
    duration: float,
    sample_rate: int = 16000,
) -> None:
    """Record mono audio from the microphone and save as a WAV file."""
    try:
        import sounddevice as sd
    except ImportError:
        print("ERROR: recording requires the 'sounddevice' package.", file=sys.stderr)
        print("Install it with:  pip install sounddevice", file=sys.stderr)
        sys.exit(1)

    n_samples = int(duration * sample_rate)
    print(f"Recording {duration}s at {sample_rate} Hz... ", end="", flush=True)
    audio = sd.rec(n_samples, samplerate=sample_rate, channels=1, dtype="float64")
    sd.wait()
    print("done.")

    write_wav(output_path, audio[:, 0], sample_rate)
    print(f"Saved recording to {output_path}")
