"""Voice Activity Detection — energy-based with optional manual pause boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VoiceActivityDetector:
    """Determines whether each STFT frame falls in a speech pause.

    Two modes:
      1. **Automatic** - RMS energy per frame is compared to a threshold.
         For file-mode the threshold can be computed adaptively from the
         entire signal; for real-time a fixed default is used.
      2. **Manual** - A JSON file supplies ``[[start_sec, end_sec], ...]``
         pause intervals.  Manual boundaries take precedence over automatic
         detection when provided.

    Sources
    --------
    - ECE6255 (Time-Domain Methods): Short-time energy is a primary feature 
      for separating voiced/unvoiced speech from background silence.
    - Parseval's Theorem: Framing the signal and calculating the sum of 
      squares in the time domain is proportional to the energy in the frequency domain.
    """

    def __init__(
        self,
        frame_size: int,
        sample_rate: int,
        threshold: float | None,
        pauses_file: str | Path | None,
    ):
        self.frame_size = frame_size
        self.sample_rate = sample_rate
        self.manual_threshold = threshold
        self.threshold: float | None = threshold

        self._manual_pauses: list[tuple[float, float]] | None = None
        if pauses_file is not None:
            self._manual_pauses = self._load_pauses(pauses_file)

        self._frame_energies: np.ndarray | None = None

    @staticmethod
    def _load_pauses(path: str | Path) -> list[tuple[float, float]]:
        with open(path, "r") as f:
            data = json.load(f)
        return [(float(s), float(e)) for s, e in data]

    def _frame_center_time(self, frame_idx: int) -> float:
        sample_center = frame_idx * self.frame_size + self.frame_size / 2
        return sample_center / self.sample_rate

    def _in_manual_pause(self, frame_idx: int) -> bool:
        if self._manual_pauses is None:
            return False
        t = self._frame_center_time(frame_idx)
        return any(s <= t <= e for s, e in self._manual_pauses)

    def precompute(self, audio: np.ndarray) -> None:
        """Analyse the full signal to set an adaptive threshold (file mode).

        Uses non-overlapping blocks of ``frame_size`` to match the
        scrambler's block structure.
        """
        energies: list[float] = []
        pos = 0
        while pos + self.frame_size <= len(audio):
            frame = audio[pos : pos + self.frame_size]
            energies.append(float(np.sqrt(np.mean(frame ** 2))))
            pos += self.frame_size

        self._frame_energies = np.array(energies)

        if self.manual_threshold is None and len(energies) > 0:
            self.threshold = float(np.percentile(self._frame_energies, 20))

    def is_pause(self, frame_idx: int, frame: np.ndarray | None = None) -> bool:
        """Return True if *frame_idx* falls in a speech pause.

        For manual mode, *frame* is ignored.  For automatic mode, either
        the pre-computed energies or a live *frame* array is used.
        """
        if self._manual_pauses is not None:
            return self._in_manual_pause(frame_idx)

        if self._frame_energies is not None:
            if frame_idx < len(self._frame_energies):
                energy = self._frame_energies[frame_idx]
            else:
                return False
        elif frame is not None:
            energy = float(np.sqrt(np.mean(frame ** 2)))
        else:
            return False

        if self.threshold is None:
            self.threshold = 0.01  # fallback for real-time
        return energy < self.threshold

    def get_pause_mask(self, n_frames: int) -> np.ndarray:
        """Return a boolean array of length *n_frames* (True = pause)."""
        return np.array([self.is_pause(i) for i in range(n_frames)])
