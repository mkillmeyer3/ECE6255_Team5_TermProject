"""Seed-based permutation generation with time-varying, pause-aware scheduling."""

from __future__ import annotations

import numpy as np
from fractions import Fraction


class PermutationScheduler:
    """Generates and manages a reproducible sequence of band permutations.

    Both scrambler and descrambler instantiate this class with the same
    parameters so that their permutation sequences stay perfectly in sync.
    """

    def __init__(
        self,
        n_bands: int,
        key: int,
        perm_rate: Fraction | None = None,
        frame_size: int = 1024,
        sample_rate: int = 16000,
    ):
        self.n_bands = n_bands
        self.key = key
        self.perm_rate = perm_rate  # changes per second as a Fraction, None = fixed
        self.frame_size = frame_size
        self.sample_rate = sample_rate

        self._rng = np.random.default_rng(key)
        self._current_perm = self._rng.permutation(n_bands)
        self._inverse_perm = np.argsort(self._current_perm)
        self._last_change_frame: int = 0
        self._pending_change = False

        if perm_rate is not None and perm_rate > 0:
            self._change_interval_sec = Fraction(1) / perm_rate
        else:
            self._change_interval_sec = None  # never change

    @property
    def current_perm(self) -> np.ndarray:
        return self._current_perm

    @property
    def inverse_perm(self) -> np.ndarray:
        return self._inverse_perm

    def _frames_to_seconds(self, n_frames: int) -> float:
        return n_frames * self.frame_size / self.sample_rate

    def maybe_advance(self, frame_idx: int, is_pause: bool) -> bool:
        """Advance the permutation if enough time has elapsed and we are in a pause.

        Returns True if the permutation was changed.
        """
        if self._change_interval_sec is None:
            return False

        elapsed = self._frames_to_seconds(frame_idx - self._last_change_frame)

        if elapsed >= float(self._change_interval_sec):
            self._pending_change = True

        if self._pending_change and is_pause:
            self._current_perm = self._rng.permutation(self.n_bands)
            self._inverse_perm = np.argsort(self._current_perm)
            self._last_change_frame = frame_idx
            self._pending_change = False
            return True

        return False

    def reset(self) -> None:
        """Reset to initial state (for reprocessing the same file)."""
        self._rng = np.random.default_rng(self.key)
        self._current_perm = self._rng.permutation(self.n_bands)
        self._inverse_perm = np.argsort(self._current_perm)
        self._last_change_frame = 0
        self._pending_change = False
