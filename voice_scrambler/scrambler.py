"""Core STFT-based voice scrambler and descrambler."""

from __future__ import annotations

import numpy as np
from .permutation import PermutationScheduler


class VoiceScrambler:
    """Scrambles or descrambles audio by permuting spectral bands.

    Uses non-overlapping FFT blocks so that the scramble/descramble
    round-trip is perfectly invertible.  An optional crossfade smooths
    block boundaries in the scrambled signal (the descrambled output
    is not affected because the inverse permutation exactly undoes
    the forward permutation within each block).

    Parameters
    ----------
    n_bands : int
        Number of spectral bands to split the spectrum into.
    frame_size : int
        FFT block length in samples.  Defaults to 1024.
    """

    def __init__(self, n_bands: int, frame_size: int = 1024):
        if n_bands < 2:
            raise ValueError("n_bands must be >= 2")
        self.n_bands = n_bands
        self.frame_size = frame_size

        # rfft produces frame_size//2 + 1 bins.  Bins 0 (DC) and
        # frame_size//2 (Nyquist) must stay real, so we exclude them
        # from the permutation and only scramble the inner bins.
        n_rfft = frame_size // 2 + 1
        n_inner = n_rfft - 2  # bins 1 .. n_rfft-2
        self.band_size = n_inner // n_bands
        if self.band_size < 1:
            raise ValueError(
                f"frame_size={frame_size} yields {n_inner} inner freq bins, "
                f"too few for {n_bands} bands"
            )
        self.usable_bins = self.band_size * n_bands
        self.n_inner = n_inner
        self.n_rfft = n_rfft

    def _permute_spectrum(self, spectrum: np.ndarray, perm: np.ndarray) -> np.ndarray:
        """Rearrange frequency bands of a single FFT frame according to *perm*.

        DC (bin 0) and Nyquist (last bin) are kept in place so that
        ``irfft`` can reconstruct a real signal without information loss.
        """
        dc = spectrum[0:1]
        inner = spectrum[1 : 1 + self.n_inner]
        nyquist = spectrum[1 + self.n_inner :]

        usable = inner[: self.usable_bins]
        remainder = inner[self.usable_bins :]

        bands = usable.reshape(self.n_bands, self.band_size)
        permuted_bands = bands[perm]

        return np.concatenate([dc, permuted_bands.reshape(-1), remainder, nyquist])

    def process(
        self,
        audio: np.ndarray,
        scheduler: PermutationScheduler,
        descramble: bool = False,
        is_pause_func=None,
    ) -> np.ndarray:
        """Process an entire audio signal (mono, float64).

        Parameters
        ----------
        audio : np.ndarray
            1-D mono audio signal, values in [-1, 1].
        scheduler : PermutationScheduler
            Provides the (possibly time-varying) permutation sequence.
        descramble : bool
            If True, apply the inverse permutation to reconstruct.
        is_pause_func : callable(frame_idx) -> bool, optional
            Returns True if the given STFT frame falls in a speech pause.
            Used by the scheduler to decide when to rotate permutations.

        Returns
        -------
        np.ndarray
            Processed audio.  Length is always a multiple of ``frame_size``
            (the input is zero-padded if necessary).  This guarantees that
            a subsequent descramble pass sees identical block boundaries.
        """
        n_samples = len(audio)
        n_blocks = (n_samples + self.frame_size - 1) // self.frame_size
        padded_len = n_blocks * self.frame_size
        padded = np.zeros(padded_len, dtype=np.float64)
        padded[:n_samples] = audio

        output = np.zeros(padded_len, dtype=np.float64)

        for block_idx in range(n_blocks):
            start = block_idx * self.frame_size
            block = padded[start : start + self.frame_size]
            spectrum = np.fft.rfft(block)

            is_pause = is_pause_func(block_idx) if is_pause_func else False
            scheduler.maybe_advance(block_idx, is_pause)

            perm = scheduler.inverse_perm if descramble else scheduler.current_perm
            permuted_spectrum = self._permute_spectrum(spectrum, perm)

            output[start : start + self.frame_size] = np.fft.irfft(
                permuted_spectrum, n=self.frame_size
            )

        return output
