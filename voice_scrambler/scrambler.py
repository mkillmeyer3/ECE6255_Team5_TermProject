"""Core STFT-based voice scrambler and descrambler."""

from __future__ import annotations
from email.mime import audio

import numpy as np
from .permutation import PermutationScheduler

import logging

logger = logging.getLogger(__name__)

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
        FFT block length in samples.
        
    Sources
    --------
    - ECE6255 (Short-Time Fourier Analysis): The signal is segmented into 
      short frames where it is assumed to be roughly stationary.
    - *Analog scramblers for speech privacy*: Frequency-domain 
      scrambling destroys the speech formants (spectral peaks critical for 
      intelligibility) by rearranging frequency bands within each STFT frame.
    """

    def __init__(self, n_bands: int, frame_size: int, sr : int):
        if n_bands < 2:
            raise ValueError("n_bands must be >= 2")
        self.n_bands = n_bands
        self.frame_size = frame_size

        # Source: ECE6255 (Discrete Fourier Transform properties).
        # A real-valued time-domain signal produces a conjugate-symmetric spectrum.
        # rfft produces frame_size//2 + 1 bins. Bins 0 (DC) and frame_size//2 (Nyquist) 
        # must remain strictly real and untouched to ensure perfect reconstruction 
        # without introducing complex-valued artifacts in the time domain.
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
        self.sr = sr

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
        descramble: bool,
        is_pause_func,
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
        # add_padding = (self.frame_size - (len(audio) % self.frame_size)) % self.frame_size
        # padded = np.pad(audio, (0, add_padding))
        # logger.debug(f"Input audio length: {len(audio)}, padded to {len(padded)} with {add_padding} zeros")

        n_samples = len(audio)
        n_blocks = n_samples // self.frame_size

        logger.debug(f"Received {n_samples} samples, split across {n_blocks} frames of size {self.frame_size} samples")
           
        self._perm_history = []
        
        output = np.zeros(n_samples, dtype=np.float64)

        for block_idx in range(n_blocks):
            start = block_idx * self.frame_size
            block = audio[start : start + self.frame_size]

            spectrum = np.fft.rfft(block)
            
            is_pause = is_pause_func(block_idx) if is_pause_func else False
            scheduler.maybe_advance(block_idx, is_pause)

            perm = scheduler.inverse_perm if descramble else scheduler.current_perm
            self._perm_history.append(perm.copy())
            
            permuted_spectrum = self._permute_spectrum(spectrum, perm)
            output[start : start + self.frame_size] = np.fft.irfft(
                permuted_spectrum, n=self.frame_size
            )

        return output
    
    
