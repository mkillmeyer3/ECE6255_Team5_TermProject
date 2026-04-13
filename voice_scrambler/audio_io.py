"""Audio I/O — WAV file read/write, microphone recording, and scramble processing."""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import logging

from scipy import signal

logger = logging.getLogger(__name__)
logging.getLogger('matplotlib').setLevel(logging.CRITICAL)

from matplotlib.legend_handler import HandlerTuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import soundfile as sf

from .permutation import PermutationScheduler
from .scrambler import VoiceScrambler
from .vad import VoiceActivityDetector

def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """
    Read a WAV file and return (mono float64 signal, sample_rate).

    Parameters
    ----------
    path : str | Path
        Path to audio file

    Returns
    -------
    audiodata : np.ndarray
        Audio data read in
    samplerate : int 
        Sample rate of audio read in
    """
    audio, sr = sf.read(str(path), dtype="float64", always_2d=True)
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1)
    else:
        audio = audio[:, 0]
    return audio, int(sr)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a mono float64 signal to a WAV file."""

    # Normalize and ensure 16 bit range to prevent clipping and maintain compatibility with common audio players
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.99

    sf.write(str(path), audio, sample_rate, subtype="PCM_16")


def process_file(
    input_path: str | Path,
    output_path: str | Path,
    n_bands: int,
    key: int,
    perm_rate: Fraction | None,
    descramble: bool,
    frame_length: float,
    vad_threshold: float | None,
    pauses_file: str | Path | None,
    plot: bool
) -> None:
    """
    Scramble or descramble a WAV file end-to-end. 

    Parameters
    ----------
    input_path : str | Path
        Path to input file
    output_path : str | Path
        Path to output file
    n_bands : int
        Number of spectral bands
    key : int
        RNG key for changing permutations
    perm_rate : Fraction | None
        Rate to change permutations
    descramble : bool
        Flag if decrambling audio file
    frame_length : float
        Frame length in seconds
    vad_threshold : float | None
        Vocal activity detection threshold for determining pauses to change permutation matrix
    pauses_file : str | Path | None
        Optional file of where pauses in vocal activity occur 
    """

    audio, sr = read_wav(input_path)

    frame_size = int(sr*frame_length) 

    # Pad to a full number of blocks so that both scrambler and
    # descrambler operate on identical block boundaries and the VAD
    # sees the same number of blocks (preserving energy per Parseval's).
    add_padding = (frame_size - (len(audio) % frame_size))
    logger.debug(f"Input audio length: {len(audio)}, padded with {add_padding} zeros to fill {int(len(audio)/frame_size)} frames")
    padded = np.pad(audio, (0, add_padding))

    scrambler = VoiceScrambler(n_bands=n_bands, frame_size=frame_size, sr=sr)
    
    hz_per_bin = None # will be used for plotting if enabled
    if plot:
        # Plot the original signal with the frequency bands
        plt.figure()
        _ = plt.specgram(padded, cmap="Greys", Fs=sr)
        plt.title(f"Spectrogram of {input_path}")
        plt.xlabel("Time (s)")
        plt.ylabel("Frequency")

        hz_per_bin = sr / scrambler.frame_size
        colors = plt.cm.Set3(np.linspace(0, 1, scrambler.n_bands)) # type: ignore

        for i in range(scrambler.n_bands):
            start_bin = 1 + (i * scrambler.band_size)
            end_bin = start_bin + scrambler.band_size

            start_hz = start_bin * hz_per_bin
            end_hz = end_bin * hz_per_bin

            plt.axhspan(start_hz, end_hz, color=colors[i], alpha=0.2, label=f"Band {i+1}")

        plt.legend(loc='upper left', bbox_to_anchor=(1, 1), title="Frequency Bands")

        plt.tight_layout()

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
        is_pause_func=vad.is_pause,
    )[:-add_padding] # remove padding

    logger.debug(f"Trimmed {add_padding} padding samples from output, resulting in {len(result)} samples")

    if plot and hz_per_bin is not None:
        # Plot the VAD-detected pauses and permutation changes on top of the spectrogram
        mask = vad.get_pause_mask(int(np.ceil(len(audio)/frame_size)))

        spans = [ ]
        last_frame = False
        start_time = 0 
        end_time = 0
        for i, frame in enumerate(mask):
            if frame:
                if not last_frame:
                    start_time = i*frame_size/sr
            else:
                if last_frame:
                    end_time = (i-1)*frame_size/sr
                    spans.append((start_time, end_time))
            last_frame = frame

        fig, ax = plt.subplots()
        time = np.arange(0, len(audio)/sr, 1/sr)
        signal_handle, = plt.plot(time, audio, label='Voice Signal', color=(23/255,21/255,67/255))
        span_handles = []
        for xmin, xmax in spans:
            span_handles.append(plt.axvspan(xmin, xmax, label='Quiet Zones', color=(179/255,163/255,105/255)))
        ax.legend([(signal_handle,), tuple(span_handles)], ['Voice Signal', 'Quiet Zones'], numpoints=1, handler_map={tuple: HandlerTuple(ndivide=None)})
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.title('Voice Activity Detection')


        plt.figure()
        _ = plt.specgram(result, cmap="Greys", Fs=sr)
        color_matrix = np.array(scrambler._perm_history).T

        n_blocks = len(scrambler._perm_history)
        time_edges = np.arange(n_blocks + 1) * (scrambler.frame_size / sr)

        freq_edges = []
        for i in range(scrambler.n_bands + 1):
            bin_idx = 1 + (i * scrambler.band_size)
            freq_edges.append(bin_idx * hz_per_bin)

        discrete_cmap = ListedColormap(colors) # type: ignore

        plt.pcolormesh(
            time_edges, freq_edges, color_matrix, 
            cmap=discrete_cmap, 
            alpha=0.25,
            shading='flat'
        )

        legend_patches = []

        for i in range(scrambler.n_bands):
            patch = mpatches.Patch(color=colors[i], alpha=0.5, label=f"Band {i+1}") # type: ignore
            legend_patches.append(patch)

        plt.legend(
            handles=legend_patches, 
            loc='upper left', 
            bbox_to_anchor=(1.05, 1), 
            title="Original Bands"
        )

        plt.tight_layout()

        plt.title(f"Spectrogram of {output_path}")
        plt.xlabel("Time (s)")
        plt.ylabel("Frequency")

    write_wav(output_path, result, sr)
    action = "Descrambled" if descramble else "Scrambled"
    logger.info(f"{len(result)} samples of {action} audio written to {output_path}")

    plt.show()

def record_wav(
    output_path: str | Path,
    duration: float,
    sample_rate: int,
) -> None:
    """Record mono audio from the microphone and save as a WAV file."""

    import sounddevice as sd

    n_samples = int(duration * sample_rate)

    logger.info(f"Recording {duration}s at {sample_rate} samples per second... ")
    audio = sd.rec(n_samples, samplerate=sample_rate, channels=1, dtype="float64")
    sd.wait()

    write_wav(output_path, audio[:, 0], sample_rate)
    logger.info(f"Recoding complete. Saved to {output_path}")
