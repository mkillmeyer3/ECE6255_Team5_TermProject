"""Command-line interface for the voice scrambler."""

from __future__ import annotations

import argparse
import sys
from fractions import Fraction


def parse_perm_rate(value: str) -> Fraction:
    """Parse a permutation rate string like '1/2', '2/5', '0', '1.5'."""
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(
            f"Invalid permutation rate '{value}'. Use a fraction like 1/2 or a number like 0."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice_scrambler",
        description="Voice scrambling system with STFT-based band splitting "
                    "and time-varying permutation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- scramble / descramble subcommands ---
    for cmd_name in ("scramble", "descramble"):
        p = sub.add_parser(
            cmd_name,
            help=f"{'Scramble' if cmd_name == 'scramble' else 'Descramble'} a WAV file.",
        )

        p.add_argument(
            "-i", "--input", required=True,
            help="Path to input WAV file.",
        )
        p.add_argument(
            "-o", "--output", required=True,
            help="Path to output WAV file.",
        )
        p.add_argument(
            "--bands", "-b",
            type=int, default=6,
            help="Number of spectral bands (default: 6).",
        )
        p.add_argument(
            "--key", "-k",
            type=int, default=42,
            help="Shared encryption key / PRNG seed (default: 42).",
        )
        p.add_argument(
            "--perm-rate",
            type=parse_perm_rate, default=None,
            help="Permutation change rate as fraction, e.g. 1/2 means 1 change "
                 "every 2 seconds. 0 = fixed permutation (default: 0).",
        )
        p.add_argument(
            "--frame-size",
            type=int, default=1024,
            help="FFT block size in samples (default: 1024).",
        )
        p.add_argument(
            "--vad-threshold",
            type=float, default=None,
            help="Energy threshold for voice activity detection. "
                 "Default: adaptive (20th percentile of block energies).",
        )
        p.add_argument(
            "--pauses",
            default=None,
            help="Path to JSON file with manual pause boundaries: "
                 '[[start_sec, end_sec], ...].',
        )

    # --- record subcommand ---
    rec = sub.add_parser(
        "record",
        help="Record audio from the microphone to a WAV file.",
    )
    rec.add_argument(
        "-o", "--output", required=True,
        help="Path to output WAV file.",
    )
    rec.add_argument(
        "--duration", "-d",
        type=float, required=True,
        help="Recording duration in seconds.",
    )
    rec.add_argument(
        "--sample-rate",
        type=int, default=16000,
        help="Sample rate in Hz (default: 16000).",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "record":
        from .audio_io import record_wav
        record_wav(
            output_path=args.output,
            duration=args.duration,
            sample_rate=args.sample_rate,
        )
    else:
        descramble = args.command == "descramble"

        perm_rate = args.perm_rate
        if perm_rate is not None and perm_rate == 0:
            perm_rate = None

        from .audio_io import process_file
        process_file(
            input_path=args.input,
            output_path=args.output,
            n_bands=args.bands,
            key=args.key,
            perm_rate=perm_rate,
            descramble=descramble,
            frame_size=args.frame_size,
            vad_threshold=args.vad_threshold,
            pauses_file=args.pauses,
        )
