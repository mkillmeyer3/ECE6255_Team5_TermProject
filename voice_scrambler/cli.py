"""Command-line interface for the voice scrambler."""

from __future__ import annotations

import argparse
import sys
from fractions import Fraction
from pathlib import Path

import logging

logger = logging.getLogger(__name__)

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
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("-v", "--verbose", action="store_true", default=False, help="Enables verbose logging")

    # Parent parser for shared arguments between scramble/descramble commands
    parent = argparse.ArgumentParser(add_help=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parent.add_argument("-i", "--input", type=Path, required=True, help="Input WAV path.")
    parent.add_argument("-o", "--output", type=Path, required=True, help="Output WAV path.")
    parent.add_argument("-b", "--bands", type=int, default=6, help="Number of spectral bands.")
    parent.add_argument("-k", "--key", type=int, default=42, help="PRNG seed for generating permutation matrix.")

    parent.add_argument("--perm-rate", type=parse_perm_rate, default=None, 
                        help="Change rate (e.g., 1/2 where 1 permutation occurs per 2 second). 0 = fixed.")
    parent.add_argument("--frame-len", type=float, default=20e-3, help="Frame length in seconds")
    parent.add_argument("--vad-threshold", type=float, help="VAD energy threshold. When 'None' uses adaptive threshold (20th percentile of block energies)")
    parent.add_argument("--pauses", type=Path, help="Path to JSON manual pauses boundaries in form '[[start_sec, end_sec], ...].'")

    parent.add_argument("--plot-bands", action="store_true", help="Plot the spectrogram with frequency bands highlighted.")

    # Subcommands
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scramble", parents=[parent], help="Scramble a WAV file", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub.add_parser("descramble", parents=[parent], help="Descramble a WAV file", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        
    sub_eval = sub.add_parser("evaluate", help="Evaluate STOI intelligibility metric between two WAV files.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub_eval.add_argument("-r", "--reference", type=Path, required=True, help="Path to reference WAV file.")
    sub_eval.add_argument("-d", "--degraded", type=Path, required=True, help="Path to degraded WAV file.")

    sub.add_parser("evaluate-corpus", parents=[parent], help="Evaluate STOI scores for all matching WAV files in the given directories.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    
    # Record subcommand
    rec = sub.add_parser("record", help="Record audio from the microphone to a WAV file.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    rec.add_argument("-o", "--output", required=True, type=Path, help="Path to output WAV file.")
    rec.add_argument("--duration", "-d", type=float, required=True, help="Recording duration in seconds.")
    rec.add_argument("--sample-rate", type=int, default=8000, help="Sample rate in Hz.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="[%(asctime)s] %(name)s (ln %(lineno)s): %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    else:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    if args.command == "record":
        from .audio_io import record_wav
        record_wav(
            output_path=args.output,
            duration=args.duration,
            sample_rate=args.sample_rate
        )
    elif args.command in ["evaluate", "evaluate-corpus"]:
        from .evaluation import Evaluator
        evaluator = Evaluator(args.bands, args.key, args.perm_rate, (args.command == "descramble"), args.frame_len, args.vad_threshold, args.plot_bands)

        if args.command == "evaluate-corpus":
            scores = evaluator.evaluate_corpus(args.input, args.output)
            for filename, score in scores.items():
                print(f"{filename}: STOI score = {score:.6f}")
            print(f"Average STOI: {sum(scores.values()) / len(scores):.6f}")
        else:
            score = evaluator.evaluate_stoi(args.reference, args.degraded)
            print(f"STOI score: {score:.6f}")
    else:
        if not args.input.exists():
            raise FileNotFoundError(f"Cannot find path '{args.input}' because is does not exist.")
        
        from .audio_io import process_file
        process_file(
            input_path=args.input,
            output_path=args.output,
            n_bands=args.bands,
            key=args.key,
            perm_rate=args.perm_rate,
            descramble=(args.command == "descramble"),
            frame_length=args.frame_len,
            vad_threshold=args.vad_threshold,
            pauses_file=args.pauses,
            plot=args.plot_bands
        )

