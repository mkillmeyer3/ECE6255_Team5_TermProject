from pathlib import Path

from pystoi import stoi
from .audio_io import process_file, read_wav
import logging

logger = logging.getLogger(__name__)

class Evaluator:
    def __init__(self, bands, key, perm_rate, descramble, frame_length, vad_threshold, plot_bands) -> None:
        self.bands = bands
        self.key = key
        self.perm_rate = perm_rate
        self.descramble = descramble
        self.frame_length = frame_length
        self.vad_threshold = vad_threshold
        self.plot_bands = plot_bands

    def evaluate_stoi(self, reference_path: str | Path, degraded_path: str | Path) -> float:
        """Evaluate STOI score between reference and degraded files."""
        ref_signal, ref_sr = read_wav(reference_path)

        if not Path(degraded_path).exists():
            raise FileNotFoundError(f"Degraded file '{degraded_path}' does not exist. Please run the scrambling process first to generate it.")
        
        deg_signal, deg_sr = read_wav(degraded_path)

        if ref_sr != deg_sr:
            raise ValueError(f"Sample rates do not match: {ref_sr} vs {deg_sr}")

        return stoi(ref_signal, deg_signal, ref_sr)
    
    def evaluate_corpus(self, reference_dir: str | Path, degraded_dir: str | Path) -> dict[str, float]:
        """Evaluate STOI scores for all matching WAV files in the given directories."""
        scores = {}
        for ref_file in Path(reference_dir).glob("*.wav"):
            deg_file = Path(degraded_dir) / ref_file.name
            if not deg_file.exists():
                logger.warning(f"Degraded file '{deg_file}' does not exist. Generating...")
                process_file(
                    input_path=ref_file,
                    output_path=deg_file,
                    n_bands=self.bands,
                    key=self.key,
                    perm_rate=self.perm_rate,
                    descramble=self.descramble,
                    frame_length=self.frame_length,
                    vad_threshold=self.vad_threshold,
                    pauses_file=None,
                    plot=self.plot_bands
                )

            logger.info(f"Evaluating STOI for '{ref_file.name}'...")
            score = self.evaluate_stoi(ref_file, deg_file)
            scores[ref_file.name] = score
        return scores