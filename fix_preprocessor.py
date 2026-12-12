
import json
from pathlib import Path

from transformers import WhisperFeatureExtractor

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "myanmar-small-source"

CONFIG_PATH = MODEL_DIR / "config.json"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor_config.json"


def main():

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(CONFIG_PATH)

    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    if config.get("model_type") != "whisper":
        raise ValueError("Expected a Whisper model")

    if PREPROCESSOR_PATH.exists():
        print("Preprocessor config already exists.")

    else:
        print("Creating Whisper preprocessor config...")

        feature_extractor = WhisperFeatureExtractor(
            feature_size=config.get("num_mel_bins", 80),
            sampling_rate=16000,
            hop_length=160,
            chunk_length=30,
            n_fft=400,
            padding_value=0.0,
            return_attention_mask=False,
        )

        feature_extractor.save_pretrained(
            str(MODEL_DIR)
        )

    print("Testing preprocessor...")

    extractor = WhisperFeatureExtractor.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )

    print("Sample rate:", extractor.sampling_rate)
    print("Feature size:", extractor.feature_size)
    print("Chunk length:", extractor.chunk_length)
    print("Config path:", PREPROCESSOR_PATH)

    print("\nSUCCESS: Preprocessor is ready.")


if __name__ == "__main__":
    main()
