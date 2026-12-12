
import json
import shutil
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from transformers import (
    WhisperTokenizerFast,
    WhisperFeatureExtractor,
    WhisperProcessor
)

BASE = Path(__file__).resolve().parent

CACHE_DIR = BASE / "models" / "hf_cache"

MODELS = {
    "tiny": {
        "repo": (
            "thantzinphyo/"
            "Whisper-Tiny-Myanmar-Full-Fine-Tune"
        ),
        "folder": "whisper-tiny-myanmar-source"
    },
    "base": {
        "repo": "myandev/Whisper-Base-ASR",
        "folder": "whisper-base-myanmar-source"
    }
}


def prepare_model(name):

    config = MODELS[name]

    destination = (
        BASE / "models" / config["folder"]
    )

    print("\n" + "=" * 60)
    print("Preparing:", config["repo"])
    print("=" * 60)

    snapshot = snapshot_download(
        repo_id=config["repo"],
        cache_dir=str(CACHE_DIR),
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.model"
        ]
    )

    shutil.copytree(
        snapshot,
        destination,
        dirs_exist_ok=True
    )

    tokenizer_path = (
        destination / "tokenizer_config.json"
    )

    if not tokenizer_path.exists():
        raise FileNotFoundError(tokenizer_path)

    tokenizer_config = json.loads(
        tokenizer_path.read_text(
            encoding="utf-8"
        )
    )

    backup = destination / "tokenizer_config.original.json"

    if not backup.exists():
        shutil.copy2(
            tokenizer_path,
            backup
        )

    extra = tokenizer_config.get(
        "extra_special_tokens"
    )

    print(
        "extra_special_tokens type:",
        type(extra).__name__
    )

    if isinstance(extra, list):

        existing = tokenizer_config.get(
            "additional_special_tokens", []
        )

        if not isinstance(existing, list):
            raise TypeError(
                "Unexpected additional_special_tokens format"
            )

        merged = list(existing)

        for token in extra:
            if token not in merged:
                merged.append(token)

        tokenizer_config[
            "additional_special_tokens"
        ] = merged

        tokenizer_config.pop(
            "extra_special_tokens",
            None
        )

        tokenizer_path.write_text(
            json.dumps(
                tokenizer_config,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        print("Tokenizer configuration fixed")

    else:
        print("No list-format correction required")

    tokenizer = WhisperTokenizerFast.from_pretrained(
        str(destination),
        local_files_only=True
    )

    print("Tokenizer loaded successfully")
    print("Tokenizer size:", len(tokenizer))

    model_config = json.loads(
        (destination / "config.json").read_text(
            encoding="utf-8"
        )
    )

    model_vocab = model_config.get("vocab_size")

    print("Model vocabulary size:", model_vocab)

    if model_vocab is not None:
        if len(tokenizer) != model_vocab:
            raise ValueError(
                "Tokenizer and model vocabulary mismatch"
            )

    feature_path = (
        destination / "preprocessor_config.json"
    )

    if feature_path.exists():

        feature_extractor = (
            WhisperFeatureExtractor.from_pretrained(
                str(destination),
                local_files_only=True
            )
        )

    else:

        print(
            "Missing feature extractor config."
        )

        print(
            "Creating standard Whisper configuration."
        )

        feature_extractor = WhisperFeatureExtractor(
            feature_size=model_config.get(
                "num_mel_bins", 80
            ),
            sampling_rate=16000,
            hop_length=160,
            chunk_length=30,
            n_fft=400,
            padding_value=0.0,
            return_attention_mask=False
        )

    processor = WhisperProcessor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer
    )

    processor.save_pretrained(
        str(destination)
    )

    samples = [
        "ဈေးနှုန်း",
        "သုံးသောင်းငါးထောင်",
        "သုံးသောင်းခွဲ",
        "ယူမယ်"
    ]

    print("\nTokenizer round-trip tests:")

    for text in samples:

        ids = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        decoded = tokenizer.decode(
            ids,
            skip_special_tokens=True
        )

        print("Original:", text)
        print("Decoded:", decoded)
        print("Tokens:", len(ids))
        print("Match:", text == decoded)

    print("\nMODEL PREPARATION COMPLETED")
    print("Local path:", destination)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["tiny", "base", "all"],
        default="tiny"
    )

    args = parser.parse_args()

    selected = (
        list(MODELS)
        if args.model == "all"
        else [args.model]
    )

    for name in selected:
        prepare_model(name)
