
import json
from pathlib import Path

import transformers
import ctranslate2

from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

SOURCE_DIR = BASE_DIR / "models" / "myanmar-small-source"

INT8_DIR = BASE_DIR / "models" / "whisper-myanmar-small"


def read_json(path):

    if not path.exists():
        print("MISSING:", path.name)
        return {}

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():

    print("=" * 60)
    print("ZayKwet AI - Model Diagnostics")
    print("=" * 60)

    print("Transformers:", transformers.__version__)
    print("CTranslate2:", ctranslate2.__version__)

    config = read_json(
        SOURCE_DIR / "config.json"
    )

    generation = read_json(
        SOURCE_DIR / "generation_config.json"
    )

    ct2_config = read_json(
        INT8_DIR / "config.json"
    )

    print("\nMODEL CONFIGURATION")

    for key in [
        "model_type",
        "vocab_size",
        "num_mel_bins",
        "decoder_start_token_id",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "max_target_positions",
        "forced_decoder_ids",
    ]:

        print(f"{key}: {config.get(key)}")

    print("\nGENERATION CONFIGURATION")

    for key in [
        "language",
        "task",
        "is_multilingual",
        "forced_decoder_ids",
        "decoder_start_token_id",
        "max_length",
        "max_new_tokens",
        "no_timestamps_token_id",
    ]:

        print(f"{key}: {generation.get(key)}")

    print("\nTOKENIZER CHECK")

    tokenizer = AutoTokenizer.from_pretrained(
        str(SOURCE_DIR),
        local_files_only=True,
    )

    print("Tokenizer class:", type(tokenizer).__name__)
    print("Tokenizer length:", len(tokenizer))
    print("Model vocabulary:", config.get("vocab_size"))

    for token in [
        "<|my|>",
        "<|en|>",
        "<|transcribe|>",
        "<|startoftranscript|>",
        "<|notimestamps|>",
        "<|endoftext|>",
    ]:

        token_id = tokenizer.convert_tokens_to_ids(
            token
        )

        print(f"{token}: {token_id}")

    print("\nMYANMAR TOKENIZER ROUND-TRIP TEST")

    samples = [
        "ဈေးနှုန်းက သုံးသောင်းကျပ်ပါ။",
        "ပိုက်ဆံအိတ်လေးပါတယ်။",
        "အရောင်နှစ်မျိုး ရပါတယ်။",
        "Brown နဲ့ Black ရပါတယ်။",
        "ယူမယ်ဆို Comment မှာ ရေးပေးပါ။",
    ]

    for text in samples:

        ids = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        decoded = tokenizer.decode(
            ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        print("\nOriginal:", text)
        print("Decoded :", decoded)
        print("Exact match:", text == decoded)
        print("Token count:", len(ids))

    print("\nCTRANSLATE2 CONFIGURATION")

    print(json.dumps(
        ct2_config,
        ensure_ascii=False,
        indent=2,
    ))

    print("\nDIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    main()
