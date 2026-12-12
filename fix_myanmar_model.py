
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

MODEL_ID = "myandev/Whisper-Small-ASR"

MODEL_DIR = BASE_DIR / "models" / "myanmar-small-source"

print("Finding downloaded model...")

try:
    cached_model = snapshot_download(
        repo_id=MODEL_ID,
        local_files_only=True,
    )
except Exception:
    print("Some model files are missing.")
    print("Downloading missing files...")

    cached_model = snapshot_download(
        repo_id=MODEL_ID,
    )

print("Preparing local model copy...")

shutil.copytree(
    cached_model,
    MODEL_DIR,
    dirs_exist_ok=True,
)

config_path = MODEL_DIR / "tokenizer_config.json"

if not config_path.exists():
    raise FileNotFoundError(config_path)

config = json.loads(
    config_path.read_text(encoding="utf-8")
)

backup_path = MODEL_DIR / "tokenizer_config.backup.json"

if not backup_path.exists():
    shutil.copy2(config_path, backup_path)

extra_tokens = config.get("extra_special_tokens")

print("Original extra_special_tokens type:")
print(type(extra_tokens).__name__)

if isinstance(extra_tokens, list):

    existing_tokens = config.get(
        "additional_special_tokens", []
    )

    if not isinstance(existing_tokens, list):
        raise TypeError(
            "Unexpected additional_special_tokens format"
        )

    for token in extra_tokens:
        if token not in existing_tokens:
            existing_tokens.append(token)

    config["additional_special_tokens"] = existing_tokens

    config.pop("extra_special_tokens", None)

    config_path.write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Tokenizer configuration repaired.")

else:
    print("No list-format extra tokens found.")

print("Testing tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True,
)

print("Tokenizer loaded successfully.")
print("Vocabulary size:", len(tokenizer))
print("Model directory:", MODEL_DIR)

print("\nSUCCESS: Ready for INT8 conversion.")
