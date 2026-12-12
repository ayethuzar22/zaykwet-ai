
from pathlib import Path

import torch
import transformers
import ctranslate2

from transformers import (
    AutoTokenizer,
    WhisperForConditionalGeneration,
)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "myanmar-small-source"
)

print("Torch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CTranslate2:", ctranslate2.__version__)

print("\nChecking tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True,
)

print("Tokenizer: OK")
print("Vocabulary size:", len(tokenizer))

print("\nChecking model...")

model = WhisperForConditionalGeneration.from_pretrained(
    str(MODEL_PATH),
    dtype=torch.float32,
    local_files_only=True,
    low_cpu_mem_usage=True,
)

model.eval()

print("Model: OK")
print("Model type:", model.config.model_type)
print("Model vocabulary:", model.config.vocab_size)

assert len(tokenizer) == model.config.vocab_size, (
    "Tokenizer and model vocabulary mismatch"
)

print("\nSUCCESS: Model and tokenizer are compatible.")
