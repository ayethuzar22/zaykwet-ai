from pathlib import Path
from huggingface_hub import snapshot_download

BASE = Path(__file__).resolve().parent

destination = BASE / "models" / "nara-sar"

snapshot_download(
    repo_id="YeeNyunn/nara-sar",
    local_dir=str(destination),
    allow_patterns=[
        "*.py",
        "*.json",
        "*.txt",
        "*.md",
        "LICENSE*",
        "NOTICE*",
        "tokenizer.model",
        "language.lm",
        "onnx/acoustic.onnx",
        "SHA256SUMS"
    ]
)

print("Download completed:", destination)