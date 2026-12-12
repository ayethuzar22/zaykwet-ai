from pathlib import Path
from huggingface_hub import hf_hub_download

BASE = Path(__file__).resolve().parent

path = hf_hub_download(
    repo_id="YeeNyunn/nara-sar",
    filename="onnx/acoustic-fp32.onnx",
    local_dir=str(BASE / "models" / "nara-sar")
)

print("FP32 model downloaded:", path)