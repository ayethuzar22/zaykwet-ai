
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="thura2/freococo-myanmar-asr-onnx",
    local_dir="models/freococo-onnx",
)

print("ONNX model downloaded:", path)
