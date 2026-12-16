from huggingface_hub import snapshot_download
from pathlib import Path
snapshot_download('thura2/freococo-myanmar-asr-onnx',local_dir=Path(__file__).resolve().parent/'models'/'freococo-onnx',allow_patterns=['freococo.onnx','vocab.json'])
