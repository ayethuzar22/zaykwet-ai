
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="freococo/myanmar_asr",
    local_dir="models/freococo-myanmar",
)

print("Model downloaded:", path)
