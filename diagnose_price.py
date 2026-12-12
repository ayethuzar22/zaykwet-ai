
from faster_whisper import WhisperModel
from zaykwet_extract import extract_prices
from zaykwet_sales import speech_price
from types import SimpleNamespace
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "models" / "whisper-myanmar-small"

AUDIO_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "test_audio.wav"

print("=" * 60)
print("ZayKwet AI - Automatic Price Diagnostics")
print("=" * 60)

# Test the NLP price extractor independently.
samples = [
    "ဈေးနှုန်းက 350000 ကျပ်ပါ",
    "၃၅၀၀၀၀ ကျပ်ပါ",
    "သုံးသိန်းငါးသောင်းကျပ်ပါ",
    "ဈေးနှုန်းက သုံးသိန်းငါးသောင်းပါ"
]

for sample in samples:
    print("\nInput:", sample)
    print("Extracted:", extract_prices(sample))
    print("Accepted price:", speech_price([
        SimpleNamespace(text=sample)
    ]))

if not AUDIO_PATH.exists():
    raise FileNotFoundError(AUDIO_PATH)

print("\nLoading Myanmar ASR model...")

model = WhisperModel(
    str(MODEL_PATH),
    device="cpu",
    compute_type="int8",
    cpu_threads=4,
    local_files_only=True
)

segments, info = model.transcribe(
    str(AUDIO_PATH),
    language="my",
    task="transcribe",
    beam_size=3,
    temperature=0.0,
    vad_filter=True,
    condition_on_previous_text=False,
    max_new_tokens=400,
    chunk_length=10
)

segments = list(segments)

report = []

for segment in segments:
    text = segment.text.strip()

    line = (
        f"[{segment.start:.2f} - "
        f"{segment.end:.2f}] {text}"
    )

    print("\n", line)
    report.append(line)

    prices = extract_prices(text)

    if not prices:
        print("No price detected")
        report.append("No price detected")

    for price in prices:
        details = (
            f"Value: {price.value} | "
            f"Confidence: {price.confidence} | "
            f"Rejected: {price.rejected} | "
            f"Needs review: {price.needs_review}"
        )

        print(details)
        report.append(details)

final_price = speech_price(segments)

print("\n" + "=" * 60)
print("FINAL ACCEPTED PRICE:", final_price)
print("=" * 60)

report.append(f"FINAL ACCEPTED PRICE: {final_price}")

output = BASE / "price_diagnostics.txt"

output.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("Saved:", output)
