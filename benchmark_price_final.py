
import time
import json
from pathlib import Path

import soundfile as sf
from faster_whisper import WhisperModel

from zaykwet_extract import extract_prices
from zaykwet_asr_corrector import correct_transcript

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "models" / "whisper-myanmar-small"
AUDIO_PATH = BASE / "test_audio.wav"

# Ground truth for evaluation only.
# Never pass this value to the ASR model.
EXPECTED_PRICE = 3500

print("=" * 60)
print("ZayKwet AI - Focused Price Recognition")
print("=" * 60)

audio, sr = sf.read(
    str(AUDIO_PATH),
    dtype="float32"
)

if audio.ndim > 1:
    audio = audio.mean(axis=1)

if sr != 16000:
    raise ValueError("Audio must be 16000 Hz")

model = WhisperModel(
    str(MODEL_PATH),
    device="cpu",
    compute_type="int8",
    cpu_threads=4,
    num_workers=1,
    local_files_only=True
)

windows = [
    (0, 3),
    (0, 5),
    (0, 8),
    (1, 5)
]

results = []

for start, end in windows:

    chunk = audio[
        int(start * sr):int(end * sr)
    ]

    print("\n" + "=" * 60)
    print("Window:", start, "-", end)

    t0 = time.perf_counter()

    segments, _ = model.transcribe(
        chunk,
        language="my",
        task="transcribe",
        beam_size=3,
        temperature=0.0,
        vad_filter=False,
        condition_on_previous_text=False,
        without_timestamps=True,
        initial_prompt=None,
        max_new_tokens=420
    )

    segments = list(segments)

    raw = " ".join(
        s.text.strip() for s in segments
    )

    tokens = sum(
        len(s.tokens) for s in segments
    )

    corrected = correct_transcript(
        raw
    ).corrected_text

    candidates = extract_prices(corrected)

    values = [
        p.value for p in candidates
        if not p.rejected
    ]

    exact_match = (
        set(values) == {EXPECTED_PRICE}
    )

    unicode_error = "\ufffd" in raw

    elapsed = round(
        time.perf_counter() - t0, 2
    )

    print("Raw:", raw)
    print("Corrected:", corrected)
    print("Generated tokens:", tokens)
    print("Unicode error:", unicode_error)
    print("Detected prices:", values)
    print("Exact price match:", exact_match)
    print("Inference time:", elapsed)

    results.append({
        "start": start,
        "end": end,
        "raw": raw,
        "corrected": corrected,
        "tokens": tokens,
        "unicode_error": unicode_error,
        "detected_prices": values,
        "expected_price": EXPECTED_PRICE,
        "exact_match": exact_match,
        "seconds": elapsed
    })

    (BASE / "final_price_results.json").write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

passed = sum(
    r["exact_match"] for r in results
)

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("Expected price:", EXPECTED_PRICE)
print("Correct tests:", passed, "/", len(results))
print("Saved: final_price_results.json")
