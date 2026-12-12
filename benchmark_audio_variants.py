
import json
import time
from pathlib import Path

import torch
import soundfile as sf

from transformers import (
    AutoProcessor,
    AutoModelForCTC
)

from zaykwet_extract import extract_prices
from zaykwet_asr_corrector import correct_transcript

BASE = Path(__file__).resolve().parent

AUDIO_DIR = BASE / "audio_variants"

OUTPUT = BASE / "audio_optimization_results.json"

MODEL_ID = "myandev/Meta-MMS-300M-ASR"

CACHE_DIR = BASE / "models" / "hf_cache"

# Ground truth for evaluation only.
EXPECTED_PRICE = 35000

torch.set_num_threads(4)

audio_files = sorted(AUDIO_DIR.glob("*.wav"))

if not audio_files:
    raise FileNotFoundError(
        "Run prepare_audio_variants.py first."
    )

print("Loading cached MMS model...")

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    cache_dir=str(CACHE_DIR),
    local_files_only=True
)

model = AutoModelForCTC.from_pretrained(
    MODEL_ID,
    cache_dir=str(CACHE_DIR),
    local_files_only=True,
    dtype=torch.float32
).eval()

results = []

for path in audio_files:

    print("\n" + "=" * 60)
    print("Audio:", path.name)
    print("=" * 60)

    audio, sr = sf.read(
        str(path),
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        print("Invalid sample rate:", sr)
        continue

    duration = len(audio) / sr

    windows = [
        (0, 5),
        (0, 8),
        (0, 12)
    ]

    for start, end in windows:

        end = min(end, duration)

        if end <= start:
            continue

        chunk = audio[
            int(start * sr):int(end * sr)
        ]

        t0 = time.perf_counter()

        try:

            inputs = processor(
                chunk,
                sampling_rate=sr,
                return_tensors="pt"
            )

            with torch.inference_mode():

                logits = model(**inputs).logits

                ids = torch.argmax(
                    logits,
                    dim=-1
                )

            raw = processor.batch_decode(ids)[0]

            corrected = correct_transcript(
                raw
            ).corrected_text

            candidates = extract_prices(corrected)

            prices = sorted({
                p.value
                for p in candidates
                if not p.rejected
            })

            accepted = sorted({
                p.value
                for p in candidates
                if not p.rejected
                and not p.needs_review
                and p.confidence >= 0.7
                and p.currency == "MMK"
            })

            elapsed = round(
                time.perf_counter() - t0,
                2
            )

            result = {
                "audio": path.name,
                "start": start,
                "end": end,
                "raw": raw,
                "corrected": corrected,
                "prices": prices,
                "accepted_prices": accepted,
                "exact_match":
                    prices == [EXPECTED_PRICE],
                "accepted_match":
                    accepted == [EXPECTED_PRICE],
                "unicode_error": "\ufffd" in raw,
                "seconds": elapsed,
                "rtf": round(
                    elapsed / (end - start), 3
                )
            }

            print("Window:", start, "-", end)
            print("Raw:", raw)
            print("Corrected:", corrected)
            print("Prices:", prices)
            print("Accepted:", accepted)
            print("Exact:", result["exact_match"])
            print("Seconds:", elapsed)

        except Exception as error:

            result = {
                "audio": path.name,
                "start": start,
                "end": end,
                "error": str(error)
            }

            print("Error:", error)

        results.append(result)

        OUTPUT.write_text(
            json.dumps(
                results,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

successful = [
    r for r in results
    if r.get("exact_match")
]

print("Total tests:", len(results))
print("Exact price matches:", len(successful))

for result in successful:
    print(
        result["audio"],
        result["start"],
        result["end"],
        result["prices"]
    )

print("Saved:", OUTPUT)
