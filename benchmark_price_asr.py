
import os
import time
import json
from pathlib import Path

import soundfile as sf
from faster_whisper import WhisperModel

from zaykwet_extract import extract_prices
from zaykwet_asr_corrector import correct_transcript

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "models" / "whisper-myanmar-small"

OUTPUT_PATH = BASE / "price_asr_benchmark_v2.json"

AUDIO_FILES = [
    BASE / "test_audio.wav",
    BASE / "test_audio_clean.wav"
]

# Short vocabulary prompt.
# Do not include the expected selling price.
PROMPT = "ဈေးနှုန်း၊ ကျပ်၊ သိန်း၊ သောင်း"

WINDOWS = [
    (0, 5),
    (0, 8),
    (0, 12)
]

PROFILES = [
    {
        "name": "baseline",
        "beam_size": 3,
        "prompt": None
    },
    {
        "name": "short_prompt",
        "beam_size": 3,
        "prompt": PROMPT
    },
    {
        "name": "beam5_prompt",
        "beam_size": 5,
        "prompt": PROMPT
    }
]


def save_results(results):

    OUTPUT_PATH.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def main():

    print("=" * 60)
    print("ZayKwet AI - Price ASR Benchmark V2")
    print("=" * 60)

    print("Loading Myanmar INT8 model...")

    model = WhisperModel(
        str(MODEL_PATH),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        num_workers=1,
        local_files_only=True
    )

    results = []

    for audio_path in AUDIO_FILES:

        if not audio_path.exists():

            print("Skipping missing file:", audio_path)
            continue

        audio, sr = sf.read(
            str(audio_path),
            dtype="float32"
        )

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        if sr != 16000:
            print("Invalid sample rate:", sr)
            continue

        duration = len(audio) / sr

        for start, end in WINDOWS:

            end = min(end, duration)

            if start >= end:
                continue

            chunk = audio[
                int(start * sr):int(end * sr)
            ]

            for profile in PROFILES:

                print("\n" + "=" * 60)
                print("Audio:", audio_path.name)
                print("Window:", start, "-", end)
                print("Profile:", profile["name"])

                t0 = time.perf_counter()

                result = {
                    "audio": audio_path.name,
                    "start": start,
                    "end": end,
                    "profile": profile["name"]
                }

                try:

                    segments, _ = model.transcribe(
                        chunk,
                        language="my",
                        task="transcribe",
                        beam_size=profile["beam_size"],
                        temperature=0.0,
                        vad_filter=False,
                        condition_on_previous_text=False,
                        without_timestamps=True,
                        initial_prompt=profile["prompt"],

                        # Let faster-whisper manage
                        # the remaining decoder budget.
                        max_new_tokens=None
                    )

                    segments = list(segments)

                    raw_text = " ".join(
                        s.text.strip()
                        for s in segments
                    )

                    correction = correct_transcript(
                        raw_text
                    )

                    corrected = correction.corrected_text

                    print("Raw:", raw_text)
                    print("Corrected:", corrected)

                    token_count = sum(
                        len(s.tokens)
                        for s in segments
                    )

                    unicode_error = "\ufffd" in raw_text

                    prices = extract_prices(corrected)

                    candidates = []

                    for p in prices:

                        candidate = {
                            "value": p.value,
                            "confidence": p.confidence,
                            "rejected": p.rejected,
                            "needs_review": True,
                            "surface": p.surface
                        }

                        candidates.append(candidate)

                        print(
                            "Price candidate:",
                            candidate
                        )

                    if not candidates:
                        print("No price detected")

                    result.update({
                        "raw_text": raw_text,
                        "corrected_text": corrected,
                        "corrections": correction.corrections,
                        "token_count": token_count,
                        "unicode_error": unicode_error,
                        "prices": candidates
                    })

                    print("Generated tokens:", token_count)
                    print("Unicode error:", unicode_error)

                except Exception as error:

                    result["error"] = str(error)

                    print("ERROR:", error)

                result["seconds"] = round(
                    time.perf_counter() - t0,
                    2
                )

                print(
                    "Inference time:",
                    result["seconds"]
                )

                results.append(result)

                # Save immediately so that completed
                # tests survive later failures.
                save_results(results)

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    for r in results:

        print(
            r["audio"],
            r["start"],
            r["end"],
            r["profile"],
            "Prices:", r.get("prices", []),
            "Error:", r.get("error", "None")
        )

    print("\nCompleted tests:", len(results))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
