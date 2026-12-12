
import os
import time
import json
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import soundfile as sf
import numpy as np

from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "whisper-myanmar-small"
)

AUDIO_PATH = BASE_DIR / "test_audio.wav"

OUTPUT_PATH = BASE_DIR / "token_aware_results.json"

CHUNK_SIZES = [10]

SAMPLE_RATE = 16000


def test_chunks(model, audio, chunk_seconds):

    print("\n" + "=" * 60)
    print(f"TEST: {chunk_seconds}-second chunks")
    print("=" * 60)

    chunk_samples = chunk_seconds * SAMPLE_RATE

    results = []

    start_time = time.perf_counter()

    for start in range(
        0, len(audio), chunk_samples
    ):

        end = min(
            start + chunk_samples,
            len(audio),
        )

        chunk = audio[start:end]

        offset = start / SAMPLE_RATE

        chunk_end = end / SAMPLE_RATE

        print(
            f"\nCHUNK: {offset:.2f}s "
            f"- {chunk_end:.2f}s"
        )

        segments, info = model.transcribe(
            chunk,
            language="my",
            task="transcribe",
            beam_size=3,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            word_timestamps=False,
            max_new_tokens=440,
        )

        for segment in segments:

            text = segment.text.strip()

            token_count = len(segment.tokens)

            invalid_unicode = "\ufffd" in text

            near_limit = token_count >= 430

            result = {
                "start": offset,
                "end": chunk_end,
                "text": text,
                "token_count": token_count,
                "near_token_limit": near_limit,
                "invalid_unicode": invalid_unicode,
                "avg_logprob": float(
                    segment.avg_logprob
                ),
            }

            results.append(result)

            print("Text:", text)
            print("Tokens:", token_count)
            print("Near token limit:", near_limit)
            print("Invalid Unicode:", invalid_unicode)

    elapsed = time.perf_counter() - start_time

    duration = len(audio) / SAMPLE_RATE

    full_text = " ".join(
        item["text"] for item in results
    )

    summary = {
        "chunk_seconds": chunk_seconds,
        "inference_time": round(elapsed, 3),
        "rtf": round(elapsed / duration, 3),
        "total_tokens": sum(
            item["token_count"]
            for item in results
        ),
        "invalid_unicode_segments": sum(
            item["invalid_unicode"]
            for item in results
        ),
        "near_limit_segments": sum(
            item["near_token_limit"]
            for item in results
        ),
        "transcript": full_text,
        "segments": results,
    }

    print("\nSUMMARY")
    print("Inference time:", summary["inference_time"])
    print("RTF:", summary["rtf"])
    print("Total tokens:", summary["total_tokens"])

    print(
        "Invalid Unicode segments:",
        summary["invalid_unicode_segments"],
    )

    print(
        "Near-limit segments:",
        summary["near_limit_segments"],
    )

    print("\nFULL TRANSCRIPT:")
    print(full_text)

    return summary


def main():

    audio, sr = sf.read(
        str(AUDIO_PATH),
        dtype="float32",
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != SAMPLE_RATE:
        raise ValueError("Audio must be 16000 Hz")

    audio = np.ascontiguousarray(
        audio,
        dtype=np.float32,
    )

    print("Loading Myanmar INT8 model...")

    model = WhisperModel(
        str(MODEL_PATH),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        num_workers=1,
        local_files_only=True,
    )

    all_results = []

    for chunk_seconds in CHUNK_SIZES:

        result = test_chunks(
            model,
            audio,
            chunk_seconds,
        )

        all_results.append(result)

    OUTPUT_PATH.write_text(
        json.dumps(
            all_results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED")
    print("=" * 60)

    for result in all_results:

        print(
            f"Chunk: {result['chunk_seconds']}s | "
            f"Time: {result['inference_time']}s | "
            f"Tokens: {result['total_tokens']} | "
            f"Unicode errors: "
            f"{result['invalid_unicode_segments']}"
        )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
