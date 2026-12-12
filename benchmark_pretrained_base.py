
import os
import time
import json
import unicodedata
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

import torch
import soundfile as sf
import numpy as np

from transformers import pipeline

BASE_DIR = Path(__file__).resolve().parent

MODEL_ID = "thantzinphyo/Whisper-Base-ASR"

MODEL_DIR = BASE_DIR / "models" / "whisper-base-burmese"

AUDIO_PATH = BASE_DIR / "test_audio.wav"

OUTPUT_PATH = BASE_DIR / "pretrained_base_results.json"

torch.set_num_threads(4)
torch.set_num_interop_threads(1)


def main():

    print("=" * 60)
    print("ZayKwet AI - Pretrained Burmese ASR")
    print("=" * 60)

    print("Model:", MODEL_ID)
    print("Device: CPU")
    print("Precision: FP32")

    if not AUDIO_PATH.exists():
        raise FileNotFoundError(AUDIO_PATH)

    audio, sr = sf.read(
        str(AUDIO_PATH),
        dtype="float32",
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        raise ValueError("Audio must be 16000 Hz")

    audio = np.ascontiguousarray(
        audio,
        dtype=np.float32,
    )

    duration = len(audio) / sr

    print(f"Audio duration: {duration:.2f}s")

    # Use saved local model when available.
    if (MODEL_DIR / "config.json").exists():
        model_source = str(MODEL_DIR)
        print("Using local model")
    else:
        model_source = MODEL_ID
        print("Downloading pretrained model...")

    load_start = time.perf_counter()

    asr = pipeline(
        "automatic-speech-recognition",
        model=model_source,
        dtype=torch.float32,
        device=-1,
    )

    load_time = time.perf_counter() - load_start

    print(f"Model loaded in {load_time:.2f}s")

    if model_source == MODEL_ID:

        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        asr.model.save_pretrained(MODEL_DIR)

        asr.tokenizer.save_pretrained(MODEL_DIR)

        asr.feature_extractor.save_pretrained(
            MODEL_DIR
        )

        print("Local model saved:", MODEL_DIR)

    results = []

    for chunk_seconds in [7, 10, 15]:

        print("\n" + "=" * 60)
        print(f"TEST: {chunk_seconds}s chunks")
        print("=" * 60)

        start_time = time.perf_counter()

        chunk_samples = chunk_seconds * sr

        transcripts = []

        for start in range(
            0, len(audio), chunk_samples
        ):

            end = min(
                start + chunk_samples,
                len(audio),
            )

            chunk = audio[start:end]

            with torch.inference_mode():

                result = asr(
                    {
                        "array": chunk,
                        "sampling_rate": sr,
                    },
                    generate_kwargs={
                        "language": "my",
                        "task": "transcribe",
                        "num_beams": 3,
                        "max_new_tokens": 440,
                        "do_sample": False,
                    },
                )

            text = unicodedata.normalize(
                "NFC",
                result["text"],
            ).strip()

            print(
                f"[{start / sr:.2f}s - "
                f"{end / sr:.2f}s] {text}"
            )

            transcripts.append({
                "start": start / sr,
                "end": end / sr,
                "text": text,
                "unicode_error": "\ufffd" in text,
            })

        elapsed = time.perf_counter() - start_time

        full_text = " ".join(
            item["text"]
            for item in transcripts
        )

        summary = {
            "model": MODEL_ID,
            "chunk_seconds": chunk_seconds,
            "audio_duration": duration,
            "inference_time": round(elapsed, 3),
            "rtf": round(elapsed / duration, 3),
            "unicode_errors": sum(
                item["unicode_error"]
                for item in transcripts
            ),
            "transcript": full_text,
            "segments": transcripts,
        }

        results.append(summary)

        print("\nInference time:", round(elapsed, 2))
        print("RTF:", summary["rtf"])
        print("Unicode errors:", summary["unicode_errors"])

        print("\nFULL TRANSCRIPT:")
        print(full_text)

    OUTPUT_PATH.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETED")
    print("=" * 60)

    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
