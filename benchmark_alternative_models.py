
import os
import gc
import json
import time
import argparse
from pathlib import Path

import torch
import soundfile as sf

from transformers import (
    AutoProcessor,
    AutoModelForSpeechSeq2Seq,
    AutoModelForCTC
)

from zaykwet_extract import extract_prices
from zaykwet_asr_corrector import correct_transcript


# ==========================================
# CONFIGURATION
# ==========================================

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

BASE = Path(__file__).resolve().parent

CACHE_DIR = BASE / "models" / "hf_cache"

OUTPUT = BASE / "alternative_model_results.json"

DEVICE = "cpu"

torch.set_num_threads(4)

MODELS = {
    "tiny": {
        "id": str(
            BASE / "models" /
            "whisper-tiny-myanmar-source"
        ),
        "type": "whisper"
    },
    "base": {
        "id": str(
            BASE / "models" /
            "whisper-base-myanmar-source"
        ),
        "type": "whisper"
    },
    "mms": {
        "id": "myandev/Meta-MMS-300M-ASR",
        "type": "ctc"
    }
}


def load_audio(path):

    audio, sr = sf.read(
        str(path),
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        raise ValueError(
            "Audio must be 16000 Hz mono WAV"
        )

    return audio, sr


def load_model(config):

    model_id = config["id"]

    processor = AutoProcessor.from_pretrained(
        model_id,
        cache_dir=str(CACHE_DIR)
    )

    if config["type"] == "whisper":

        model = (
            AutoModelForSpeechSeq2Seq
            .from_pretrained(
                model_id,
                cache_dir=str(CACHE_DIR),
                dtype=torch.float32,
                low_cpu_mem_usage=True
            )
        )

    else:

        model = AutoModelForCTC.from_pretrained(
            model_id,
            cache_dir=str(CACHE_DIR),
            dtype=torch.float32,
            low_cpu_mem_usage=True
        )

    model = model.to(DEVICE).eval()

    return processor, model


def transcribe(
    processor,
    model,
    audio,
    sr,
    model_type
):

    inputs = processor(
        audio,
        sampling_rate=sr,
        return_tensors="pt",
        return_attention_mask=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        if model_type == "whisper":

            kwargs = {
                "language": "my",
                "task": "transcribe",
                "num_beams": 3,
                "do_sample": False,
                "max_new_tokens": 400,
                "return_timestamps": False
            }

            ids = model.generate(
                **inputs,
                **kwargs
            )

        else:

            logits = model(**inputs).logits

            ids = torch.argmax(
                logits,
                dim=-1
            )

    text = processor.batch_decode(
        ids,
        skip_special_tokens=True
    )[0]

    return text.strip()


def evaluate(text, expected):

    correction = correct_transcript(text)

    corrected = correction.corrected_text

    candidates = extract_prices(corrected)

    values = sorted({
        p.value
        for p in candidates
        if not p.rejected
    })

    return {
        "raw_text": text,
        "corrected_text": corrected,
        "detected_prices": values,
        "expected_price": expected,
        "exact_match": values == [expected],
        "unicode_error": "\ufffd" in text,
        "candidates": [
            {
                "value": p.value,
                "confidence": p.confidence,
                "surface": p.surface,
                "needs_review": p.needs_review,
                "rejected": p.rejected
            }
            for p in candidates
        ]
    }


def save_results(results):

    OUTPUT.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["tiny", "base", "mms", "all"],
        default="tiny"
    )

    parser.add_argument(
        "--audio",
        default=str(BASE / "test_audio.wav")
    )

    parser.add_argument(
        "--expected",
        type=int,
        default=35000
    )

    args = parser.parse_args()

    audio, sr = load_audio(args.audio)

    duration = len(audio) / sr

    print("=" * 60)
    print("ZayKwet AI - Alternative ASR Benchmark")
    print("=" * 60)
    print("Device:", DEVICE)
    print("Audio duration:", round(duration, 2))
    print("Expected price:", args.expected)

    selected = (
        list(MODELS)
        if args.model == "all"
        else [args.model]
    )

    results = []

    # Preserve previous model results.
    if OUTPUT.exists():
        try:
            results = json.loads(
                OUTPUT.read_text(encoding="utf-8")
            )
        except (ValueError, OSError):
            results = []

    for key in selected:

        config = MODELS[key]

        processor = None
        model = None

        print("\n" + "=" * 60)
        print("MODEL:", config["id"])
        print("=" * 60)

        try:

            t0 = time.perf_counter()

            processor, model = load_model(config)

            load_seconds = round(
                time.perf_counter() - t0,
                2
            )

            print(
                "Model loaded:",
                load_seconds,
                "seconds"
            )

            windows = [
                (0, 5),
                (0, 8),
                (0, 12)
            ]

            for start, end in windows:

                end = min(end, duration)

                if start >= end:
                    continue

                chunk = audio[
                    int(start * sr):int(end * sr)
                ]

                print("\nWindow:", start, "-", end)

                result = {
                    "model": config["id"],
                    "audio": str(args.audio),
                    "start": start,
                    "end": end,
                    "load_seconds": load_seconds
                }

                t1 = time.perf_counter()

                try:

                    text = transcribe(
                        processor,
                        model,
                        chunk,
                        sr,
                        config["type"]
                    )

                    evaluation = evaluate(
                        text,
                        args.expected
                    )

                    elapsed = (
                        time.perf_counter() - t1
                    )

                    result.update(evaluation)

                    result["seconds"] = round(
                        elapsed, 2
                    )

                    result["rtf"] = round(
                        elapsed / (end - start),
                        3
                    )

                    print("Raw:", text)

                    print(
                        "Corrected:",
                        evaluation["corrected_text"]
                    )

                    print(
                        "Prices:",
                        evaluation["detected_prices"]
                    )

                    print(
                        "Exact match:",
                        evaluation["exact_match"]
                    )

                    print(
                        "Unicode error:",
                        evaluation["unicode_error"]
                    )

                    print(
                        "Inference:",
                        result["seconds"]
                    )

                    print("RTF:", result["rtf"])

                except Exception as error:

                    result["error"] = str(error)

                    print("Inference error:", error)

                results.append(result)

                save_results(results)

        except Exception as error:

            print("Model error:", error)

            results.append({
                "model": config["id"],
                "error": str(error)
            })

            save_results(results)

        finally:

            del model
            del processor

            gc.collect()

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    for result in results:

        print(
            result["model"],
            "| Prices:",
            result.get("detected_prices", []),
            "| Exact:",
            result.get("exact_match", False),
            "| Seconds:",
            result.get("seconds", "-"),
            "| Error:",
            result.get("error", "None")
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
