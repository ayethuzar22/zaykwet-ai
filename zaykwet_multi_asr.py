
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import time
import argparse
from pathlib import Path

import torch
import soundfile as sf

from transformers import AutoProcessor, AutoModelForCTC

from zaykwet_extract import extract_prices
from zaykwet_asr_corrector import correct_transcript


BASE = Path(__file__).resolve().parent

MODEL_ID = "myandev/Meta-MMS-300M-ASR"

CACHE_DIR = BASE / "models" / "hf_cache"

OUTPUT = BASE / "multi_product_results.json"

torch.set_num_threads(4)


def load_audio(path):

    audio, sr = sf.read(
        str(path),
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        raise ValueError("Audio must be 16000 Hz")

    if len(audio) == 0:
        raise ValueError("Empty audio")

    return audio, sr


def generate_windows(duration, window=6, overlap=2):

    if not 0 <= overlap < window:
        raise ValueError("Invalid overlap")

    start = 0.0
    step = window - overlap

    while start < duration:

        end = min(start + window, duration)

        yield start, end

        if end >= duration:
            break

        start += step


def detect_prices(text):

    corrected = correct_transcript(
        text
    ).corrected_text

    candidates = []

    for price in extract_prices(corrected):

        if price.rejected:
            continue

        if price.value is None:
            continue

        if price.currency != "MMK":
            continue

        candidates.append({
            "value": int(price.value),
            "surface": str(price.surface),
            "confidence": float(price.confidence),
            "extractor_needs_review": bool(
                price.needs_review
            ),
            "needs_review": True
        })

    return corrected, candidates


def transcribe_window(
    processor,
    model,
    audio,
    sr
):

    inputs = processor(
        audio,
        sampling_rate=sr,
        return_tensors="pt"
    )

    with torch.inference_mode():

        logits = model(**inputs).logits

        ids = torch.argmax(
            logits,
            dim=-1
        )

    return processor.batch_decode(
        ids
    )[0].strip()


def build_price_events(windows):

    events = []

    for window in windows:

        for price in window["prices"]:

            value = price["value"]

            existing = None

            # Merge overlapping detections of
            # the same price into one candidate.
            for event in reversed(events):

                if (
                    event["price"] == value
                    and window["start"] < event["end"]
                    and window["end"] > event["start"]
                ):

                    existing = event
                    break

            if existing is not None:

                existing["start"] = min(
                    existing["start"],
                    window["start"]
                )

                existing["end"] = max(
                    existing["end"],
                    window["end"]
                )

                existing["support_windows"].append(
                    window["id"]
                )

                existing["confidence"] = max(
                    existing["confidence"],
                    price["confidence"]
                )

            else:

                events.append({
                    "event_id": len(events) + 1,
                    "product_name": None,
                    "product_code": None,
                    "price": value,
                    "start": window["start"],
                    "end": window["end"],
                    "confidence": price["confidence"],
                    "support_windows": [
                        window["id"]
                    ],
                    "status": "NEEDS_REVIEW",
                    "source": "ASR",
                    "timestamp_type": "window_range"
                })

    return sorted(
        events,
        key=lambda event: event["start"]
    )


def evaluate_recording(events, expected):

    detected = {
        event["price"]
        for event in events
    }

    expected = set(expected)

    matched = detected & expected

    precision = (
        len(matched) / len(detected)
        if detected else 0.0
    )

    recall = (
        len(matched) / len(expected)
        if expected else 0.0
    )

    return {
        "expected": sorted(expected),
        "detected": sorted(detected),
        "matched": sorted(matched),
        "missing": sorted(expected - detected),
        "unexpected": sorted(detected - expected),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "exact_match": detected == expected
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        default="test_audio.wav"
    )

    parser.add_argument(
        "--window",
        type=float,
        default=6.0
    )

    parser.add_argument(
        "--overlap",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--expected",
        nargs="+",
        type=int,
        default=None
    )

    args = parser.parse_args()

    path = Path(args.audio)

    if not path.is_absolute():
        path = BASE / path

    audio, sr = load_audio(path)

    duration = len(audio) / sr

    print("=" * 60)
    print("ZayKwet Multi-Product ASR")
    print("=" * 60)

    print("Audio:", path)
    print("Duration:", round(duration, 3))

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

    windows = []

    t0 = time.perf_counter()

    for index, (start, end) in enumerate(
        generate_windows(
            duration,
            args.window,
            args.overlap
        ),
        start=1
    ):

        chunk = audio[
            int(start * sr):int(end * sr)
        ]

        started = time.perf_counter()

        raw = transcribe_window(
            processor,
            model,
            chunk,
            sr
        )

        corrected, prices = detect_prices(raw)

        elapsed = time.perf_counter() - started

        record = {
            "id": index,
            "start": round(start, 3),
            "end": round(end, 3),
            "raw": raw,
            "corrected": corrected,
            "prices": prices,
            "inference_seconds": round(elapsed, 3)
        }

        windows.append(record)

        print("\nWindow:", index)
        print("Time:", start, "-", round(end, 3))
        print("Raw:", raw)
        print("Corrected:", corrected)

        print(
            "Prices:",
            [p["value"] for p in prices]
        )

        print("Seconds:", round(elapsed, 3))

    events = build_price_events(windows)

    elapsed = time.perf_counter() - t0

    result = {
        "audio": str(path),
        "duration": round(duration, 3),
        "window_size": args.window,
        "overlap": args.overlap,
        "windows": windows,
        "price_events": events,
        "processing_seconds": round(elapsed, 3),
        "rtf": round(elapsed / duration, 3)
    }

    # Ground truth is used only for evaluation.
    if args.expected is not None:

        result["evaluation"] = evaluate_recording(
            events,
            args.expected
        )

    OUTPUT.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("MULTI-PRODUCT SUMMARY")
    print("=" * 60)

    print("Windows:", len(windows))
    print("Price events:", len(events))

    for event in events:

        print(
            "Event:", event["event_id"],
            "| Price:", event["price"],
            "| Time:", event["start"],
            "-", event["end"],
            "| Status:", event["status"]
        )

    if "evaluation" in result:

        print(json.dumps(
            result["evaluation"],
            indent=2
        ))

    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
