
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path

from zaykwet_extract import extract_prices
from zaykwet_asr_corrector import correct_transcript

BASE = Path(__file__).resolve().parent
MODEL = BASE / "models" / "nara-sar"


def recognize(audio, threads=4):

    command = [
        sys.executable,
        str(MODEL / "transcribe.py"),
        "--audio",
        str(audio),
        "--threads",
        str(threads),
        "--json"
    ]

    process = subprocess.run(
        command,
        cwd=str(MODEL),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        check=True
    )

    return json.loads(process.stdout)


def get_transcript(result):

    if isinstance(result, str):
        return result

    if isinstance(result, dict):

        for key in ("text", "transcript"):

            value = result.get(key)

            if isinstance(value, str):
                return value

        for key in ("segments", "chunks", "results"):

            if isinstance(result.get(key), list):
                return get_transcript(result[key])

    if isinstance(result, list):

        return " ".join(
            get_transcript(item)
            for item in result
        )

    raise ValueError(
        "Unsupported Nara JSON output format: "
        + str(result)[:500]
    )


def extract(text):

    corrected = correct_transcript(
        text
    ).corrected_text

    candidates = []

    for p in extract_prices(corrected):

        if p.rejected:
            continue

        if p.value is None:
            continue

        if p.currency != "MMK":
            continue

        candidates.append({
            "price": int(p.value),
            "surface": str(p.surface),
            "confidence": float(p.confidence),
            "needs_review": bool(p.needs_review)
        })

    return corrected, candidates


def evaluate(predicted, expected):

    predicted = set(predicted)
    expected = set(expected)

    tp = len(predicted & expected)
    fp = len(predicted - expected)
    fn = len(expected - predicted)

    return {
        "expected": sorted(expected),
        "predicted": sorted(predicted),
        "missing": sorted(expected - predicted),
        "unexpected": sorted(predicted - expected),
        "precision": tp / (tp + fp)
        if tp + fp else None,
        "recall": tp / (tp + fn)
        if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else None,
        "exact_match": predicted == expected
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        default="test_audio.wav"
    )

    parser.add_argument(
        "--expected",
        nargs="+",
        type=int,
        default=None
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4
    )

    parser.add_argument(
        "--out",
        default="nara_results.json"
    )

    args = parser.parse_args()

    audio = Path(args.audio)

    if not audio.is_absolute():
        audio = BASE / audio

    if not audio.is_file():
        raise FileNotFoundError(audio)

    if not (MODEL / "transcribe.py").is_file():
        raise FileNotFoundError(
            "Download Nara SAR first"
        )

    start = time.perf_counter()

    raw_result = recognize(
        audio,
        args.threads
    )

    raw_text = get_transcript(raw_result)

    corrected, candidates = extract(raw_text)

    detected = sorted({
        p["price"] for p in candidates
    })

    accepted = sorted({
        p["price"]
        for p in candidates
        if not p["needs_review"]
        and p["confidence"] >= 0.7
    })

    result = {
        "model": "Nara SAR INT8",
        "audio": str(audio),
        "raw_transcript": raw_text,
        "corrected_transcript": corrected,
        "detected_prices": detected,
        "accepted_prices": accepted,
        "candidates": candidates,
        "processing_seconds": round(
            time.perf_counter() - start,
            3
        )
    }

    if args.expected is not None:

        result["candidate_evaluation"] = evaluate(
            detected,
            args.expected
        )

        result["automatic_evaluation"] = evaluate(
            accepted,
            args.expected
        )

    output = BASE / args.out

    output.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ))

    print("Saved:", output)


if __name__ == "__main__":
    main()
