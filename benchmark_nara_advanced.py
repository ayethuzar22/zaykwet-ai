
import os
import sys
import json
import time
import re
import argparse
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

from zaykwet_extract import extract_prices
from zaykwet_asr_corrector import correct_transcript


BASE = Path(__file__).resolve().parent
MODEL = BASE / "models" / "nara-sar"

DIGITS = str.maketrans(
    "၀၁၂၃၄၅၆၇၈၉",
    "0123456789"
)


def recognize(audio, precision, threads):

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    command = [
        sys.executable,
        str(MODEL / "transcribe.py"),
        "--audio", str(audio),
        "--precision", precision,
        "--threads", str(threads),
        "--json"
    ]

    started = time.perf_counter()

    process = subprocess.run(
        command,
        cwd=str(MODEL),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=300
    )

    if process.returncode != 0:
        raise RuntimeError(process.stderr)

    result = json.loads(process.stdout)

    result["wall_seconds"] = round(
        time.perf_counter() - started, 3
    )

    return result


def normalize(text):

    text = correct_transcript(
        text
    ).corrected_text

    return text.translate(DIGITS)


def extract(text):

    normalized = normalize(text)

    accepted = set()
    candidates = set()

    for p in extract_prices(normalized):

        if p.rejected:
            continue

        if p.value is None:
            continue

        if p.currency != "MMK":
            continue

        candidates.add(int(p.value))

        if (
            not p.needs_review
            and p.confidence >= 0.7
        ):
            accepted.add(int(p.value))

    # Identify incomplete numeric expressions.
    # Do not invent missing currency units.
    incomplete = []

    pattern = (
        r"(?:ဈေးနှုန်း|ဈေး)"
        r"[\s\S]{0,30}?"
        r"(?<!\d)(\d{1,2})(?!\d)"
    )

    for match in re.finditer(
        pattern, normalized
    ):

        suffix = normalized[
            match.end():match.end() + 12
        ].lstrip()

        if not suffix.startswith((
            "ရာ", "ထောင်", "သောင်း",
            "သိန်း", "ကျပ်", "MMK"
        )):

            incomplete.append({
                "number": int(match.group(1)),
                "status": "UNIT_MISSING",
                "surface": match.group(0)
            })

    return {
        "normalized": normalized,
        "candidates": sorted(candidates),
        "accepted": sorted(accepted),
        "incomplete_numbers": incomplete
    }


def evaluate(predicted, expected):

    p = set(predicted)
    g = set(expected)

    tp = len(p & g)
    fp = len(p - g)
    fn = len(g - p)

    return {
        "predicted": sorted(p),
        "expected": sorted(g),
        "missing": sorted(g - p),
        "unexpected": sorted(p - g),
        "precision": (
            tp / (tp + fp)
            if tp + fp else None
        ),
        "recall": (
            tp / (tp + fn)
            if tp + fn else None
        ),
        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else None
        ),
        "exact_match": p == g
    }


def windows(duration, size, overlap):

    start = 0.0

    while start < duration:

        end = min(start + size, duration)

        yield start, end

        if end >= duration:
            break

        start += size - overlap


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        default="test_audio.wav"
    )

    parser.add_argument(
        "--precision",
        nargs="+",
        choices=["int8", "fp32"],
        default=["int8"]
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4
    )

    parser.add_argument(
        "--window",
        type=float,
        default=8.0
    )

    parser.add_argument(
        "--overlap",
        type=float,
        default=3.0
    )

    parser.add_argument(
        "--expected",
        nargs="+",
        type=int,
        default=None
    )

    parser.add_argument(
        "--out",
        default="nara_advanced_results.json"
    )

    args = parser.parse_args()

    if not 0 <= args.overlap < args.window:
        raise ValueError("Invalid window settings")

    audio_path = Path(args.audio).resolve()

    audio, sr = sf.read(
        str(audio_path),
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000 or len(audio) == 0:
        raise ValueError(
            "Use non-empty 16 kHz audio"
        )

    duration = len(audio) / sr

    results = []
    summaries = {}

    with tempfile.TemporaryDirectory() as temp:

        folder = Path(temp)

        clips = [
            (0.0, duration, audio_path, "full")
        ]

        for i, (start, end) in enumerate(
            windows(
                duration,
                args.window,
                args.overlap
            )
        ):

            clip = folder / f"clip_{i}.wav"

            sf.write(
                str(clip),
                audio[int(start*sr):int(end*sr)],
                sr,
                subtype="PCM_16"
            )

            clips.append(
                (start, end, clip, "window")
            )

        for precision in args.precision:

            evidence = {}
            failed = 0
            total_seconds = 0.0

            for start, end, clip, kind in clips:

                print(
                    "\nModel:", precision,
                    "| Time:", start,
                    "-", round(end, 3),
                    flush=True
                )

                try:

                    raw = recognize(
                        clip,
                        precision,
                        args.threads
                    )

                    text = raw["text"]

                    extraction = extract(text)

                    record = {
                        "precision": precision,
                        "kind": kind,
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "text": text,
                        "seconds": raw["wall_seconds"],
                        **extraction
                    }

                    total_seconds += record["seconds"]

                    results.append(record)

                    print("Text:", text)
                    print(
                        "Accepted:",
                        extraction["accepted"]
                    )
                    print(
                        "Incomplete:",
                        extraction["incomplete_numbers"]
                    )

                    for price in extraction["accepted"]:

                        evidence.setdefault(
                            price, []
                        ).append({
                            "kind": kind,
                            "start": start,
                            "end": end
                        })

                except Exception as error:

                    failed += 1

                    results.append({
                        "precision": precision,
                        "start": start,
                        "end": end,
                        "error": str(error)
                    })

                    print("Error:", error)

            # Require complete extracted prices
            # supported by multiple recognition runs.
            # Overlapping windows are correlated,
            # not independent confirmations.

            predicted = sorted(
                price
                for price, supports in evidence.items()
                if len(supports) >= 2
            )

            summary = {
                "single_run_prices": sorted(evidence),
                "automatic_prices": predicted,
                "evidence": evidence,
                "successful_processing_seconds": round(
                    total_seconds, 3
                ),
                "failed_runs": failed
            }

            if args.expected is not None:

                summary["evaluation"] = evaluate(
                    predicted,
                    args.expected
                )

                summary["single_run_evaluation"] = (
                    evaluate(
                        evidence.keys(),
                        args.expected
                    )
                )

            summaries[precision] = summary

    output = {
        "audio": str(audio_path),
        "duration": duration,
        "summaries": summaries,
        "recognition_runs": results
    }

    Path(args.out).write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nFINAL SUMMARY")

    print(json.dumps(
        summaries,
        ensure_ascii=False,
        indent=2
    ))

    print("Saved:", args.out)


if __name__ == "__main__":
    main()
