
import argparse
import json
from pathlib import Path

from zaykwet_freococo_asr import (
    transcribe_long_audio
)

from zaykwet_entity_extractor import (
    extract_entities
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--audio", required=True)
    parser.add_argument(
        "--chunk", type=float, default=12
    )
    parser.add_argument(
        "--overlap", type=float, default=2
    )
    parser.add_argument(
        "--out", default="freococo_benchmark.json"
    )
    parser.add_argument(
        "--expected", nargs="*", type=int
    )

    args = parser.parse_args()

    result = transcribe_long_audio(
        args.audio,
        chunk_seconds=args.chunk,
        overlap_seconds=args.overlap,
    )

    entities = []

    for segment in result["segments"]:
        found = extract_entities(segment["text"])

        for entity in found:
            entities.append({
                **entity,
                "start_sec": segment["start_sec"],
                "end_sec": segment["end_sec"],
                "segment_index": segment["index"],
                "timestamp_precision": "chunk",
            })

    prices = sorted({
        item["value"]
        for item in entities
        if item["type"] == "PRICE"
    })

    result["entities"] = entities
    result["distinct_prices"] = prices
    result["calibrated"] = False

    if args.expected is not None:
        expected = set(args.expected)
        detected = set(prices)

        tp = len(expected & detected)
        fp = len(detected - expected)
        fn = len(expected - detected)

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall /
            (precision + recall)
            if precision + recall else 0
        )

        result["evaluation"] = {
            "scope": "distinct_prices",
            "expected": sorted(expected),
            "detected": prices,
            "missing": sorted(expected - detected),
            "unexpected": sorted(detected - expected),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    Path(args.out).write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nDetected prices:", prices)
    print("Duration:", result["duration"])
    print("Processing:", result["processing_seconds"])
    print("RTF:", result["rtf"])
    print("Evaluation:", result.get("evaluation"))
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
