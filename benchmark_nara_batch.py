
import json
import argparse
from pathlib import Path

import soundfile as sf

from benchmark_nara_advanced import (
    recognize,
    extract
)

BASE = Path(__file__).resolve().parent
FOLDER = BASE / "nara_price_audio"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--precision",
        choices=["int8", "fp32"],
        default="int8"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    args = parser.parse_args()

    files = sorted(FOLDER.glob("*.wav"))

    if args.limit > 0:
        files = files[:args.limit]

    if not files:
        raise FileNotFoundError(
            "Generate diagnostic audio first"
        )

    output = BASE / (
        f"nara_batch_{args.precision}.json"
    )

    results = []

    for index, path in enumerate(files, 1):

        print("\n" + "=" * 60)

        print(
            f"Test {index}/{len(files)}",
            path.name
        )

        record = {
            "audio": path.name,
            "precision": args.precision
        }

        try:

            raw = recognize(
                path,
                args.precision,
                args.threads
            )

            text = raw["text"]
            information = extract(text)

            duration = sf.info(
                str(path)
            ).duration

            record.update({
                "text": text,
                "seconds": raw["wall_seconds"],
                "rtf": round(
                    raw["wall_seconds"] / duration,
                    3
                ),
                **information
            })

            print("Text:", text)

            print(
                "Accepted prices:",
                information["accepted"]
            )

            print(
                "Incomplete:",
                information["incomplete_numbers"]
            )

        except Exception as error:

            record["error"] = str(error)
            print("Error:", error)

        results.append(record)

        output.write_text(
            json.dumps(
                results,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    successful = [
        r for r in results
        if "error" not in r
    ]

    with_prices = [
        r for r in successful
        if r["accepted"]
    ]

    print("\nFINAL SUMMARY")
    print("Total tests:", len(results))
    print("Successful:", len(successful))
    print("Failed:", len(results)-len(successful))
    print("Runs with prices:", len(with_prices))

    for record in with_prices:

        print(
            record["audio"],
            "->",
            record["accepted"]
        )

    print("Saved:", output)


if __name__ == "__main__":
    main()
