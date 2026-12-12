
import json
import math
import argparse
from pathlib import Path


def select_price(
    record,
    min_margin=5.0,
    max_penalty=5.0,
    max_edit_cost=0.35
):

    candidates = record.get("candidates", [])
    baseline = record.get("baseline_score")

    if baseline is None or not math.isfinite(baseline):
        return {"price": None, "reason": "INVALID_BASELINE"}

    context = (
        record.get("general", "") + " " +
        record.get("numerical", "")
    ).replace(" ", "")

    has_price_context = any(
        cue in context
        for cue in (
            "ဈေးနှုန်း",
            "ဈျေးနှုန်း",
            "စျေးနှုန်း"
        )
    )

    if not has_price_context:
        return {"price": None, "reason": "NO_PRICE_CONTEXT"}

    unique = {}

    for candidate in candidates:

        price = candidate.get("price")
        score = candidate.get("score")

        if not isinstance(price, int) or price <= 0:
            continue

        if score is None or not math.isfinite(score):
            continue

        if price not in unique or score > unique[price]["score"]:
            unique[price] = candidate

    ranked = sorted(
        unique.values(),
        key=lambda c: c["score"],
        reverse=True
    )

    if len(ranked) < 2:
        return {"price": None, "reason": "INSUFFICIENT_CANDIDATES"}

    best, second = ranked[:2]

    margin = best["score"] - second["score"]

    penalty = baseline - best["score"]

    edit_cost = best.get("edit_cost", 1.0)

    accepted = (
        margin >= min_margin
        and penalty <= max_penalty
        and edit_cost <= max_edit_cost
    )

    return {
        "price": best["price"] if accepted else None,
        "best_candidate": best["price"],
        "candidate_margin": round(margin, 4),
        "correction_penalty": round(penalty, 4),
        "edit_cost": edit_cost,
        "status": (
            "EXPERIMENTAL_ACCEPTED"
            if accepted
            else "INSUFFICIENT_EVIDENCE"
        )
    }


def find_records(obj):

    if isinstance(obj, dict):

        if "candidates" in obj and "baseline_score" in obj:
            yield obj
        else:
            for value in obj.values():
                yield from find_records(value)

    elif isinstance(obj, list):

        for value in obj:
            yield from find_records(value)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("input")
    parser.add_argument("--margin", type=float, default=5.0)
    parser.add_argument("--penalty", type=float, default=5.0)
    parser.add_argument("--edit", type=float, default=0.35)

    args = parser.parse_args()

    path = Path(args.input)

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    results = []

    for record in find_records(data):

        decision = select_price(
            record,
            min_margin=args.margin,
            max_penalty=args.penalty,
            max_edit_cost=args.edit
        )

        results.append({
            "start": record.get("start"),
            "end": record.get("end"),
            **decision
        })

    prices = sorted({
        r["price"]
        for r in results
        if r.get("price") is not None
    })

    output = {
        "experimental_prices": prices,
        "decisions": results,
        "thresholds": {
            "margin": args.margin,
            "penalty": args.penalty,
            "edit": args.edit
        }
    }

    print(json.dumps(
        output,
        ensure_ascii=False,
        indent=2
    ))

    destination = path.with_name(
        path.stem + "_decision.json"
    )

    destination.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("Saved:", destination)


if __name__ == "__main__":
    main()
