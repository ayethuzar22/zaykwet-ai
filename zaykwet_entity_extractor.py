
import re

from zaykwet_number_normalizer import (
    normalize_text,
    parse_number,
    TOKENS,
)

WORD = "(?:" + "|".join(
    map(re.escape, TOKENS)
) + ")"

NUMBER = (
    rf"(?:[0-9]{{1,3}}(?:,[0-9]{{3}})+"
    rf"|[0-9]+|{WORD}+)"
)

PATTERNS = {
    "PRICE": [
        rf"(?P<num>{NUMBER})(?:ကျပ်|kyats?|mmk)",
        rf"(?:ကျပ်|kyats?|mmk)(?P<num>{NUMBER})",
        rf"(?:ဈေးနှုန်း|စျေးနှုန်း|ဈေး|စျေး)"
        rf"(?:က|ကျတော့|ကကျတော့|မှာ|ကတော့)*"
        rf"(?P<num>{NUMBER})"
        rf"(?!{WORD}|[0-9]|ခု|လုံး|ထည်|မျိုး|အိတ်)",
    ],
    "STOCK": [
        rf"(?P<num>{NUMBER})"
        rf"(?:ခု|လုံး|ထည်|အိတ်)?"
        rf"(?:ပဲ)?ကျန်(?:ပါ)?(?:တယ်|သေး)?",
        rf"(?:stock|လက်ကျန်)(?:က|မှာ)?"
        rf"(?P<num>{NUMBER})(?:ခု|လုံး|ထည်)?",
    ],
    "QUANTITY": [
        rf"(?P<num>{NUMBER})"
        rf"(?:ခု|လုံး|ထည်|အိတ်|ဘူး|pcs)"
    ],
}


def extract_entities(text):
    text = normalize_text(text)
    results = []
    occupied = []

    def overlaps(start, end):
        return any(
            start < b and end > a
            for a, b in occupied
        )

    for entity_type in ("PRICE", "STOCK", "QUANTITY"):
        for pattern in PATTERNS[entity_type]:
            for match in re.finditer(
                pattern, text, re.IGNORECASE
            ):
                start, end = match.span()

                if overlaps(start, end):
                    continue

                raw = match.group("num")
                value = parse_number(raw)

                if value is None or value <= 0:
                    continue

                results.append({
                    "type": entity_type,
                    "value": value,
                    "raw_number": raw,
                    "evidence": match.group(),
                    "start": start,
                    "end": end,
                    "status": "candidate",
                })

                occupied.append((start, end))

    for match in re.finditer(
        r"(?<![A-Za-z0-9])[A-Za-z][0-9]{2,4}"
        r"(?![A-Za-z0-9])",
        text
    ):
        if overlaps(*match.span()):
            continue

        results.append({
            "type": "PRODUCT_CODE",
            "value": match.group().upper(),
            "evidence": match.group(),
            "start": match.start(),
            "end": match.end(),
            "status": "candidate",
        })

    return sorted(
        results,
        key=lambda item: item["start"]
    )


if __name__ == "__main__":
    samples = [
        "သူ့ ရဲ့ ဈေး နှုန်း က ကျ တော့ "
        "သုံး ထောင့် ငါး ရာ ဖြစ် ပြီး တော့",
        "ဒီအိတ်လေးက နှစ်ထောင်ခွဲကျပ်ပါ",
        "သုံးခုယူမယ်",
        "ဆယ်ခုကျန်ပါတယ်",
        "Product code C21 ပါ",
    ]

    for sample in samples:
        print(sample)
        print(extract_entities(sample))
