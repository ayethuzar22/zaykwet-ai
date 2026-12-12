
import re
import unicodedata
import json


DIGITS = {
    1: "တစ်",
    2: "နှစ်",
    3: "သုံး",
    4: "လေး",
    5: "ငါး",
    6: "ခြောက်",
    7: "ခုနစ်",
    8: "ရှစ်",
    9: "ကိုး"
}

UNITS = [
    (100000, "သိန်း"),
    (10000, "သောင်း"),
    (1000, "ထောင်"),
    (100, "ရာ"),
    (10, "ဆယ်")
]


def normalize(text):

    text = unicodedata.normalize(
        "NFC", text
    )

    return re.sub(r"\s+", "", text)


def edit_distance(a, b):

    previous = list(range(len(b) + 1))

    for i, x in enumerate(a, 1):

        current = [i]

        for j, y in enumerate(b, 1):

            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (x != y)
            ))

        previous = current

    return previous[-1]


def number_to_myanmar(value):

    if not 0 < value < 1000000:
        raise ValueError("Unsupported amount")

    parts = []

    for unit, word in UNITS:

        digit, value = divmod(value, unit)

        if digit:
            parts.append(DIGITS[digit] + word)

    if value:
        parts.append(DIGITS[value])

    return "".join(parts)


def build_lexicon():

    # General vocabulary, not test-specific prices.
    values = set(range(100, 10000, 100))

    values.update(
        range(10000, 100000, 500)
    )

    values.update(
        range(100000, 1000000, 1000)
    )

    lexicon = {}

    for value in sorted(values):

        phrase = number_to_myanmar(value)

        lexicon[phrase] = value

    for digit, word in DIGITS.items():

        for unit, label in UNITS[:3]:

            lexicon[word + label + "ခွဲ"] = (
                digit * unit + unit // 2
            )

    return lexicon


LEXICON = build_lexicon()


def recover_number(fragment, top_k=5):

    fragment = normalize(fragment)

    if len(fragment) < 5:
        return []

    ranked = {}

    for phrase, value in LEXICON.items():

        if abs(len(phrase) - len(fragment)) > 4:
            continue

        distance = edit_distance(
            fragment, phrase
        )

        similarity = 1 - (
            distance /
            max(len(fragment), len(phrase))
        )

        if similarity < 0.60:
            continue

        candidate = {
            "price": value,
            "phrase": phrase,
            "similarity": round(similarity, 4),
            "edit_distance": distance,
            "source": fragment,
            "status": "CANDIDATE"
        }

        old = ranked.get(value)

        if (
            old is None
            or similarity > old["similarity"]
        ):
            ranked[value] = candidate

    return sorted(
        ranked.values(),
        key=lambda item: (
            -item["similarity"],
            item["edit_distance"]
        )
    )[:top_k]


def extract_price_fragment(text):

    text = normalize(text)

    pattern = (
        r"(?:ဈေးနှုန်း|စျေးနှုန်း|ဈျေးနှုန်း)"
        r"(?:က)?"
        r"(?:ကျတော့|ကြတော့|တော့)?"
        r"(.+?)"
        r"(?:ဖြစ်ပြီးတော့|ဖြစ်ပြီး|ကျပ်ပါ|ပါပဲ)"
    )

    match = re.search(pattern, text)

    if match:
        return match.group(1)

    return None


def analyze(text):

    fragment = extract_price_fragment(text)

    if fragment is None:

        return {
            "text": text,
            "status": "NO_PRICE_FRAGMENT",
            "candidates": []
        }

    return {
        "text": text,
        "fragment": fragment,
        "status": "CANDIDATE_RECOVERY",
        "candidates": recover_number(fragment)
    }


if __name__ == "__main__":

    examples = [
        "သူ့ရဲ့ ဈေးနှုန်းကကျတော့ သးထောင်ငါရဖြစ်ပြီးတော့",
        "ဈေးနှုန်းက သုံးသောင်းငါးထောင်ကျပ်ပါ",
        "ဈေးနှုန်းက နှစ်သောင်းငါးထောင်ကျပ်ပါ"
    ]

    for text in examples:

        print(json.dumps(
            analyze(text),
            ensure_ascii=False,
            indent=2
        ))
