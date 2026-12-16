
import re
import unicodedata

DIGITS = {
    "သုည": 0,
    "တစ်": 1,
    "တ": 1,
    "နှစ်": 2,
    "သုံး": 3,
    "လေး": 4,
    "ငါး": 5,
    "ခြောက်": 6,
    "ခုနစ်": 7,
    "ခုနှစ်": 7,
    "ရှစ်": 8,
    "ကိုး": 9,
}

UNITS = {
    "ဆယ်": 10,
    "ရာ": 100,
    "ထောင်": 1000,
    "သောင်း": 10000,
    "သိန်း": 100000,
    "သန်း": 1000000,
}

TRANSLATION = str.maketrans(
    "၀၁၂၃၄၅၆၇၈၉",
    "0123456789"
)

VARIANTS = {
    "ထောင့်": "ထောင်",
    "သောင်း့": "သောင်း",
    "ဆယ့်": "ဆယ်",
    "ဆယ့်": "ဆယ်",
}

TOKENS = sorted(
    set(DIGITS) | set(UNITS) | {"ခွဲ"},
    key=len,
    reverse=True
)

TOKEN_RE = re.compile(
    "|".join(map(re.escape, TOKENS))
)


def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\s\u200b\u200c\u200d]+", "", text)
    text = text.translate(TRANSLATION)

    for source, target in VARIANTS.items():
        text = text.replace(source, target)

    return text


def parse_number(text):
    text = normalize_text(text)

    if re.fullmatch(
        r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)",
        text
    ):
        return int(text.replace(",", ""))

    tokens = TOKEN_RE.findall(text)

    if not tokens or "".join(tokens) != text:
        return None

    total = 0
    pending = None
    last_unit = float("inf")

    for i, token in enumerate(tokens):

        if token in DIGITS:
            if pending is not None:
                return None
            pending = DIGITS[token]

        elif token in UNITS:
            unit = UNITS[token]

            if unit >= last_unit:
                return None

            if pending is None:
                if i == 0 and unit == 10:
                    pending = 1
                else:
                    return None

            if pending == 0:
                return None

            total += pending * unit
            last_unit = unit
            pending = None

        elif token == "ခွဲ":
            if (
                i != len(tokens) - 1
                or pending is not None
                or last_unit == float("inf")
            ):
                return None

            return total + last_unit // 2

    return total + (pending or 0)


if __name__ == "__main__":
    examples = [
        "သုံး ထောင့် ငါး ရာ",
        "နှစ်ထောင်ခွဲ",
        "တစ်သောင်းခွဲ",
        "သုံးသောင်းခုနစ်ထောင်ငါးရာ",
        "တစ်သိန်းနှစ်သောင်းငါးထောင်",
        "၂၅၇၅၀",
        "25,750",
        "တစ်သန်းခွဲ",
        "ဆယ်ခု",
    ]

    for text in examples:
        print(text, "=>", parse_number(text))
