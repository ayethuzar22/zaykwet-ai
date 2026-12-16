
import re
import unicodedata

DIGITS = str.maketrans(
    "၀၁၂၃၄၅၆၇၈၉",
    "0123456789"
)

WORDS = {
    "တစ်": 1,
    "နှစ်": 2,
    "သုံး": 3,
    "လေး": 4,
    "ငါး": 5,
    "ခြောက်": 6,
    "ခုနစ်": 7,
    "ခုနှစ်": 7,
    "ရှစ်": 8,
    "ကိုး": 9,
    "ဆယ်": 10,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

CODE = re.compile(
    r"(?<![a-z0-9])([a-z]\d{2,4})s?(?![a-z0-9])",
    re.I
)

UNITS = (
    r"ခု|လုံး|ထည်|ဘူး|အိတ်|"
    r"စုံ|ထုပ်|ချောင်း|တွဲ|pcs|items"
)


def understand_comment(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(DIGITS)
    text = text.lower().replace("’", "'").strip()

    if re.search(r"မ\s*ယူ|cancel|ဖျက်|\bnot\b", text):
        return {"intent": "cancel"}

    if re.search(r"ဘယ်လောက်|ရှိလား|ရလား|\?|price", text):
        return {"intent": "inquiry"}

    matches = list(CODE.finditer(text))

    if len(matches) != 1:
        return {"intent": "unresolved"}

    match = matches[0]
    code = match.group(1).upper()

    # Remove product code before reading quantity.
    rest = text[:match.start()] + " " + text[match.end():]

    rest = re.sub(
        r"\b(?:i'll take|i will take|i want|"
        r"take|order|please)\b",
        "", rest
    )

    rest = re.sub(
        r"ယူပေးပါ|ယူချင်ပါတယ်|ယူပါမယ်|"
        r"ယူမယ်|ယူပါ|ယူ|လိုချင်ပါတယ်",
        "", rest
    )

    rest = re.sub(r"\s+", "", rest)

    if not rest:
        return {
            "intent": "purchase",
            "code": code,
            "quantity": 1,
            "source": "default"
        }

    rest = re.sub(r"^[x×]", "", rest)
    rest = re.sub(rf"(?:{UNITS})$", "", rest)

    if rest.isascii() and rest.isdigit():
        quantity = int(rest)
    else:
        quantity = WORDS.get(rest)

    if quantity is None or not 1 <= quantity <= 999:
        return {
            "intent": "unresolved",
            "code": code,
            "quantity": None,
            "source": "uncertain"
        }

    return {
        "intent": "purchase",
        "code": code,
        "quantity": quantity,
        "source": "explicit"
    }


if __name__ == "__main__":
    samples = [
        "B22",
        "B22 2ခုယူမယ်",
        "B22 ၂ခုယူ",
        "B22 နှစ်ခုယူမယ်",
        "သုံးခု B22 ယူမယ်",
        "B22 x5",
        "I'll take two B22s",
        "B22 ဘယ်လောက်လဲ",
        "B22 မယူတော့ဘူး"
    ]

    for sample in samples:
        print(sample, understand_comment(sample))
