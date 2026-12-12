
import re
import unicodedata
from collections import Counter


def validate_transcript(text: str) -> dict:

    text = unicodedata.normalize("NFC", text).strip()

    if not text:
        return {
            "valid": False,
            "reason": "empty_transcript",
        }

    myanmar_count = sum(
        "\u1000" <= ch <= "\u109f"
        for ch in text
    )

    foreign_script_count = sum(
        "\u0e00" <= ch <= "\u0e7f"  # Thai
        or "\u0d80" <= ch <= "\u0dff"  # Sinhala
        for ch in text
    )

    words = text.split()

    repetition_ratio = 0.0

    if words:
        repetition_ratio = (
            Counter(words).most_common(1)[0][1]
            / len(words)
        )

    if len(words) >= 6 and repetition_ratio >= 0.65:
        return {
            "valid": False,
            "reason": "repeated_tokens",
        }

    if re.search(r"(.{1,8})\1{5,}", text):
        return {
            "valid": False,
            "reason": "repeated_pattern",
        }

    if foreign_script_count >= 5 and myanmar_count == 0:
        return {
            "valid": False,
            "reason": "unexpected_language",
        }

    if myanmar_count == 0:
        return {
            "valid": False,
            "reason": "no_myanmar_speech_review_required",
        }

    return {
        "valid": True,
        "reason": "passed_basic_checks",
    }
