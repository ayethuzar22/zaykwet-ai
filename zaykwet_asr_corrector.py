
import unicodedata
from dataclasses import dataclass


@dataclass
class CorrectionResult:
    raw_text: str
    corrected_text: str
    corrections: list
    needs_review: bool


# Vocabulary corrections only.
# Never guess monetary amounts.
CORRECTIONS = {
    "ဆေးနှုန်း": "ဈေးနှုန်း",
    "စျေးနှုန်း": "ဈေးနှုန်း",
}


def correct_transcript(text: str) -> CorrectionResult:

    raw = text

    corrected = unicodedata.normalize(
        "NFC", text
    )

    changes = []

    invalid_unicode = "\ufffd" in corrected

    for wrong, right in CORRECTIONS.items():

        if wrong in corrected:

            corrected = corrected.replace(
                wrong, right
            )

            changes.append({
                "original": wrong,
                "replacement": right
            })

    return CorrectionResult(
        raw_text=raw,
        corrected_text=corrected,
        corrections=changes,
        needs_review=(
            invalid_unicode or bool(changes)
        )
    )


if __name__ == "__main__":

    text = "သူရဲ့ ဆေးနှုန်းက သုံးသိန်းငါးသောင်းပါ"

    result = correct_transcript(text)

    print("Original:", result.raw_text)
    print("Corrected:", result.corrected_text)
    print("Corrections:", result.corrections)
    print("Needs review:", result.needs_review)
