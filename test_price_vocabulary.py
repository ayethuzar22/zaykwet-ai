
from zaykwet_extract import extract_prices

EXPECTED_PRICE = 35000

samples = [
    "ဈေးနှုန်းက သုံးသောင်းငါးထောင်ကျပ်ပါ",
    "ဈေးနှုန်းက သုံးသောင်းငါးထောင်ပါ",
    "ဈေးနှုန်းက သုံးသောင်းခွဲပါ",
    "သုံးသောင်းငါးထောင်ပဲပေးရမှာပါ",
    "၃၅၀၀၀ ကျပ်ပါ",
    "35000 ကျပ်ပါ",
    "35,000 ကျပ်ပါ"
]

passed = 0

for text in samples:
    candidates = extract_prices(text)

    values = [
        p.value for p in candidates
        if not p.rejected
    ]

    success = set(values) == {EXPECTED_PRICE}
    passed += int(success)

    print("\nInput:", text)
    print("Extracted:", values)
    print("Expected:", EXPECTED_PRICE)
    print("Result:", "PASS" if success else "FAIL")

print("\nPassed:", passed, "/", len(samples))
