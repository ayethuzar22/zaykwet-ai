"""
zaykwet_extract.py - Product code and price (MMK) extraction for ZayKwet AI.

Rule-based core + light statistical layer:
    * a grammar-based Myanmar number parser (spoken words, digits, mixed, "ခွဲ", "25k")
    * context rules that decide whether a number is a price, a quantity, a time, a percentage...
    * hand-set confidence scores (weights in `CONF`; replace with a logistic regression over the
      same flags once you have labelled data)
    * session-level plausibility check (`plausibility_flags`) and catalog fuzzy matching
      (`resolve_against_catalog`) to catch ASR digit errors

Public API
----------
    normalize_transcript(text)               -> str       (NFC, Myanmar digits -> ASCII, "25,000" -> "25000")
    parse_number(text)                       -> ParsedNumber | None   (one number expression)
    extract_codes(text, cfg)                 -> [CodeCandidate]
    extract_prices(text, cfg)                -> [PriceCandidate]
    pair_codes_prices(codes, prices)         -> [ProductMention]
    extract_all(text, cfg, catalog=None)     -> ExtractionResult      (one call for the pipeline)
    resolve_against_catalog(code, catalog)   -> CodeCandidate
    plausibility_flags(value, history)       -> [str]

All character spans refer to the NORMALISED text (`normalize_transcript(text)`).

Where confidence scores and fallback flags are returned (and why)
-----------------------------------------------------------------
Every candidate carries `confidence` (0-1), `flags` (warnings) and `evidence` (supporting cues).
The UI turns `needs_review=True` into the yellow "check this" state. Key flags:

    range_ambiguous        "နှစ်သုံးထောင်" = 2-3 thousand. value=None, `alternatives` holds both readings.
    implied_trailing_unit  "နှစ်သောင်းငါး" is read as 25,000 (shorthand); the literal reading
                           (20,005) is returned in `alternatives`.
    out_of_order           units not in descending order ("နှစ်ထောင်တစ်သောင်း"); value is unreliable.
    implicit_one           bare unit ("ထောင်ခွဲ" = 1,500, "ရာ" = 100); no multiplier was spoken.
    approximate / lower_bound   "သုံးထောင်လောက်", "သုံးထောင်ကျော်": the seller did not give an exact price.
    denomination_context   "နှစ်ထောင်တန်" (a 2,000-kyat note / "worth 2,000"), may not be an item price.
    non_mmk_currency       dollars / baht / yuan detected: border-trade case, do not treat as MMK.
    digit_sequence         price read digit by digit; needs a currency cue or a plausibility check.
    ambiguous_boundary     spoken code digits run straight into a spoken price ("အေ တစ်နှစ် နှစ်ထောင်").
    spaced_letter_digits   "a 5": letter and digits separated, weaker evidence for a code.
    zawgyi_suspected       the text looks like Zawgyi, so every lexicon match is unreliable.
    no_left_boundary       number word glued to a Myanmar consonant; may be part of another word.

Lexicon note
------------
The Burmese spellings below were written from knowledge of standard usage and are checked only
for self-consistency by the unit tests. Verify them (and add colloquial variants) against your own
ASR output and a native speaker before trusting the numbers in the thesis. Move them to
lexicons/*.yaml when they stabilise.
"""
from __future__ import annotations

import math
import re
import statistics
import unicodedata
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

Num = Union[int, Decimal]


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _alt(words: Iterable[str]) -> str:
    """Regex alternation, longest first so that "ထောင့်" wins over "ထောင်"."""
    return "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))


# =============================================================================
# 1. Lexicon
# =============================================================================
DIGIT_WORDS: Dict[str, int] = {_nfc(k): v for k, v in {
    "သုည": 0, "တစ်": 1, "နှစ်": 2, "သုံး": 3, "လေး": 4, "ငါး": 5,
    "ခြောက်": 6, "ခုနစ်": 7, "ခုနှစ်": 7, "ရှစ်": 8, "ကိုး": 9,
}.items()}
TEN_WORDS = tuple(_nfc(w) for w in ("ဆယ်", "ဆယ့်"))                 # 10 (ဆယ့် = connective form)
HUNDRED_WORDS = tuple(_nfc(w) for w in ("ရာ", "ရာ့"))                # 100
BIG_WORDS: Dict[str, int] = {_nfc(k): v for k, v in {
    "ထောင်": 10 ** 3, "ထောင့်": 10 ** 3, "သောင်း": 10 ** 4, "သိန်း": 10 ** 5, "သန်း": 10 ** 6,
}.items()}
HALF_WORD = _nfc("ခွဲ")                                              # "and a half" of the previous unit

# Compounds that CONTAIN number words but are not numbers. Masked before tokenisation.
PERCENT_WORD = _nfc("ရာခိုင်နှုန်း")
NON_NUMBER_WORDS = tuple(_nfc(w) for w in ("ရာသီ", "ရာထူး", "ထောင်ကျ", "ထောင်ချောက်", "သုံးစွဲ"))

# Spoken Latin letter names used for codes. Extend/verify against real ASR output.
LETTER_NAMES: Dict[str, str] = {_nfc(k): v for k, v in {
    "အေ": "A", "ဘီ": "B", "စီ": "C", "ဒီ": "D", "အီး": "E", "အက်ဖ်": "F", "ဂျီ": "G",
    "အိတ်ချ်": "H", "အိုင်": "I", "ဂျေ": "J", "ကေ": "K", "အယ်လ်": "L", "အမ်": "M", "အန်": "N",
    "အို": "O", "ပီ": "P", "ကျူး": "Q", "အာ": "R", "အက်စ်": "S", "တီ": "T", "ယူ": "U", "ဗွီ": "V",
}.items()}
# Names that are also ordinary words ("ဒီ" = this, "ယူ" = take): accepted only after a cue word.
CUE_REQUIRED_LETTERS = {_nfc(w) for w in ("ဒီ", "ယူ", "အို", "အာ")}

CUE_RE = re.compile(r"(?i)(?:code|cf|no\.?|#|" + _alt(_nfc(w) for w in ("ကုဒ်", "ကုတ်", "နံပါတ်", "အမှတ်"))
                    + r")\s*$")
PRICE_CUE_RE = re.compile(r"(?i)(?:price|" + _alt(_nfc(w) for w in ("ဈေး", "စျေး", "တန်ဖိုး", "ကျသင့်")) + r")")

CURRENCIES: Dict[str, str] = {_nfc(k): v for k, v in {
    "ကျပ်": "MMK", "ဒေါ်လာ": "USD", "ဘတ်": "THB", "ယွမ်": "CNY",
    "kyats": "MMK", "kyat": "MMK", "mmk": "MMK", "ks": "MMK", "usd": "USD", "baht": "THB", "thb": "THB",
    "yuan": "CNY", "cny": "CNY",
}.items()}
CURRENCY_RE = re.compile(r"(?i)(" + _alt(CURRENCIES) + r")(?![A-Za-z])")

APPROX_WORDS = tuple(_nfc(w) for w in ("လောက်", "ခန့်", "ဝန်းကျင်"))
LOWER_BOUND_WORD = _nfc("ကျော်")
EXACT_WORD = _nfc("တိတိ")
QUANTITY_CLASSIFIERS = tuple(_nfc(w) for w in (
    "ခု", "ထည်", "ဘူး", "အိတ်", "ထုပ်", "ကောင်", "ယောက်", "ကီလို", "ပိဿာ", "တင်း", "လုံး", "ခွက်", "ပုလင်း", "အတွဲ"))
TIME_WORDS = tuple(_nfc(w) for w in ("နာရီ", "မိနစ်", "စက္ကန့်", "ရက်", "ပတ်"))
DENOMINATION_WORD = _nfc("တန်")
VALUE_WORD = _nfc("တန်ဖိုး")


# =============================================================================
# 2. Configuration, confidence weights, containers
# =============================================================================
@dataclass
class ExtractionConfig:
    min_price: int = 100             # below this a number is a quantity/id unless a currency word follows
    max_price: int = 50_000_000      # above this: kept but flagged out_of_range
    review_threshold: float = 0.75   # below this confidence -> needs_review
    max_code_digits: int = 3
    pair_max_gap_chars: int = 60     # max distance between a code and its price


# Hand-set weights. Keys are flag/evidence names. Replace with learned weights later.
CONF: Dict[str, float] = {
    "currency_marker": +0.15, "price_cue": +0.05, "exact_word": +0.03,
    "implied_trailing_unit": -0.15, "implicit_one": -0.05, "out_of_order": -0.30,
    "no_left_boundary": -0.05, "approximate": -0.05, "lower_bound": -0.05,
    "denomination_context": -0.20, "out_of_range": -0.30, "zawgyi_suspected": -0.20,
    "k_suffix": -0.0, "below_typical_price": -0.10,
}
REVIEW_FLAGS = {"range_ambiguous", "out_of_order", "implied_trailing_unit", "non_mmk_currency",
                "digit_sequence", "zawgyi_suspected", "denomination_context", "out_of_range",
                "ambiguous_boundary"}


@dataclass
class ParsedNumber:
    value: Optional[int]
    flags: List[str] = field(default_factory=list)
    alternatives: List[int] = field(default_factory=list)
    has_unit: bool = False
    kind: str = "spoken"              # literal | spoken | mixed | digit_sequence | bare_digit
    starts_with_unit: bool = False


@dataclass
class PriceCandidate:
    value: Optional[int]
    currency: str
    surface: str
    span: Tuple[int, int]
    confidence: float
    flags: List[str]
    evidence: List[str]
    alternatives: List[int]
    needs_review: bool
    rejected: bool = False
    reject_reason: Optional[str] = None


@dataclass
class CodeCandidate:
    code: str                         # canonical, e.g. "A12", "B05"
    letter: str
    digits: str                       # as spoken/written, leading zeros kept
    surface: str
    span: Tuple[int, int]
    confidence: float
    flags: List[str]
    evidence: List[str]

    @property
    def key(self) -> str:
        """Matching key without leading zeros: "B05" -> "B5". Use this against the catalog."""
        return f"{self.letter}{int(self.digits)}"


@dataclass
class ProductMention:
    code: Optional[CodeCandidate]
    price: Optional[PriceCandidate]
    confidence: float
    flags: List[str]


@dataclass
class ExtractionResult:
    norm_text: str
    codes: List[CodeCandidate]
    prices: List[PriceCandidate]
    mentions: List[ProductMention]
    flags: List[str]


# =============================================================================
# 3. Normalisation
# =============================================================================
_MY_DIGITS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_ZAWGYI_RE = re.compile("(?:^|[\\s\u104a\u104b])\u1031[\u1000-\u1021]|\u1031[\u103b-\u103e]|[\u1060-\u1097]")


def normalize_transcript(text: str) -> str:
    """NFC, drop zero-width chars, Myanmar digits -> ASCII, remove thousands commas ("25,000" -> "25000")."""
    t = _ZERO_WIDTH.sub("", unicodedata.normalize("NFC", text))
    return _THOUSANDS.sub("", t.translate(_MY_DIGITS))


def zawgyi_suspected(text: str) -> bool:
    """Cheap heuristic: Zawgyi puts the vowel sign "ေ" BEFORE the consonant. Not a full detector."""
    return bool(_ZAWGYI_RE.search(text))


# =============================================================================
# 4. Number tokenizer and grammar
# =============================================================================
_TOKEN_RE = re.compile(
    r"(?P<litk>\d+(?:\.\d+)?[ ]?[kK](?![A-Za-z]))"
    r"|(?P<lit>\d+(?:\.\d+)?)"
    rf"|(?P<dig>{_alt(DIGIT_WORDS)})"
    rf"|(?P<ten>{_alt(TEN_WORDS)})"
    rf"|(?P<hun>{_alt(HUNDRED_WORDS)})"
    rf"|(?P<big>{_alt(BIG_WORDS)})"
    rf"|(?P<half>{re.escape(HALF_WORD)})"
)
_UNIT_KINDS = ("ten", "hun", "big")


@dataclass
class _Tok:
    kind: str            # lit | dig | ten | hun | big | half
    value: Num
    start: int
    end: int
    text: str


def _mask_non_numbers(t: str) -> str:
    """Hide words that merely CONTAIN number words; keep length so spans stay valid."""
    t = t.replace(PERCENT_WORD, "%" + "\x01" * (len(PERCENT_WORD) - 1))
    for w in NON_NUMBER_WORDS:
        if w == _nfc("ထောင်ကျ"):
            t = re.sub(re.escape(w) + r"(?!ပ်)", lambda m: "\x01" * len(m.group()), t)
        else:
            t = t.replace(w, "\x01" * len(w))
    return t


def _tokenize_numbers(text: str) -> List[_Tok]:
    toks: List[_Tok] = []
    for m in _TOKEN_RE.finditer(text):
        kind, s = m.lastgroup, m.group()
        if kind == "litk":                                     # "25k" -> 25 x 1000
            num = re.match(r"\d+(?:\.\d+)?", s).group()
            toks.append(_Tok("lit", Decimal(num), m.start(), m.start() + len(num), num))
            toks.append(_Tok("big", 1000, m.end() - 1, m.end(), "k"))
        elif kind == "lit":
            toks.append(_Tok("lit", Decimal(s) if "." in s else int(s), m.start(), m.end(), s))
        elif kind == "dig":
            toks.append(_Tok("dig", DIGIT_WORDS[s], m.start(), m.end(), s))
        elif kind == "ten":
            toks.append(_Tok("ten", 10, m.start(), m.end(), s))
        elif kind == "hun":
            toks.append(_Tok("hun", 100, m.start(), m.end(), s))
        elif kind == "big":
            toks.append(_Tok("big", BIG_WORDS[s], m.start(), m.end(), s))
        else:
            toks.append(_Tok("half", 0, m.start(), m.end(), s))
    return toks


def _group_runs(tokens: Sequence[_Tok], text: str) -> List[List[_Tok]]:
    """Tokens separated only by up to 2 whitespace chars form one number expression."""
    runs: List[List[_Tok]] = []
    cur: List[_Tok] = []
    for t in tokens:
        if cur:
            gap = text[cur[-1].end:t.start]
            if gap.strip() == "" and len(gap) <= 2 and not (cur[-1].kind == "lit" and t.kind == "lit"):
                cur.append(t)
                continue
            runs.append(cur)
            cur = []
        cur.append(t)
    if cur:
        runs.append(cur)
    return runs


def _finalize(v: Num, flags: List[str]) -> Optional[int]:
    if isinstance(v, Decimal):
        if v != v.to_integral_value():
            flags.append("fractional")
            return None
        return int(v)
    return int(v)


def parse_number_tokens(tokens: Sequence[_Tok]) -> ParsedNumber:
    """
    Grammar (descending magnitude):  [group] သန်း [group] သိန်း [group] သောင်း [group] ထောင်
                                     [digit] ရာ [digit] ဆယ် [digit]          (+ optional ခွဲ)
    A big unit multiplies the small groups spoken since the previous big unit
    ("နှစ်ဆယ့်ငါးထောင်" = 25 x 1000). "ခွဲ" adds half of the preceding unit.
    """
    total: Num = 0
    group: Num = 0
    pending: List[Tuple[Num, bool]] = []          # (value, is_spoken_digit_word)
    flags: List[str] = []
    alternatives: List[int] = []
    range_alts: List[int] = []
    last_big: Optional[int] = None
    last_small: Optional[int] = None
    last_unit: Optional[Tuple[int, bool]] = None  # (scale, is_big)
    halves, has_unit = 0, False

    for t in tokens:
        if t.kind in ("lit", "dig"):
            if halves:
                flags.append("digits_after_half")
            pending.append((t.value, t.kind == "dig"))
        elif t.kind in _UNIT_KINDS:
            scale, is_big, has_unit = int(t.value), t.kind == "big", True
            if t.text == "k":
                flags.append("k_suffix")
            if len(pending) > 1 and all(w for _, w in pending):       # "နှစ်သုံးထောင်" = 2-3 thousand
                flags.append("range_ambiguous")
                base = group if is_big else 0
                range_alts = [int((total + (base + v) * scale) if is_big else (total + group + v * scale))
                              for v, _ in pending]
                m: Optional[Num] = pending[-1][0]
            elif len(pending) > 1:
                flags.append("invalid_sequence")
                m = pending[-1][0]
            else:
                m = pending[0][0] if pending else None
            pending = []
            if is_big:
                mult: Num = group + (m if m is not None else 0)
                if mult == 0:
                    mult = 1
                    flags.append("implicit_one")
                if last_big is not None and scale >= last_big:
                    flags.append("out_of_order")
                total += mult * scale
                group, last_big, last_small = 0, scale, None
            else:
                if m is None:
                    m = 1
                    flags.append("implicit_one")
                if last_small is not None and scale >= last_small:
                    flags.append("out_of_order")
                group += m * scale
                last_small = scale
            last_unit = (scale, is_big)
        else:  # half
            if pending or last_unit is None:
                flags.append("half_without_unit")
                return ParsedNumber(None, flags, [], has_unit, "spoken")
            halves += 1
            if halves > 1:
                flags.append("multiple_half")
            scale, is_big = last_unit
            if is_big:
                total += scale // 2
            else:
                group += scale // 2

    kind = _kind_of(tokens)
    if pending:
        if last_unit is None:                                         # no unit at all
            if all(w for _, w in pending):
                digits = "".join(str(int(v)) for v, _ in pending)
                flags.append("digit_sequence" if len(pending) > 1 else "bare_digit")
                return ParsedNumber(int(digits), flags, [], False,
                                    "digit_sequence" if len(pending) > 1 else "bare_digit")
            if len(pending) == 1:
                v = _finalize(pending[0][0], flags)
                return ParsedNumber(v, flags, [], False, "literal", False)
            flags.append("invalid_sequence")
            return ParsedNumber(None, flags, [], False, kind)
        if len(pending) == 1:
            v, is_word = pending[0]
            scale, is_big = last_unit
            if is_word:
                if scale == 10:                                       # "ဆယ့်ငါး": regular form
                    group += v
                else:                                                 # "နှစ်သောင်းငါး": shorthand
                    alternatives.append(int(total + group + v))
                    group += v * (scale // 10)
                    flags.append("implied_trailing_unit")
            elif v < scale:
                group += v
                flags.append("mixed_digits_words")
            else:
                flags.append("invalid_tail")
                return ParsedNumber(None, flags, [], has_unit, kind)
        else:
            flags.append("trailing_digits")
            return ParsedNumber(None, flags, [], has_unit, kind)

    if "range_ambiguous" in flags:
        return ParsedNumber(None, flags, range_alts, has_unit, kind, tokens[0].kind in _UNIT_KINDS)
    value = _finalize(total + group, flags)
    return ParsedNumber(value, flags, alternatives, has_unit, kind, tokens[0].kind in _UNIT_KINDS)


def _kind_of(tokens: Sequence[_Tok]) -> str:
    has_lit = any(t.kind == "lit" for t in tokens)
    has_word = any(t.kind != "lit" for t in tokens)
    return "mixed" if has_lit and has_word else ("literal" if has_lit else "spoken")


def parse_number(text: str) -> Optional[ParsedNumber]:
    """
    Parse ONE number expression ("နှစ်သောင်းငါးထောင်", "၂၅,၀၀၀", "၂၅ ထောင်", "25k").
    Returns None if no number token is found. Use `extract_prices` for free text.
    """
    norm = _mask_non_numbers(normalize_transcript(text))
    toks = _tokenize_numbers(norm)
    return parse_number_tokens(toks) if toks else None


# =============================================================================
# 5. Product codes
# =============================================================================
_W = _alt(list(DIGIT_WORDS) + list(TEN_WORDS) + list(HUNDRED_WORDS))
_CODE_RE = re.compile(
    rf"(?:(?<![A-Za-z0-9])(?P<latin>[A-Za-z])|(?P<lname>{_alt(LETTER_NAMES)})(?!း))"
    r"(?P<sep>[ \t]*[-_.\u2013\u2014]?[ \t]*)"
    rf"(?P<num>\d{{1,3}}(?![A-Za-z0-9])|(?:{_W})(?:[ \t]?(?:{_W})){{0,4}})"
)


def _next_token_kind(norm: str, pos: int) -> Optional[str]:
    """Kind of the number token starting at `pos` (after at most one space), if any."""
    if pos < len(norm) and norm[pos] == " ":
        pos += 1
    m = _TOKEN_RE.match(norm, pos)
    return m.lastgroup if m else None


def _clip(x: float) -> float:
    return round(max(0.0, min(1.0, x)), 3)


def extract_codes(text: str, cfg: Optional[ExtractionConfig] = None) -> List[CodeCandidate]:
    """Find product codes: A12, a12, A-12, B-05, "A 12", "အေ ၁၂", "A တစ်နှစ်", "စီ တစ်ဆယ့်နှစ်"."""
    cfg = cfg or ExtractionConfig()
    codes = _extract_codes_norm(normalize_transcript(text), cfg)
    if zawgyi_suspected(text):
        codes = [_add_flag(c, "zawgyi_suspected", cfg) for c in codes]
    return codes


def _add_flag(c: CodeCandidate, flag: str, cfg: ExtractionConfig) -> CodeCandidate:
    return replace(c, flags=c.flags + [flag], confidence=_clip(c.confidence + CONF.get(flag, 0.0)))


def _extract_codes_norm(norm: str, cfg: ExtractionConfig) -> List[CodeCandidate]:
    out: List[CodeCandidate] = []
    for m in _CODE_RE.finditer(norm):
        flags: List[str] = []
        evidence: List[str] = []
        spoken_letter = m.group("lname") is not None
        letter = LETTER_NAMES[m.group("lname")] if spoken_letter else m.group("latin").upper()
        cue = bool(CUE_RE.search(norm[max(0, m.start() - 16):m.start()]))
        if spoken_letter and m.group("lname") in CUE_REQUIRED_LETTERS and not cue:
            continue                                                  # "ဒီ ၅၀၀ ကျပ်" = "this 500 kyats"

        num, num_start, end = m.group("num"), m.start("num"), m.end()
        if num.isdigit():
            digits, spoken_digits = num, False
        else:
            toks = _tokenize_numbers(num)
            if toks and _next_token_kind(norm, end) in ("big", "half"):
                toks.pop()                                            # last digit belongs to the price
                end = num_start + toks[-1].end if toks else end
            if not toks:
                continue
            spoken_digits = True
            if any(t.kind in ("ten", "hun") for t in toks):
                parsed = parse_number_tokens(toks)
                if parsed.value is None or not 0 <= parsed.value <= 999:
                    continue
                digits, flags = str(parsed.value), flags + parsed.flags
            else:
                digits = "".join(str(t.value) for t in toks)          # digit-by-digit, keeps leading zero
            if _next_token_kind(norm, end) is not None:
                flags.append("ambiguous_boundary")
        if len(digits) > cfg.max_code_digits:
            continue

        conf = 0.70 if spoken_letter else 0.80
        sep = m.group("sep")
        if not spoken_letter and sep == "":
            conf += 0.10
        elif not spoken_letter and sep.strip() == "":
            conf -= 0.10
            flags.append("spaced_letter_digits")
        elif sep.strip():
            conf += 0.05
        if cue:
            conf += 0.05 if not spoken_letter else 0.10
            evidence.append("cue_word")
        if spoken_letter:
            evidence.append("spoken_letter_name")
        if spoken_digits:
            conf -= 0.05
            evidence.append("spoken_digits")
        if "ambiguous_boundary" in flags:
            conf -= 0.15
        out.append(CodeCandidate(f"{letter}{digits}", letter, digits, norm[m.start():end],
                                 (m.start(), end), _clip(conf), flags, evidence))
    return out


def _osa_distance(a: str, b: str) -> int:
    """Edit distance where swapping two adjacent characters costs 1 (A12 vs A21 = 1)."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


def resolve_against_catalog(code: CodeCandidate, catalog: Iterable[str], max_edit: int = 1) -> CodeCandidate:
    """
    Compare with the seller's code list (statistical-style fallback for ASR digit errors).
      exact key match      -> adopt the catalog spelling, +confidence, flag catalog_match
      one near neighbour   -> correct to it, confidence x0.7, flag catalog_corrected (original kept in flags)
      several neighbours   -> unchanged, flag catalog_ambiguous
      none                 -> unchanged, confidence x0.85, flag not_in_catalog
    """
    keys: Dict[str, str] = {}
    for c in catalog:
        m = re.fullmatch(r"\s*([A-Za-z])\s*[-_.]?\s*(\d{1,3})\s*", normalize_transcript(c))
        if m:
            keys[f"{m.group(1).upper()}{int(m.group(2))}"] = c
    if not keys:
        return code
    if code.key in keys:
        return replace(code, code=keys[code.key], confidence=_clip(code.confidence + 0.05),
                       flags=code.flags + ["catalog_match"])
    near = [k for k in keys if _osa_distance(code.key, k) <= max_edit]
    if len(near) == 1:
        return replace(code, code=keys[near[0]], confidence=_clip(code.confidence * 0.7),
                       flags=code.flags + ["catalog_corrected", f"original={code.code}"])
    if len(near) > 1:
        return replace(code, flags=code.flags + ["catalog_ambiguous"])
    return replace(code, confidence=_clip(code.confidence * 0.85), flags=code.flags + ["not_in_catalog"])


# =============================================================================
# 6. Prices
# =============================================================================
def _consume_tail(tail: str) -> Tuple[str, str, List[str], List[str]]:
    """Consume currency / modifier words right after a number. Returns (rest, currency, flags, evidence)."""
    currency, flags, evidence = "", [], []
    for _ in range(4):
        tail = tail.lstrip(" ")
        m = CURRENCY_RE.match(tail)
        if m:
            currency = currency or CURRENCIES[m.group(1).lower() if m.group(1).isascii() else m.group(1)]
            tail = tail[m.end():]
        elif tail.startswith(LOWER_BOUND_WORD):
            flags.append("lower_bound")
            tail = tail[len(LOWER_BOUND_WORD):]
        elif tail.startswith(EXACT_WORD):
            evidence.append("exact_word")
            tail = tail[len(EXACT_WORD):]
        else:
            hit = next((w for w in APPROX_WORDS if tail.startswith(w)), None)
            if hit is None:
                break
            flags.append("approximate")
            tail = tail[len(hit):]
    return tail.lstrip(" "), currency, flags, evidence


def extract_prices(text: str, cfg: Optional[ExtractionConfig] = None, include_rejected: bool = False,
                   mask_spans: Sequence[Tuple[int, int]] = ()) -> List[PriceCandidate]:
    """
    Extract price candidates in spoken order.

    `mask_spans`: spans (in normalised text) to ignore, e.g. product-code spans, so "A12" is not read as 12.
    `include_rejected=True` also returns numbers that were judged NOT to be prices (quantities, times,
    percentages, phone numbers) with `rejected=True` and a `reject_reason`; useful for error analysis.
    """
    cfg = cfg or ExtractionConfig()
    norm = normalize_transcript(text)
    return _extract_prices_norm(norm, cfg, include_rejected, mask_spans, zawgyi_suspected(text))


def _extract_prices_norm(norm: str, cfg: ExtractionConfig, include_rejected: bool,
                         mask_spans: Sequence[Tuple[int, int]], zawgyi: bool) -> List[PriceCandidate]:
    masked = _mask_non_numbers(norm)
    for s, e in mask_spans:
        masked = masked[:s] + "\x00" * (e - s) + masked[e:]
    results: List[PriceCandidate] = []

    for run in _group_runs(_tokenize_numbers(masked), masked):
        start, end = run[0].start, run[-1].end
        parsed = parse_number_tokens(run)
        flags, evidence = list(parsed.flags), []
        rest, currency, tflags, tevid = _consume_tail(masked[end:end + 24])
        flags += tflags
        evidence += tevid
        before = norm[max(0, start - 16):start]
        if currency or re.search(r"\$\s*$", before):
            currency = currency or "USD"
            evidence.append("currency_marker")
        if PRICE_CUE_RE.search(before):
            evidence.append("price_cue")
        if run[0].kind == "dig" and start > 0 and "\u1000" <= masked[start - 1] <= "\u1021":
            flags.append("no_left_boundary")
        if zawgyi:
            flags.append("zawgyi_suspected")
        if currency and currency != "MMK":
            flags.append("non_mmk_currency")

        def reject(reason: str) -> None:
            if include_rejected:
                results.append(PriceCandidate(parsed.value, currency or "MMK", norm[start:end], (start, end),
                                              0.0, flags, evidence, parsed.alternatives, False, True, reason))

        # ---- context rules: is this number a price at all? -----------------------------------------
        if parsed.value is None and not parsed.alternatives:
            reject("unparseable:" + (",".join(parsed.flags) or "empty"))
            continue
        if rest.startswith("%"):
            reject("percent")
            continue
        if parsed.kind == "literal" and not parsed.has_unit and len(str(parsed.value)) >= 9:
            reject("phone_like")
            continue
        if any(rest.startswith(w) for w in TIME_WORDS):
            reject("time")
            continue
        if any(rest.startswith(w) for w in QUANTITY_CLASSIFIERS) and "currency_marker" not in evidence:
            reject("quantity")
            continue
        if parsed.kind in ("digit_sequence", "bare_digit") and "currency_marker" not in evidence \
                and not (parsed.kind == "digit_sequence" and len(run) >= 3):
            reject("bare_digits_no_context")
            continue
        if parsed.starts_with_unit and "implicit_one" in flags and "half" not in [t.kind for t in run] \
                and "currency_marker" not in evidence and "price_cue" not in evidence:
            reject("bare_unit_no_context")
            continue
        if rest.startswith(DENOMINATION_WORD) and not rest.startswith(VALUE_WORD):
            flags.append("denomination_context")

        # ---- range / sanity ---------------------------------------------------------------------------
        value = parsed.value
        if value is not None:
            if value < cfg.min_price and "currency_marker" not in evidence:
                reject("below_min_price")
                continue
            if value < cfg.min_price:
                flags.append("below_typical_price")
            if value > cfg.max_price:
                flags.append("out_of_range")

        # ---- confidence ------------------------------------------------------------------------------
        base = {"literal": 0.70, "spoken": 0.80, "mixed": 0.80, "digit_sequence": 0.45, "bare_digit": 0.40}[parsed.kind]
        if parsed.kind == "literal" and parsed.has_unit:
            base = 0.80
        conf = base + sum(CONF.get(k, 0.0) for k in flags + evidence)
        if value is None:                                              # range_ambiguous: no single value
            conf = 0.30
        flags = list(dict.fromkeys(flags))
        needs_review = conf < cfg.review_threshold or bool(REVIEW_FLAGS.intersection(flags))
        results.append(PriceCandidate(value, currency or "MMK", norm[start:end], (start, end), _clip(conf),
                                      flags, list(dict.fromkeys(evidence)), parsed.alternatives, needs_review))
    return results


def plausibility_flags(value: int, history: Sequence[int], low: float = 0.2, high: float = 5.0) -> List[str]:
    """
    Compare a price with earlier prices of the same session / catalog to catch ASR digit errors.
    "2500" when the seller has been quoting ~25,000 is probably a dropped zero.
    """
    if not history or value <= 0:
        return []
    med = statistics.median(history)
    ratio, flags = value / med, []
    if 0.85 <= ratio * 10 <= 1.15:
        flags.append("possible_missing_zero")
    elif 0.85 <= ratio / 10 <= 1.15:
        flags.append("possible_extra_zero")
    elif ratio < low:
        flags.append("far_below_session_median")
    elif ratio > high:
        flags.append("far_above_session_median")
    return flags


# =============================================================================
# 7. Pairing codes with prices + one-call API
# =============================================================================
def pair_codes_prices(codes: Sequence[CodeCandidate], prices: Sequence[PriceCandidate],
                      cfg: Optional[ExtractionConfig] = None) -> List[ProductMention]:
    """
    Each code takes the first price AFTER it (before the next code) within `pair_max_gap_chars`.
    Failing that, the nearest unused price BEFORE it (flag price_before_code, x0.8 confidence).
    Leftover prices become mentions without a code ("seller repeats the price"); downstream
    "last mention wins" logic decides what they apply to.
    """
    cfg = cfg or ExtractionConfig()
    codes = sorted(codes, key=lambda c: c.span[0])
    prices = [p for p in sorted(prices, key=lambda p: p.span[0]) if not p.rejected]
    used: set = set()
    mentions: List[ProductMention] = []
    for i, c in enumerate(codes):
        nxt = codes[i + 1].span[0] if i + 1 < len(codes) else math.inf
        after = [j for j, p in enumerate(prices) if j not in used and c.span[1] <= p.span[0] < nxt
                 and p.span[0] - c.span[1] <= cfg.pair_max_gap_chars]
        if after:
            j, flags, factor = after[0], list(c.flags), 1.0
        else:
            prev_end = codes[i - 1].span[1] if i else 0
            before = [j for j, p in enumerate(prices) if j not in used and prev_end <= p.span[1] <= c.span[0]
                      and c.span[0] - p.span[1] <= cfg.pair_max_gap_chars]
            j = before[-1] if before else None
            flags, factor = list(c.flags), 0.8
            if j is not None:
                flags.append("price_before_code")
        if j is None:
            mentions.append(ProductMention(c, None, _clip(c.confidence * 0.9), flags + ["no_price"]))
            continue
        used.add(j)
        p = prices[j]
        mentions.append(ProductMention(c, p, _clip(min(c.confidence, p.confidence) * factor),
                                       list(dict.fromkeys(flags + p.flags))))
    for j, p in enumerate(prices):
        if j not in used:
            mentions.append(ProductMention(None, p, p.confidence, p.flags + ["price_without_code"]))
    return mentions


def extract_all(text: str, cfg: Optional[ExtractionConfig] = None,
                catalog: Optional[Iterable[str]] = None) -> ExtractionResult:
    """Codes + prices + pairing in one call. Codes are masked out of the price search."""
    cfg = cfg or ExtractionConfig()
    norm = normalize_transcript(text)
    zaw = zawgyi_suspected(text)
    codes = _extract_codes_norm(norm, cfg)
    if zaw:
        codes = [_add_flag(c, "zawgyi_suspected", cfg) for c in codes]
    if catalog is not None:
        catalog = list(catalog)
        codes = [resolve_against_catalog(c, catalog) for c in codes]
    prices = _extract_prices_norm(norm, cfg, False, [c.span for c in codes], zaw)
    return ExtractionResult(norm, codes, prices, pair_codes_prices(codes, prices, cfg),
                            ["zawgyi_suspected"] if zaw else [])