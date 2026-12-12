"""
zaykwet_comments.py - Comment Order Classifier for ZayKwet AI.

Turns raw Facebook Live comments ("CF A12", "ယူမယ်ရှင့်", "yumal", "CF ရလား?", "cffff 😍") into
`ParsedComment` objects: Order / Non-Order decision + explicit product code(s) + flags.

Components
----------
    normalize_comment          NFC, Myanmar digits, emoji/punctuation, repeated letters, "cfa12" -> "cf a12"
    RuleBasedOrderClassifier   the BASELINE (keywords + question/cancel rules). Always report it.
    MLOrderClassifier          char n-gram TF-IDF + logistic regression (scikit-learn). Rule signals are
                               fed in as extra tokens, so it is a rule + statistical hybrid.
    HFOrderClassifier          thin wrapper for a fine-tuned Hugging Face model (e.g. XLM-R). Untested here.
    HybridOrderClassifier      combines rule and ML scores; hard rules (cancel) always win.
    CommentParser              classifier + code extraction (reuses zaykwet_extract) -> ParsedComment
    binary_metrics, tune_threshold   precision/recall/F1 and a recall-targeted threshold

Time base: `ParsedComment.t_s` is the comment time in seconds on the AUDIO clock. Convert once,
in `load_comments_csv(..., audio_start_offset_s=...)`. Viewer delay is handled in zaykwet_matcher.

Design choices worth stating in the thesis
------------------------------------------
* Recall matters more than precision: a missed order is lost revenue, a false order costs the seller
  one click. Use `tune_threshold(..., min_recall=0.95)` on VALIDATION data, never on the test set.
* "CF ရလား?" ("can I CF?") is a question, scored 0.35 and routed to review rather than auto-accepted.
* A bare code ("A12") is a plausible order but weak evidence (0.65): it lands in the review band.
* Lexicons below are starting points. Burglish spelling is wildly inconsistent: extend them from
  your real comments and have a native speaker check the Burmese.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from zaykwet_extract import (ExtractionConfig, extract_codes, normalize_transcript, resolve_against_catalog,
                             zawgyi_suspected)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _words(*ws: str) -> Tuple[str, ...]:
    return tuple(_nfc(w) for w in ws)


# =============================================================================
# 1. Lexicons (substring match for Burmese, ASCII-boundary match for Latin/Burglish)
# =============================================================================
ORDER_WORDS = _words(
    "ယူမယ်", "ယူမည်", "ယူပါမယ်", "ယူပါ့မယ်", "ယူချင်", "ယူလိုက်",       # "I'll take it"
    "ဝယ်မယ်", "ဝယ်ပါမယ်", "ဝယ်ချင်", "ဝယ်လိုက်",                          # "I'll buy"
    "မှာမယ်", "မှာပါမယ်", "အော်ဒါ",                                        # "I'll order"
    "ပို့ပေးပါ",                                                            # "please deliver"
    "စီအက်ဖ်", "ကွန်ဖမ်း", "ကွန်ဖာမ်",                                    # "CF", "confirm" in Burmese script
)
CANCEL_WORDS = _words("မယူတော့", "မယူဘူး", "မဝယ်တော့", "မဝယ်ဘူး", "မလိုတော့", "မလိုချင်တော့",
                      "ပယ်ဖျက်", "ဖျက်ပေးပါ", "မမှာတော့", "မလုပ်တော့")
QUESTION_WORDS = _words("လား", "လဲ", "ဘယ်လောက်", "ဘယ်လို", "ဘယ်မှာ", "ဘယ်နှ")


def _lat(pattern: str) -> "re.Pattern[str]":
    """Latin-pattern with ASCII-only boundaries. `\\b` is wrong here: Burmese letters count as word chars,
    so "cfနော်" would never match."""
    return re.compile(r"(?<![a-z0-9])(?:" + pattern + r")(?![a-z0-9])")


ORDER_LATIN_RE = _lat(r"c\s?f+|cfm|confirm(?:ed)?|orders?|ord|y(?:u|oo?)\s?m(?:a|ae|e)l?|"
                      r"w(?:e|al|el|ae)\s?m(?:a|ae)l|ph?o\s?pay\s?(?:pa|par|ba)")
CANCEL_LATIN_RE = _lat(r"cancel(?:l?ed)?|cncl|dont\s?(?:want|take)|not\s?(?:take|cf)")
QUESTION_LATIN_RE = _lat(r"lar|how\s?much|avail(?:able)?|bal\s?lo(?:ut)?\s?lel?|ya\s?lar?|shi\s?lar?")


# =============================================================================
# 2. Normalisation
# =============================================================================
_KEEP_ASCII = set("-_#.")        # '-' '_' '.' are needed for codes such as B-05; '?' is kept separately


def normalize_comment(text: str, zawgyi_converter: Optional[Callable[[str], str]] = None) -> Tuple[str, List[str]]:
    """
    Returns (normalised_text, flags). Steps: optional Zawgyi->Unicode hook, NFC, Myanmar digits -> ASCII,
    "25,000" -> "25000", drop emoji/punctuation (keep "?" and code separators), lowercase,
    collapse 3+ repeated Latin letters ("cffff" -> "cf"), split "cfa12" into "cf a12".
    Zawgyi is common in Myanmar comments: pass a converter (e.g. from a Zawgyi/Unicode library),
    otherwise the text is only flagged.
    """
    flags: List[str] = []
    if zawgyi_suspected(text):
        flags.append("zawgyi_suspected")
        if zawgyi_converter is not None:
            text = zawgyi_converter(text)
            flags.append("zawgyi_converted")
    t = normalize_transcript(text)
    out = []
    for ch in t:
        if unicodedata.category(ch)[0] in "LMN" or ch in _KEEP_ASCII:
            out.append(ch)
        elif ch in "?？":
            out.append("?")
        else:
            out.append(" ")                                           # emoji, "။", "၊", "!" ...
    t = "".join(out).lower()
    t = re.sub(r"([a-z])\1{2,}", r"\1", t)
    t = re.sub(r"(?<![a-z0-9])cf(?=[a-z]?\d)", "cf ", t)
    return re.sub(r"\s+", " ", t).strip(), flags


# =============================================================================
# 3. Rule-based baseline
# =============================================================================
DEFAULT_RULE_SCORES: Dict[str, float] = {
    "cancel": 0.02,           # "မယူတော့ဘူး", "cancel"
    "order_question": 0.35,   # "CF ရလား?"  -> non-order, but in the review band
    "order": 0.92,            # "CF", "ယူမယ်"
    "order_code": 0.96,       # "CF A12"
    "code_only": 0.65,        # "A12"       -> order, but weak: review band
    "code_question": 0.10,    # "A12 ဈေးဘယ်လောက်လဲ"
    "question": 0.05,         # "ကျန်သေးလား"
    "none": 0.03,             # chit-chat
}


@dataclass
class RuleResult:
    score: float                       # P(order) according to the rules
    reasons: List[str]                 # which rules fired (for error analysis and the UI)
    has_order_kw: bool = False
    has_question: bool = False
    has_cancel: bool = False
    has_code: bool = False


class RuleBasedOrderClassifier:
    """Baseline: keyword rules with question / cancellation overrides. Deterministic and explainable."""

    def __init__(self, extra_order_words: Sequence[str] = (), extra_question_words: Sequence[str] = (),
                 extra_cancel_words: Sequence[str] = (), scores: Optional[Dict[str, float]] = None) -> None:
        self.order_words = ORDER_WORDS + _words(*extra_order_words)
        self.question_words = QUESTION_WORDS + _words(*extra_question_words)
        self.cancel_words = CANCEL_WORDS + _words(*extra_cancel_words)
        self.scores = {**DEFAULT_RULE_SCORES, **(scores or {})}

    def analyze_norm(self, norm: str) -> RuleResult:
        order = bool(ORDER_LATIN_RE.search(norm)) or any(w in norm for w in self.order_words)
        cancel = bool(CANCEL_LATIN_RE.search(norm)) or any(w in norm for w in self.cancel_words)
        order = order or norm in ("ယူ", "ယူပါ", "ယူနော်", "ယူရှင့်")
        question = ("?" in norm or bool(QUESTION_LATIN_RE.search(norm))
                    or any(w in norm for w in self.question_words) or "ဘယ်color" in norm or "ဘယ်အရောင်" in norm)
        has_code = bool(extract_codes(norm))
        reasons = [name for name, on in (("order_keyword", order), ("cancel", cancel),
                                         ("question", question), ("explicit_code", has_code)) if on]
        if cancel:
            key = "cancel"
        elif order and question:
            key = "order_question"
        elif order:
            key = "order_code" if has_code else "order"
        elif has_code and question:
            key = "code_question"
        elif has_code:
            key = "code_only"
            reasons.append("code_only")
        elif question:
            key = "question"
        else:
            key = "none"
        return RuleResult(self.scores[key], reasons, order, question, cancel, has_code)

    def analyze(self, text: str) -> RuleResult:
        return self.analyze_norm(normalize_comment(text)[0])

    def predict_proba(self, texts: Sequence[str]) -> List[float]:
        return [self.analyze(t).score for t in texts]


# =============================================================================
# 4. Metrics and threshold tuning (no sklearn needed)
# =============================================================================
def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    tn = len(y_true) - tp - fp - fn
    div = lambda a, b: a / b if b else float("nan")                       # noqa: E731
    p, r = div(tp, tp + fp), div(tp, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r,
            "f1": div(2 * p * r, p + r) if p == p and r == r else float("nan"),
            "accuracy": div(tp + tn, len(y_true))}


def tune_threshold(y_true: Sequence[int], scores: Sequence[float], min_recall: float = 0.95) -> float:
    """Highest threshold (pred = score >= thr) whose recall is at least `min_recall`. Use validation data."""
    pos = sum(1 for t in y_true if t)
    if pos == 0:
        return 0.5
    for thr in sorted(set(scores), reverse=True):
        found = sum(1 for t, s in zip(y_true, scores) if t and s >= thr)
        if found / pos >= min_recall:
            return float(thr)
    return 0.0


# =============================================================================
# 5. ML classifiers
# =============================================================================
_RULE = RuleBasedOrderClassifier()


def _augment(text: str, rule: RuleBasedOrderClassifier = _RULE) -> str:
    """normalised text + rule-signal tokens, so the statistical model can use (and correct) the rules."""
    norm = normalize_comment(text)[0]
    r = rule.analyze_norm(norm)
    marks = [m for m, on in (("qqkw", r.has_order_kw), ("qqquestion", r.has_question),
                             ("qqcancel", r.has_cancel), ("qqcode", r.has_code)) if on]
    return norm + " " + " ".join(marks)


class MLOrderClassifier:
    """
    Char n-gram TF-IDF + logistic regression. Char n-grams are the right unit here: Burmese has no
    spaces, Burglish spelling varies, and "cffff"/"ယူမယ်နော်" share sub-strings with the clean forms.
    Labels: 1 = order, 0 = non-order.
    """

    def __init__(self, C: float = 4.0, ngram_range: Tuple[int, int] = (1, 4), use_rule_features: bool = True,
                 threshold: float = 0.5, random_state: int = 0) -> None:
        self.C, self.ngram_range, self.use_rule_features = C, ngram_range, use_rule_features
        self.threshold, self.random_state = threshold, random_state
        self.pipeline: Any = None

    def _prep(self, texts: Sequence[str]) -> List[str]:
        return [_augment(t) if self.use_rule_features else normalize_comment(t)[0] for t in texts]

    def fit(self, texts: Sequence[str], labels: Sequence[Any]) -> "MLOrderClassifier":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        y = [int(bool(v)) for v in labels]
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=self.ngram_range, sublinear_tf=True)),
            ("clf", LogisticRegression(C=self.C, class_weight="balanced", max_iter=1000,
                                       random_state=self.random_state)),
        ])
        self.pipeline.fit(self._prep(texts), y)
        return self

    def predict_proba(self, texts: Sequence[str]) -> List[float]:
        if self.pipeline is None:
            raise RuntimeError("fit() or load() first")
        idx = list(self.pipeline.classes_).index(1)
        return [float(p[idx]) for p in self.pipeline.predict_proba(self._prep(texts))]

    def predict(self, texts: Sequence[str]) -> List[int]:
        return [int(p >= self.threshold) for p in self.predict_proba(texts)]

    def tune_threshold(self, texts: Sequence[str], labels: Sequence[Any], min_recall: float = 0.95) -> float:
        """Set `self.threshold` on a VALIDATION set so that recall >= min_recall."""
        self.threshold = tune_threshold([int(bool(v)) for v in labels], self.predict_proba(texts), min_recall)
        return self.threshold

    def save(self, path: str | Path) -> None:
        import joblib
        joblib.dump({"pipeline": self.pipeline, "threshold": self.threshold,
                     "use_rule_features": self.use_rule_features}, path)

    @classmethod
    def load(cls, path: str | Path) -> "MLOrderClassifier":
        import joblib
        d = joblib.load(path)
        obj = cls(threshold=d["threshold"], use_rule_features=d["use_rule_features"])
        obj.pipeline = d["pipeline"]
        return obj


class HFOrderClassifier:
    """
    Wrapper around a fine-tuned Hugging Face sequence classifier (NOT exercised in this repo's tests:
    needs `transformers`, `torch` and downloaded weights).

    Suggested route: fine-tune `xlm-roberta-base` (covers Burmese) on your labelled comments with
    `AutoModelForSequenceClassification(num_labels=2)` + `Trainer`, train on `normalize_comment(text)[0]`,
    then load the saved folder here. With a few hundred labelled comments the char n-gram model above
    is often just as good; report both and let the numbers decide.
    """

    def __init__(self, model_name_or_path: str, order_label: str = "LABEL_1", device: int = -1,
                 max_length: int = 64) -> None:
        from transformers import pipeline  # type: ignore
        self.pipe = pipeline("text-classification", model=model_name_or_path, top_k=None, truncation=True,
                             max_length=max_length, device=device)
        self.order_label = order_label

    def predict_proba(self, texts: Sequence[str]) -> List[float]:
        outputs = self.pipe([normalize_comment(t)[0] or "." for t in texts])
        return [float(next(d["score"] for d in o if d["label"] == self.order_label)) for o in outputs]


class HybridOrderClassifier:
    """score = w * ML + (1 - w) * rules, except that hard rules (cancel) override the ML model."""

    HARD = {"cancel"}

    def __init__(self, rule: RuleBasedOrderClassifier, ml: Any, ml_weight: float = 0.6) -> None:
        self.rule, self.ml, self.w = rule, ml, ml_weight

    def predict_proba(self, texts: Sequence[str]) -> List[float]:
        ml = self.ml.predict_proba(texts)
        out = []
        for t, m in zip(texts, ml):
            r = self.rule.analyze(t)
            out.append(r.score if self.HARD & set(r.reasons) else self.w * m + (1 - self.w) * r.score)
        return out


# =============================================================================
# 6. ParsedComment and the parser
# =============================================================================
@dataclass
class RawComment:
    comment_id: str
    user: str
    t_s: float                 # seconds on the AUDIO clock
    text: str


@dataclass
class ParsedComment:
    comment_id: str
    user: str
    t_s: float
    raw_text: str
    norm_text: str
    is_order: bool
    order_score: float                     # P(order)
    codes: List[str]                       # explicit product codes, canonical ("A12"); may be several
    code_conf: float                       # lowest confidence among the codes (0 if none)
    reasons: List[str]                     # rule signals that fired
    flags: List[str]
    needs_review: bool

    @property
    def code(self) -> Optional[str]:
        return self.codes[0] if self.codes else None


class CommentParser:
    """
    classifier: any object with predict_proba(list[str]) -> list[float] (default: the rule baseline).
    catalog:    optional seller code list; codes are snapped to catalog spelling / flagged as unknown.
    review_band: scores inside it are marked needs_review (uncertain either way).
    """

    def __init__(self, classifier: Any = None, threshold: float = 0.5, review_band: Tuple[float, float] = (0.3, 0.7),
                 catalog: Optional[Iterable[str]] = None,
                 zawgyi_converter: Optional[Callable[[str], str]] = None) -> None:
        self.rule = RuleBasedOrderClassifier()
        self.classifier = classifier or self.rule
        self.threshold, self.band = threshold, review_band
        self.catalog = list(catalog) if catalog is not None else None
        self.convert = zawgyi_converter

    def parse(self, comment_id: str, user: str, t_s: float, text: str) -> ParsedComment:
        norm, flags = normalize_comment(text, self.convert)
        converted = self.convert(text) if (self.convert and "zawgyi_suspected" in flags) else text
        rule = self.rule.analyze_norm(norm)
        score = rule.score if self.classifier is self.rule else float(self.classifier.predict_proba([converted])[0])

        codes, confs = [], []
        for cand in extract_codes(norm, ExtractionConfig()):
            if self.catalog is not None:
                cand = resolve_against_catalog(cand, self.catalog)
                flags.extend(f for f in cand.flags if f.startswith("catalog") or f == "not_in_catalog")
            if cand.code not in codes:
                codes.append(cand.code)
                confs.append(cand.confidence)
            flags.extend(f for f in cand.flags if f in ("spaced_letter_digits", "ambiguous_boundary"))

        in_band = self.band[0] <= score <= self.band[1]
        low_code = bool(confs) and min(confs) < 0.6
        return ParsedComment(comment_id, user, t_s, text, norm, score >= self.threshold, round(score, 4), codes,
                             min(confs) if confs else 0.0, rule.reasons, list(dict.fromkeys(flags)),
                             in_band or low_code or "zawgyi_suspected" in flags)

    def parse_many(self, raws: Iterable[RawComment]) -> List[ParsedComment]:
        return [self.parse(r.comment_id, r.user, r.t_s, r.text) for r in raws]


# =============================================================================
# 7. Loading comments (one place converts everything to the audio clock)
# =============================================================================
def to_seconds(value: Any, live_start: Optional[datetime] = None) -> float:
    """Accepts 135.5, "135.5", "02:15", "00:02:15.5", or an ISO datetime (needs `live_start`)."""
    s = str(value).strip()
    try:
        return float(s)
    except ValueError:
        pass
    m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)", s)
    if m:
        return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    if live_start is not None:
        return (datetime.fromisoformat(s) - live_start).total_seconds()
    raise ValueError(f"Cannot parse timestamp {value!r}")


def load_comments_csv(path: str | Path, live_start: Optional[datetime] = None,
                      audio_start_offset_s: float = 0.0) -> List[RawComment]:
    """
    CSV (UTF-8) with columns id, user, timestamp, text.
    `audio_start_offset_s`: how many seconds AFTER the live started your audio file begins. Subtracted
    once here, so every later module uses the audio clock only.
    """
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(RawComment(r["id"], r.get("user", ""), to_seconds(r["timestamp"], live_start)
                                   - audio_start_offset_s, r["text"]))
    return sorted(rows, key=lambda c: c.t_s)


# =============================================================================
# 8. Toy data + demo (for smoke tests ONLY; not real data, never report numbers from it)
# =============================================================================
_CODES = ["A12", "B5", "C101", "a7", "B-05", "D44"]
_SUFFIXES = ["", " ရှင့်", " 😍", "!!", " နော်"]
_TOY_ORDER_TRAIN = ["cf", "CF", "cf {code}", "CF {code}", "ယူမယ်", "ယူမယ် {code}", "ဝယ်မယ်", "yu mal", "{code} ယူမယ်",
                    "order {code}", "ပို့ပေးပါ", "{code} cf", "cffff", "CF ပါ"]
_TOY_NON_TRAIN = ["ဈေးဘယ်လောက်လဲ", "{code} ဈေးဘယ်လောက်လဲ", "ကျန်သေးလား", "လှတယ်", "ကြိုက်တယ်", "size ရှိလား", "ပြပေးပါ",
                  "{code} ကျန်သေးလား", "ဟုတ်ကဲ့", "thanks", "မယူတော့ဘူး", "cancel {code}", "bal lout lel", "price?",
                  "cf ရလား", "ပို့လား"]
_TOY_ORDER_TEST = ["ယူမယ်နော်", "cf နော်", "CF {code} ပေးပါ", "yumal", "ဝယ်ချင်ပါတယ်", "cfm {code}", "စီအက်ဖ် {code}"]
_TOY_NON_TEST = ["ဈေးဘယ်လောက်ပါလဲ", "ဘယ်လိုမှာရလဲ", "လှလိုက်တာ", "cancel", "မယူတော့ပါဘူး", "size ရှိလား {code}", "ရှိသေးလား"]


def toy_dataset() -> Tuple[Tuple[List[str], List[int]], Tuple[List[str], List[int]]]:
    """((train_texts, train_labels), (test_texts, test_labels)); test templates are never seen in training."""
    def expand(templates: Sequence[str], label: int) -> Tuple[List[str], List[int]]:
        xs = [t.format(code=_CODES[(i + j) % len(_CODES)]) + s
              for i, t in enumerate(templates) for j, s in enumerate(_SUFFIXES)]
        return xs, [label] * len(xs)

    (xo, yo), (xn, yn) = expand(_TOY_ORDER_TRAIN, 1), expand(_TOY_NON_TRAIN, 0)
    (to, lo), (tn, ln) = expand(_TOY_ORDER_TEST, 1), expand(_TOY_NON_TEST, 0)
    return (xo + xn, yo + yn), (to + tn, lo + ln)


def _demo() -> None:
    (xtr, ytr), (xte, yte) = toy_dataset()
    rule = RuleBasedOrderClassifier()
    systems: Dict[str, Any] = {"rules (baseline)": rule}
    try:
        ml = MLOrderClassifier().fit(xtr, ytr)
        systems["ml (char n-gram + rule tokens)"] = ml
        systems["hybrid"] = HybridOrderClassifier(rule, ml)
    except ImportError:
        print("scikit-learn not installed: showing the baseline only")
    print(f"{'system':<34}{'precision':>10}{'recall':>9}{'F1':>7}   (TOY data, held-out templates)")
    for name, clf in systems.items():
        m = binary_metrics(yte, [int(p >= 0.5) for p in clf.predict_proba(xte)])
        print(f"{name:<34}{m['precision']:>10.2f}{m['recall']:>9.2f}{m['f1']:>7.2f}")
    parser = CommentParser()
    for text in ["CF A12", "cf", "ယူမယ်ရှင့်", "CF ရလား?", "A12", "ဈေးဘယ်လောက်လဲ", "မယူတော့ဘူး", "yumal 😍"]:
        c = parser.parse("c", "u", 0.0, text)
        print(f"{text!r:<18} order={c.is_order!s:<5} score={c.order_score:<5} codes={c.codes} review={c.needs_review}")


if __name__ == "__main__":
    _demo()