"""
zaykwet_eval.py - ASR evaluation for ZayKwet AI: WER/CER plus number and product-code metrics.

Compare conditions (raw vs DSP-cleaned) like this
-------------------------------------------------
    from zaykwet_eval import *

    refs = load_references_csv("data/annotations/refs.csv")        # columns: id,text,codes,prices
    reports = []
    for name in ["raw", "norm_vad", "spec_sub", "wiener"]:
        hyps = load_hypotheses_dir(f"data/interim/transcripts/{name}")   # <id>.json from zaykwet_asr
        reports.append(evaluate(build_utterances(refs, hyps), name=name))
    print(format_comparison(reports))
    print(bootstrap_wer_diff(reports[0], reports[3]))              # raw vs wiener, with a 95% CI

Design decisions you should state in the thesis
-----------------------------------------------
1. Burmese is written WITHOUT spaces, so whitespace-split WER is meaningless. The default
   tokenization is the SYLLABLE (rule-based "sylbreak" regex); Latin/digit runs (A12, 25000)
   stay whole tokens. Report it as "WER (syllable tokens)". `space` and `char` are available.
2. Text is normalised before scoring: Unicode NFC, zero-width characters removed, Myanmar digits
   -> ASCII, thousands commas removed ("၂၅,၀၀၀" == "25000"), punctuation removed, lower-cased.
   Reference and hypothesis must both be Unicode (Zawgyi is NOT converted here).
3. Numbers/codes are scored as ENTITIES extracted from both sides (or taken from gold lists in
   your annotation file, which is more reliable). Spoken number words ("နှစ်သောင်းငါးထောင်") are only
   understood if you pass your own parser as `EntityConfig.number_parser`.
4. WER is aggregated over the corpus (total errors / total reference tokens), not averaged per file.
"""
from __future__ import annotations

import csv
import json
import logging
import re
import string
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("zaykwet.eval")
Tokenization = Literal["syllable", "space", "char"]


# =============================================================================
# 1. Text normalisation and tokenisation
# =============================================================================
_MY_DIGITS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_PUNCT = re.compile("[" + re.escape(string.punctuation) + "၊။“”‘’…–—" + "]")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_SYLLABLE = re.compile(r"((?<!္)[က-အ](?![်္])|[ဣဤဥဦဧဩဪဿ၌၍၏])")   # sylbreak-style syllable starts


def normalize_text(text: str) -> str:
    """Canonical form used for ALL scoring (reference and hypothesis alike)."""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = text.translate(_MY_DIGITS)
    text = _THOUSANDS.sub("", text)
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def tokenize(text: str, mode: Tokenization = "syllable") -> List[str]:
    """Normalise, then split into tokens (syllables for Burmese, whole runs for Latin/digits)."""
    text = normalize_text(text)
    if mode == "space":
        return text.split()
    if mode == "char":
        return [c for c in text if not c.isspace()]
    tokens: List[str] = []
    for run in re.findall(r"[a-z0-9]+|[^\sa-z0-9]+", text):
        if re.match(r"[a-z0-9]", run) or not re.search("[\u1000-\u109f]", run):
            tokens.append(run)                               # Latin/digits or non-Myanmar: keep whole
        else:
            tokens.extend(_SYLLABLE.sub(r" \1", run).split())
    return tokens


# =============================================================================
# 2. Edit distance with S / D / I counts
# =============================================================================
@dataclass
class EditStats:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    hits: int = 0

    @property
    def ref_len(self) -> int:
        return self.sub + self.dele + self.hits

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def rate(self) -> float:
        """errors / reference length (nan if the reference is empty)."""
        return self.errors / self.ref_len if self.ref_len else float("nan")

    def __iadd__(self, o: "EditStats") -> "EditStats":
        self.sub += o.sub
        self.dele += o.dele
        self.ins += o.ins
        self.hits += o.hits
        return self


def edit_ops(ref: Sequence[str], hyp: Sequence[str]) -> EditStats:
    """Levenshtein alignment between two token lists; returns substitution/deletion/insertion counts."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ri != hyp[j - 1]))
    st, i, j = EditStats(), n, m
    while i > 0 or j > 0:                                   # backtrace
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and d[i, j] == d[i - 1, j - 1]:
            st.hits += 1
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + 1:
            st.sub += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            st.dele += 1
            i -= 1
        else:
            st.ins += 1
            j -= 1
    return st


# =============================================================================
# 3. Entity (code / price) extraction
# =============================================================================
# Burmese spoken letter names for codes. Only A-E are included; EXTEND this from your own
# lexicons/letter_names.yaml and check the spellings your annotators and Whisper actually use.
DEFAULT_LETTER_MAP: Dict[str, str] = {"အေ": "A", "ဘီ": "B", "စီ": "C", "ဒီ": "D", "အီး": "E"}
_CODE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z])\s?(\d{1,3})(?![A-Za-z0-9])")


@dataclass
class EntityConfig:
    letter_map: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LETTER_MAP))
    # Optional replacement for digit extraction. Receives normalised text WITHOUT code spans and
    # must return ints. Plug in your Burmese number-word parser here.
    number_parser: Optional[Callable[[str], List[int]]] = None
    price_min: int = 100            # numbers below this (quantities, ids) are ignored as "not a price"


def extract_entities(text: str, cfg: Optional[EntityConfig] = None) -> Tuple[List[str], List[int]]:
    """Return (codes, prices) found in `text`, in spoken order. Codes look like A12, B5, C101."""
    cfg = cfg or EntityConfig()
    t = normalize_text(text)
    if cfg.letter_map:
        names = "|".join(sorted(map(re.escape, cfg.letter_map), key=len, reverse=True))
        t = re.sub(rf"({names})\s?(\d{{1,3}})(?!\d)",
                   lambda m: f" {cfg.letter_map[m.group(1)]}{m.group(2)} ", t)
    codes = [f"{m.group(1).upper()}{m.group(2)}" for m in _CODE_RE.finditer(t)]
    rest = _CODE_RE.sub(" ", t)
    numbers = cfg.number_parser(rest) if cfg.number_parser else [int(x) for x in re.findall(r"\d+", rest)]
    return codes, [n for n in numbers if n >= cfg.price_min]


@dataclass
class EntityStats:
    """Corpus-level accumulator for one entity type (codes or prices)."""
    n_ref: int = 0
    n_hyp: int = 0
    n_correct: int = 0                 # multiset overlap (order-insensitive)
    seq: EditStats = field(default_factory=EditStats)      # ordered entity-level S/D/I
    chars: EditStats = field(default_factory=EditStats)    # character-level on the joined entity string
    utts: int = 0                      # utterances that contain at least one reference entity
    utts_exact: int = 0                # ... of which every entity was recovered exactly, nothing extra

    def add(self, ref: Sequence[str], hyp: Sequence[str]) -> bool:
        """Accumulate one utterance. Returns True if all entities were recovered exactly."""
        self.n_ref += len(ref)
        self.n_hyp += len(hyp)
        self.n_correct += sum((Counter(ref) & Counter(hyp)).values())
        self.seq += edit_ops(ref, hyp)
        self.chars += edit_ops(list(" ".join(ref)), list(" ".join(hyp)))
        exact = Counter(ref) == Counter(hyp)
        if ref:
            self.utts += 1
            self.utts_exact += int(exact)
        return exact

    def summary(self) -> Dict[str, float]:
        div = lambda a, b: a / b if b else float("nan")           # noqa: E731
        p, r = div(self.n_correct, self.n_hyp), div(self.n_correct, self.n_ref)
        f1 = div(2 * p * r, p + r) if p == p and r == r else float("nan")
        return {
            "n_ref": self.n_ref, "precision": p, "recall": r, "f1": f1,
            "entity_error_rate": self.seq.rate,                    # (S+D+I) / n_ref, order-aware
            "char_accuracy": max(0.0, 1 - self.chars.rate) if self.chars.ref_len else float("nan"),
            "utt_exact_match": div(self.utts_exact, self.utts),
        }


# =============================================================================
# 4. Evaluation
# =============================================================================
@dataclass
class Utterance:
    uid: str
    ref_text: str
    hyp_text: str
    ref_codes: Optional[List[str]] = None      # gold codes; if None they are extracted from ref_text
    ref_prices: Optional[List[int]] = None     # gold prices; if None they are extracted from ref_text


@dataclass
class EvalReport:
    name: str
    tokenization: str
    n_utts: int
    wer_stats: EditStats
    cer_stats: EditStats
    codes: EntityStats
    prices: EntityStats
    per_utt: List[Dict[str, object]]           # for error analysis and the paired bootstrap

    @property
    def wer(self) -> float:
        return self.wer_stats.rate

    @property
    def cer(self) -> float:
        return self.cer_stats.rate

    def summary(self) -> Dict[str, float]:
        c, p = self.codes.summary(), self.prices.summary()
        return {
            "WER": self.wer, "CER": self.cer,
            "code_F1": c["f1"], "code_recall": c["recall"], "code_char_acc": c["char_accuracy"],
            "code_exact": c["utt_exact_match"],
            "price_F1": p["f1"], "price_recall": p["recall"], "price_char_acc": p["char_accuracy"],
            "price_exact": p["utt_exact_match"],
        }


def evaluate(utts: Sequence[Utterance], name: str = "system", tokenization: Tokenization = "syllable",
             entity_cfg: Optional[EntityConfig] = None) -> EvalReport:
    """Score one system/condition on a list of utterances."""
    entity_cfg = entity_cfg or EntityConfig()
    wer, cer = EditStats(), EditStats()
    codes, prices, per_utt = EntityStats(), EntityStats(), []

    for u in utts:
        w = edit_ops(tokenize(u.ref_text, tokenization), tokenize(u.hyp_text, tokenization))
        c = edit_ops(tokenize(u.ref_text, "char"), tokenize(u.hyp_text, "char"))
        wer += w
        cer += c

        ref_codes_x, ref_prices_x = extract_entities(u.ref_text, entity_cfg)
        ref_codes = [x.upper().replace(" ", "") for x in u.ref_codes] if u.ref_codes is not None else ref_codes_x
        ref_prices = [int(x) for x in u.ref_prices] if u.ref_prices is not None else ref_prices_x
        hyp_codes, hyp_prices = extract_entities(u.hyp_text, entity_cfg)

        code_ok = codes.add(ref_codes, hyp_codes)
        price_ok = prices.add([str(x) for x in ref_prices], [str(x) for x in hyp_prices])
        per_utt.append({"uid": u.uid, "wer_errors": w.errors, "wer_ref_len": w.ref_len,
                        "ref_codes": ref_codes, "hyp_codes": hyp_codes, "code_ok": code_ok,
                        "ref_prices": ref_prices, "hyp_prices": hyp_prices, "price_ok": price_ok})
    return EvalReport(name, tokenization, len(utts), wer, cer, codes, prices, per_utt)


def format_comparison(reports: Sequence[EvalReport]) -> str:
    """Plain-text table: one row per condition (copy into your thesis table)."""
    cols = ["WER", "CER", "code_F1", "code_exact", "code_char_acc", "price_F1", "price_exact", "price_char_acc"]
    head = f"{'condition':<12}" + "".join(f"{c:>15}" for c in cols)
    lines = [head, "-" * len(head)]
    for r in reports:
        s = r.summary()
        lines.append(f"{r.name:<12}" + "".join(
            f"{s[c] * 100:>14.1f}%" if s[c] == s[c] else f"{'n/a':>15}" for c in cols))
    lines.append(f"\n(tokenization: {reports[0].tokenization}; n_utts: {reports[0].n_utts}; "
                 f"lower is better for WER/CER, higher for the rest)")
    return "\n".join(lines)


def bootstrap_wer_diff(a: EvalReport, b: EvalReport, n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """
    Paired bootstrap over utterances: WER(b) - WER(a). Negative = b is better.
    With a small test set (20-30 files) this tells you whether a gain could be luck:
    if the 95% interval contains 0, do not claim an improvement.
    """
    ua, ub = [p["uid"] for p in a.per_utt], [p["uid"] for p in b.per_utt]
    if ua != ub:
        raise ValueError("Both reports must cover the same utterances in the same order.")
    ea, la = (np.array([p[k] for p in a.per_utt], float) for k in ("wer_errors", "wer_ref_len"))
    eb = np.array([p["wer_errors"] for p in b.per_utt], float)
    idx = np.random.default_rng(seed).integers(0, len(ua), size=(n_boot, len(ua)))
    diff = eb[idx].sum(1) / la[idx].sum(1) - ea[idx].sum(1) / la[idx].sum(1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"wer_a": a.wer, "wer_b": b.wer, "diff_b_minus_a": float(b.wer - a.wer),
            "ci95_low": float(lo), "ci95_high": float(hi), "p_b_better": float((diff < 0).mean())}


# =============================================================================
# 5. Loading references and hypotheses
# =============================================================================
def load_references_csv(path: str | Path) -> Dict[str, Dict[str, object]]:
    """
    CSV (UTF-8) with columns: id, text, codes, prices.
    `codes` and `prices` are ';'-separated gold lists, e.g.  A12;B5  and  25000;30000  (may be empty).
    """
    refs: Dict[str, Dict[str, object]] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            split = lambda s: [x.strip() for x in (s or "").split(";") if x.strip()]    # noqa: E731
            refs[row["id"]] = {"text": row["text"], "codes": split(row.get("codes")),
                               "prices": [int(x.replace(",", "")) for x in split(row.get("prices"))]}
    return refs


def load_hypotheses_dir(directory: str | Path) -> Dict[str, str]:
    """Read `<id>.json` files written by zaykwet_asr.save_transcript -> {id: joined text}."""
    hyps: Dict[str, str] = {}
    for p in sorted(Path(directory).glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        hyps[p.stem] = " ".join(s["text"].strip() for s in data["segments"] if s["text"].strip())
    return hyps


def build_utterances(refs: Dict[str, Dict[str, object]], hyps: Dict[str, str]) -> List[Utterance]:
    """Pair references with hypotheses. A missing hypothesis counts as an empty transcript (all deletions)."""
    utts = []
    for uid, r in refs.items():
        if uid not in hyps:
            log.warning("No hypothesis for %s; scored as empty.", uid)
        utts.append(Utterance(uid, str(r["text"]), hyps.get(uid, ""), list(r["codes"]), list(r["prices"])))  # type: ignore[arg-type]
    return utts


# =============================================================================
# 6. Self-test
# =============================================================================
def _self_test() -> None:
    assert normalize_text("၂၅,၀၀၀ ကျပ်။") == "25000 ကျပ်"
    assert tokenize("မင်္ဂလာပါ") == ["မင်္ဂ", "လာ", "ပါ"]
    assert tokenize("Code A12 ၂၅,၀၀၀") == ["code", "a12", "25000"]
    assert edit_ops(list("kitten"), list("sitting")).errors == 3

    refs = {
        "u1": {"text": "ကုဒ် A12 ၂၅,၀၀၀ ကျပ်", "codes": ["A12"], "prices": [25000]},
        "u2": {"text": "ကုဒ် B5 ၃၀,၀၀၀ ကျပ်", "codes": ["B5"], "prices": [30000]},
        "u3": {"text": "ကုဒ် C101 ၁၂,၅၀၀ ကျပ်", "codes": ["C101"], "prices": [12500]},
    }
    raw = {   # u1: wrong code + dropped zero; u3: letter spoken as a name ("စီ" = C) -> still a valid code
        "u1": "ကုဒ် A21 ၂၅၀၀ ကျပ်",
        "u2": "ကုဒ် B5 ၃၀,၀၀၀ ကျပ်",
        "u3": "ကုဒ် စီ ၁၀၁ ၁၂၅၀၀ ကျပ်",
    }
    clean = {"u1": "ကုဒ် A12 ၂၅၀၀၀ ကျပ်", "u2": "ကုဒ် B5 ၃၀၀၀၀ ကျပ်", "u3": "ကုဒ် C101 ၁၂၅၀၀ ကျပ်"}

    r_raw = evaluate(build_utterances(refs, raw), "raw")
    r_clean = evaluate(build_utterances(refs, clean), "wiener")

    assert r_clean.wer == 0.0 and r_clean.cer == 0.0
    s = r_clean.summary()
    assert s["code_F1"] == 1.0 and s["price_exact"] == 1.0
    assert abs(r_raw.codes.summary()["recall"] - 2 / 3) < 1e-9
    assert abs(r_raw.prices.summary()["recall"] - 2 / 3) < 1e-9
    assert r_raw.wer > r_clean.wer
    assert r_raw.per_utt[0]["code_ok"] is False and r_raw.per_utt[2]["code_ok"] is True

    print(format_comparison([r_raw, r_clean]))
    print("\nBootstrap (3 utterances only, just to show the output):",
          {k: round(v, 3) for k, v in bootstrap_wer_diff(r_raw, r_clean, n_boot=500).items()})
    print("\nSelf-test passed.")


if __name__ == "__main__":
    _self_test()