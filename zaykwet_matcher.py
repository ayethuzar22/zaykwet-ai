"""
zaykwet_matcher.py - Product timeline + Time Matcher for ZayKwet AI.

Flow
----
    ProductEvents (from the seller's speech, with timestamps)
        -> build_timeline()  -> [TimelineEntry]   "A12 was the current product from 100 s to 160 s"
    ParsedComments (from zaykwet_comments)
        -> TimeMatcher.match_all(comments) -> [Order]

Matching policy
---------------
1. Comment has an explicit code ("CF A12")          -> method "explicit_code" (price looked up from the timeline).
2. Order comment without a code ("CF", "ယူမယ်")     -> method "time_window".
3. Nothing plausible in the window / empty timeline -> method "unmatched" (needs_review=True).

Two different delays (do not mix them up)
-----------------------------------------
* CLOCK OFFSET between comment clock and audio file: deterministic, removed ONCE when loading comments
  (`load_comments_csv(audio_start_offset_s=...)` in zaykwet_comments).
* VIEWER DELAY: viewers see the stream a few seconds late, then take time to react and type. This is
  statistical. A comment at time T was most likely triggered by speech at

        t* = T - delay_s - typical_reaction_s

  and it is plausible for speech anywhere in the window

        W = [ T - delay_s - window_before_s ,  T - delay_s + window_after_s ]

  `window_after_s` tolerates buyers who comment just BEFORE the seller names the product (they can
  already see it on screen). Calibrate `delay_s` with `calibrate_delay`, tune the rest with `sweep_windows`.

Scoring
-------
Each timeline entry that intersects W gets a recency score: 1.0 if it was active at t*, otherwise
exp(-distance / recency_tau_s) (x `future_penalty` if it starts after t*). Scores are summed per code and
turned into shares. confidence = share x (0.4 + 0.6 x best_score) x entry confidence.
If the best two codes are within `ambiguity_margin` the order is still produced but flagged `ambiguous`,
with the alternatives in `candidates`.

Flags returned on Orders (for the review UI and error analysis)
---------------------------------------------------------------
    ambiguous              two products fit the window almost equally well
    out_of_window          no product was active in the window (comment too early/late)
    no_timeline            the seller's speech produced no product events at all
    price_unknown          code known, but the seller never gave its price
    code_not_in_timeline   explicit code the seller never said (ASR miss or buyer typo)
    did_you_mean:<code>    explicit code is one edit away from exactly one spoken code
    explicit_outside_window  explicit code was spoken, but not near this comment
    possible_duplicate     same user, same code, within `duplicate_window_s`
"""
from __future__ import annotations

import itertools
import math
import re
import statistics
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from zaykwet_comments import ParsedComment
from zaykwet_extract import _osa_distance


# =============================================================================
# 1. Timeline
# =============================================================================
@dataclass
class ProductEvent:
    """One product mention in the seller's speech (code and/or price) with its time."""
    code: Optional[str]
    price: Optional[int]
    start_s: float
    end_s: float
    confidence: float = 1.0


@dataclass
class TimelineEntry:
    code: str
    price: Optional[int]
    active_from_s: float
    active_until_s: float
    n_mentions: int = 1
    confidence: float = 1.0
    flags: List[str] = field(default_factory=list)
    last_mention_s: float = 0.0


def code_key(code: str) -> str:
    """"B05" and "B5" are the same product: letter + integer. Unknown shapes are upper-cased as is."""
    m = re.fullmatch(r"\s*([A-Za-z])[-_.\s]?0*(\d+)\s*", code)
    return f"{m.group(1).upper()}{int(m.group(2))}" if m else code.strip().upper()


def build_timeline(events: Iterable[ProductEvent], stream_end_s: Optional[float] = None,
                   max_hold_s: float = 120.0) -> List[TimelineEntry]:
    """
    A product is "current" from its first mention until the seller names a DIFFERENT code.
    * same code again           -> same entry (mention count grows, price updated: last mention wins)
    * price without a code      -> updates the current product's price
    * code without a price      -> reuses the last price said for that code, if any
    * last entry                -> ends `max_hold_s` after its last mention (capped by `stream_end_s`)
    """
    entries: List[TimelineEntry] = []
    known_price: Dict[str, int] = {}
    cur: Optional[TimelineEntry] = None

    def set_price(entry: TimelineEntry, price: int) -> None:
        if entry.price is not None and entry.price != price:
            entry.flags.append("price_changed")
            entry.price = None
            known_price.pop(code_key(entry.code), None)
            return
        entry.price = price
        known_price[code_key(entry.code)] = price

    for ev in sorted(events, key=lambda e: e.start_s):
        if ev.code:
            if cur is not None and code_key(cur.code) == code_key(ev.code):
                cur.n_mentions += 1
                cur.last_mention_s = max(cur.last_mention_s, ev.end_s)
                cur.confidence = min(cur.confidence, ev.confidence)
            else:
                if cur is not None:
                    cur.active_until_s = max(cur.active_from_s, ev.start_s)
                cur = TimelineEntry(ev.code, None, ev.start_s, ev.end_s, 1, ev.confidence, [], ev.end_s)
                reused = known_price.get(code_key(ev.code))
                if reused is not None and ev.price is None:
                    cur.price = reused
                    cur.flags.append("price_from_earlier_mention")
                entries.append(cur)
            if ev.price is not None:
                set_price(cur, ev.price)
        elif ev.price is not None and cur is not None:
            # An uncoded price may belong to a different product. Do not attach it.
            cur.flags.append("unassociated_price")
            cur.last_mention_s = max(cur.last_mention_s, ev.end_s)

    if cur is not None:
        end = cur.last_mention_s + max_hold_s
        cur.active_until_s = max(cur.active_from_s, min(end, stream_end_s) if stream_end_s is not None else end)
    return entries


def events_from_transcript(segments: Sequence[Any], catalog: Optional[Iterable[str]] = None) -> List[ProductEvent]:
    """
    Run the code/price extractor on ASR segments (objects with .start_s, .end_s, .text).
    A segment with several products is split proportionally to the position of each code in the text;
    use word-level timestamps instead if you need finer timing.
    """
    from zaykwet_extract import extract_all
    catalog = list(catalog) if catalog is not None else None
    events: List[ProductEvent] = []
    for seg in segments:
        r = extract_all(seg.text, catalog=catalog)
        dur, n = seg.end_s - seg.start_s, max(len(r.norm_text), 1)
        for m in r.mentions:
            anchor = (m.code.span[0] if m.code else m.price.span[0]) / n
            start = seg.start_s + anchor * dur
            events.append(ProductEvent(m.code.code if m.code else None, m.price.value if m.price and not m.price.needs_review and not m.price.rejected and m.price.confidence >= .7 and m.price.currency == "MMK" else None,
                                       start, max(start, seg.end_s) if m.code is None else seg.end_s, m.confidence))
    return events


# =============================================================================
# 2. Matcher
# =============================================================================
@dataclass
class MatchConfig:
    delay_s: float = 0.0               # systematic viewer delay (calibrate!)
    window_before_s: float = 45.0      # how far back from the delayed comment time a product may have been said
    window_after_s: float = 5.0        # tolerance for comments posted just before the seller names the product
    typical_reaction_s: float = 8.0    # most likely lag between speech and comment
    recency_tau_s: float = 15.0        # how fast plausibility decays with distance from t*
    future_penalty: float = 0.6        # entries starting after t* are less plausible
    ambiguity_margin: float = 0.25     # share gap below which the match is flagged ambiguous
    review_threshold: float = 0.6
    duplicate_window_s: float = 120.0


@dataclass
class Order:
    order_id: str
    comment_id: str
    user: str
    code: Optional[str]
    price: Optional[int]
    t_s: float
    match_method: Literal["explicit_code", "time_window", "unmatched"]
    confidence: float
    needs_review: bool
    flags: List[str] = field(default_factory=list)
    quantity: int = field(default=1, init=False)
    candidates: List[Tuple[str, float]] = field(default_factory=list)     # (code, share), best first


def _entry_score(e: TimelineEntry, t_star: float, cfg: MatchConfig) -> float:
    if e.active_from_s <= t_star <= e.active_until_s:
        return 1.0
    if t_star < e.active_from_s:
        return cfg.future_penalty * math.exp(-(e.active_from_s - t_star) / cfg.recency_tau_s)
    return math.exp(-(t_star - e.active_until_s) / cfg.recency_tau_s)


def _distance(e: TimelineEntry, t: float) -> float:
    return 0.0 if e.active_from_s <= t <= e.active_until_s else min(abs(t - e.active_from_s), abs(t - e.active_until_s))


class TimeMatcher:
    def __init__(self, timeline: Sequence[TimelineEntry], cfg: Optional[MatchConfig] = None) -> None:
        self.timeline = sorted(timeline, key=lambda e: e.active_from_s)
        self.cfg = cfg or MatchConfig()

    # ---- helpers -------------------------------------------------------------------------------------
    def _window(self, t_c: float) -> Tuple[float, float, float]:
        c = self.cfg
        return (t_c - c.delay_s - c.window_before_s, t_c - c.delay_s + c.window_after_s,
                t_c - c.delay_s - c.typical_reaction_s)

    def _price_for(self, key: str, t_star: float) -> Optional[int]:
        same = [e for e in self.timeline if code_key(e.code) == key and e.price is not None]
        return min(same, key=lambda e: _distance(e, t_star)).price if same else None

    # ---- explicit code ---------------------------------------------------------------------------------
    def _match_explicit(self, c: ParsedComment) -> List[Order]:
        lo, hi, t_star = self._window(c.t_s)
        spoken = {code_key(e.code): e.code for e in self.timeline}
        orders = []
        for i, code in enumerate(c.codes):
            key, flags, conf = code_key(code), [], (c.code_conf or 0.9)
            out_code = spoken.get(key, code)
            if key not in spoken:
                near = [k for k in spoken if _osa_distance(key, k) <= 1]
                if len(near) == 1:
                    flags.append(f"did_you_mean:{spoken[near[0]]}")
                else:
                    flags.append("code_not_in_timeline")
                conf *= 0.8
            elif not any(code_key(e.code) == key and e.active_from_s <= hi and e.active_until_s >= lo
                         for e in self.timeline):
                flags.append("explicit_outside_window")
            price = self._price_for(key, t_star)
            if price is None:
                flags.append("price_unknown")
            orders.append(Order(c.comment_id if len(c.codes) == 1 else f"{c.comment_id}#{i + 1}", c.comment_id,
                                c.user, out_code, price, c.t_s, "explicit_code", round(conf, 3),
                                price is None or conf < self.cfg.review_threshold
                                or any(f.startswith("did_you_mean") for f in flags), flags))
        return orders

    # ---- time window -----------------------------------------------------------------------------------
    def _unmatched(self, c: ParsedComment, reason: str, extra: Sequence[str] = ()) -> Order:
        return Order(c.comment_id, c.comment_id, c.user, None, None, c.t_s, "unmatched", 0.0, True,
                     [reason, *extra])

    def _match_window(self, c: ParsedComment) -> Order:
        cfg = self.cfg
        if not self.timeline:
            return self._unmatched(c, "no_timeline")
        lo, hi, t_star = self._window(c.t_s)
        cands = [e for e in self.timeline if e.active_from_s <= hi and e.active_until_s >= lo]
        if not cands:
            nearest = min(self.timeline, key=lambda e: _distance(e, t_star))
            return self._unmatched(c, "out_of_window",
                                   [f"nearest={nearest.code}@{_distance(nearest, t_star):.0f}s"])

        by_code: Dict[str, List[Tuple[TimelineEntry, float]]] = {}
        for e in cands:
            by_code.setdefault(code_key(e.code), []).append((e, _entry_score(e, t_star, cfg)))
        totals = {k: sum(s for _, s in v) for k, v in by_code.items()}
        z = sum(totals.values())
        ranked = sorted(((k, t / z) for k, t in totals.items()), key=lambda kv: -kv[1])
        best_key, best_share = ranked[0]
        best_entry, best_score = max(by_code[best_key], key=lambda es: es[1])

        flags = list(best_entry.flags)
        margin = best_share - (ranked[1][1] if len(ranked) > 1 else 0.0)
        if len(ranked) > 1 and margin < cfg.ambiguity_margin:
            flags.append("ambiguous")
        conf = best_share * (0.4 + 0.6 * min(best_score, 1.0)) * best_entry.confidence
        if best_entry.price is None:
            flags.append("price_unknown")
        review = "ambiguous" in flags or conf < cfg.review_threshold or best_entry.price is None
        names = {k: max(v, key=lambda es: es[1])[0].code for k, v in by_code.items()}
        return Order(c.comment_id, c.comment_id, c.user, best_entry.code, best_entry.price, c.t_s, "time_window",
                     round(conf, 3), review, flags, [(names[k], round(s, 3)) for k, s in ranked[:3]])

    # ---- public ----------------------------------------------------------------------------------------
    def match(self, c: ParsedComment) -> List[Order]:
        """Orders for one comment: [] for non-orders, one per explicit code, else one window match."""
        if not c.is_order:
            return []
        return self._match_explicit(c) if c.codes else [self._match_window(c)]

    def match_all(self, comments: Iterable[ParsedComment]) -> List[Order]:
        orders: List[Order] = []
        last_seen: Dict[Tuple[str, str], float] = {}
        for c in sorted(comments, key=lambda c: c.t_s):
            for o in self.match(c):
                if o.code is not None:
                    k = (o.user, code_key(o.code))
                    if k in last_seen and o.t_s - last_seen[k] <= self.cfg.duplicate_window_s:
                        o.flags.append("possible_duplicate")
                        o.needs_review = True
                    last_seen[k] = o.t_s
                orders.append(o)
        return orders


# =============================================================================
# 3. Calibration and evaluation
# =============================================================================
def calibrate_delay(comments: Iterable[ParsedComment], timeline: Sequence[TimelineEntry],
                    fast_reaction_s: float = 3.0, slack_s: float = 60.0, min_entries: int = 3) -> Dict[str, float]:
    """
    Estimate the viewer delay from comments that DO carry a code (free pseudo-labels).
    For each timeline entry take the earliest explicit-code order comment for that code that arrives between
    (start - slack) and the entry's end: its lag behind the seller's first mention approximates
    delay + fast reaction. The median over entries minus `fast_reaction_s` is the suggested `delay_s`.
    Caveats: biased if the seller repeats codes late, or if buyers CF before the code is spoken.
    """
    lags = []
    by_key: Dict[str, List[ParsedComment]] = {}
    for c in comments:
        if c.is_order:
            for code in c.codes:
                by_key.setdefault(code_key(code), []).append(c)
    for e in timeline:
        ts = [c.t_s for c in by_key.get(code_key(e.code), [])
              if e.active_from_s - slack_s <= c.t_s <= e.active_until_s]
        if ts:
            lags.append(min(ts) - e.active_from_s)
    if len(lags) < min_entries:
        return {"n_entries": float(len(lags)), "suggested_delay_s": float("nan")}
    q = statistics.quantiles(lags, n=4) if len(lags) >= 4 else [min(lags), statistics.median(lags), max(lags)]
    med = statistics.median(lags)
    return {"n_entries": float(len(lags)), "median_lag_s": med, "p25_lag_s": q[0], "p75_lag_s": q[-1],
            "suggested_delay_s": max(0.0, med - fast_reaction_s)}


def evaluate_matching(orders: Sequence[Order], gold: Dict[str, str]) -> Dict[str, float]:
    """
    gold: {order_id: true code}. Orders are keyed by `order_id` (equal to comment_id for single-code comments).
    Reports accuracy over ALL gold orders (a missing order counts as wrong), plus a window-only accuracy.
    """
    by_id = {o.order_id: o for o in orders}
    n = len(gold)
    correct = unmatched = wrong = missing = review = 0
    win_total = win_ok = 0
    for oid, true_code in gold.items():
        o = by_id.get(oid)
        if o is None:
            missing += 1
            continue
        ok = o.code is not None and code_key(o.code) == code_key(true_code)
        correct += ok
        unmatched += o.code is None
        wrong += (o.code is not None) and not ok
        review += o.needs_review
        if o.match_method in ("time_window", "unmatched"):
            win_total += 1
            win_ok += ok
    div = lambda a, b: a / b if b else float("nan")                      # noqa: E731
    return {"n_gold": n, "accuracy": div(correct, n), "wrong_rate": div(wrong, n),
            "unmatched_rate": div(unmatched, n), "missing_rate": div(missing, n),
            "review_rate": div(review, n), "window_accuracy": div(win_ok, win_total)}


def sweep_windows(comments: Sequence[ParsedComment], timeline: Sequence[TimelineEntry], gold: Dict[str, str],
                  grid: Dict[str, Sequence[float]], base: Optional[MatchConfig] = None) -> List[Dict[str, float]]:
    """Grid search over MatchConfig fields, e.g. {"delay_s": [0, 5, 10], "window_before_s": [30, 45, 60]}.
    Returns rows sorted by accuracy (best first). Tune on a validation live, report on a different one."""
    base = base or MatchConfig()
    rows = []
    for values in itertools.product(*grid.values()):
        cfg = replace(base, **dict(zip(grid.keys(), values)))
        m = evaluate_matching(TimeMatcher(timeline, cfg).match_all(comments), gold)
        rows.append({**dict(zip(grid.keys(), values)), **m})
    return sorted(rows, key=lambda r: (-(r["accuracy"] if r["accuracy"] == r["accuracy"] else -1), r["unmatched_rate"]))