"""
zaykwet_pipeline.py - glue between the NLP modules and the dashboard database.

    ASR transcript segments --extract--> ProductEvents --> timeline ┐
    raw comments ----classify + codes--> ParsedComments ────────────┴-> TimeMatcher -> Orders -> SQLite

`run_session_pipeline` is pure (no database). `load_demo_session` / `import_files` store the result.
The demo uses a scripted live stream so the defense can run WITHOUT audio, Whisper or Facebook access;
the script exercises every case the matcher handles (explicit code, single "CF", ambiguous, typo, out of window).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from zaykwet_comments import CommentParser, ParsedComment, RawComment, load_comments_csv
from zaykwet_matcher import (MatchConfig, Order, TimelineEntry, TimeMatcher, build_timeline,
                             events_from_transcript)
from zaykwet_service import OrderService
from zaykwet_learner import MatcherLearner

@dataclass
class PipelineOutput:
    comments: List[ParsedComment]
    timeline: List[TimelineEntry]
    orders: List[Order]


@dataclass
class Segment:
    """Minimal stand-in for zaykwet_asr.TranscriptSegment (anything with start_s, end_s, text works)."""
    start_s: float
    end_s: float
    text: str


def run_session_pipeline(segments: Sequence[Any], raw_comments: Iterable[RawComment], delay_s: float = 4.0,
                         catalog: Optional[Iterable[str]] = None, match_cfg: Optional[MatchConfig] = None,
                         classifier: Any = None, learner=None, video_path=None, ocr_config=None, verified_prices=None, single_product_code=None) -> PipelineOutput:
    catalog = list(dict.fromkeys([*(catalog or ()), *(verified_prices or {})])) or None
    if classifier is None:
        from zaykwet_intent import MyanmarIntentClassifier
        from pathlib import Path
        training = Path(__file__).with_name("verified_intents.csv")
        classifier = MyanmarIntentClassifier.from_csv(training, verified_prices or catalog or ()) if training.exists() else MyanmarIntentClassifier(verified_prices or catalog or ())
    timeline = build_timeline(events_from_transcript(segments, catalog))
    parser = CommentParser(classifier=classifier, catalog=catalog)
    if video_path is not None:
        from zaykwet_video_comments import extract_video_comments
        raw_comments = extract_video_comments(video_path, ocr_config)
        if not raw_comments:
            raise ValueError('No comment rows detected. Adjust OCR region or use CSV.')
    comments = parser.parse_many(raw_comments)
    matcher = TimeMatcher(timeline, match_cfg or MatchConfig(delay_s=delay_s))
    counts = learner.snapshot() if learner else {}
    for c in comments:
        if learner:
            learner.apply(c, matcher, counts)
        if video_path is not None:
            c.flags.append('video_ocr')
            c.needs_review = True
    if video_path is not None and (ocr_config is None or getattr(ocr_config, 'layout', 'replay') == 'replay'):
        # Replay clock and clip clock may differ; never infer product or price from time.
        for c in comments:
            c.flags.append('replay_clock_review')
        orders = TimeMatcher([], matcher.cfg).match_all(comments)
        if getattr(ocr_config, 'replay_offset_s', None) is not None and segments:
            start = min(s.start_s for s in segments)
            end = max(s.end_s for s in segments)
            aligned = [c for c in comments if start <= c.t_s - matcher.cfg.delay_s <= end]
            suggestions = {o.comment_id:o for o in matcher.match_all(aligned)}
            for i, o in enumerate(orders):
                if o.comment_id in suggestions:
                    orders[i] = suggestions[o.comment_id]
                    orders[i].flags.append('manual_clock_alignment')
                    orders[i].needs_review = True
    else:
        orders = matcher.match_all(comments)
    # Conservative session-wide review: uncertain speech may affect any timeline price.
    risky = {"invalid_unicode", "token_limit", "unexpected_language", "repeated_tokens", "repeated_pattern", "low_confidence", "no_myanmar_speech_review_required"}
    if any(risky.intersection(getattr(s, "flags", [])) for s in segments):
        for order in orders:
            order.needs_review = True
            order.flags.append("asr_review")
    by_id = {c.comment_id: c for c in comments}
    for o in orders:
        c = by_id[o.comment_id]
        for flag in ('learned_intent', 'video_ocr'):
            if flag in c.flags:
                o.flags.append(flag)
                o.needs_review = True
        if "learned_intent" in c.flags and 'replay_clock_review' not in c.flags:
            t = c.t_s - matcher.cfg.delay_s
            active = [e for e in timeline if e.active_from_s <= t <= e.active_until_s]
            if active:
                e = active[0]
                o.code, o.price = e.code, e.price
                o.match_method = "time_window"
                o.confidence = round(min(o.confidence, e.confidence), 3)
                o.candidates = [(e.code, 1.0)]
                evidence = counts.get(c.norm_text.strip(), {})
                if evidence.get("corrected", 0):
                    o.confidence = round(o.confidence * (1 - .3 * evidence["corrected"] / evidence["positive"]), 3)
                    o.flags.append("learned_correction_risk")
    if verified_prices:
        for o in orders:
            if o.match_method == "explicit_code" and o.code in verified_prices:
                o.price = verified_prices[o.code]
                o.flags = [f for f in o.flags if f != "price_unknown"]
                o.flags.append("seller_catalog_price")
                o.needs_review = True
    from zaykwet_sales import quantity, speech_price
    from zaykwet_matcher import code_key
    if single_product_code:
        code = single_product_code.strip().upper()
        price = (verified_prices or {}).get(code) or speech_price(segments)
        for o in orders:
            c = by_id[o.comment_id]
            if not c.codes or (len(c.codes)==1 and code_key(c.codes[0])==code_key(code)):
                o.code = code
                o.price = price
                o.needs_review = True
                o.flags.append('seller_selected_single_product')
                if price:
                    o.flags = [f for f in o.flags if f != 'price_unknown']
                    o.flags.append('seller_catalog_price' if code in (verified_prices or {}) else 'speech_price_review')
    for o in orders:
        o.quantity, uncertain = quantity(by_id[o.comment_id].raw_text)
        if uncertain or len(by_id[o.comment_id].codes)>1:
            o.quantity = 1
            o.needs_review = True
            o.flags.append('quantity_review')
    return PipelineOutput(comments, timeline, orders)


def store_output(service: OrderService, name: str, out: PipelineOutput, source: str,
                 meta: Optional[Dict[str, Any]] = None) -> int:
    sid = service.create_session(name, source, {**(meta or {}), "products": [e.code for e in out.timeline]})
    service.import_pipeline(sid, out.comments, out.orders)
    return sid


def import_files(service: OrderService, name: str, transcript_json: str | Path, comments_csv: str | Path,
                 delay_s: float = 4.0, audio_start_offset_s: float = 0.0) -> int:
    """Real inputs: transcript JSON saved by zaykwet_asr.save_transcript + comments CSV (id,user,timestamp,text)."""
    from zaykwet_asr import load_transcript
    segments, _ = load_transcript(transcript_json)
    raws = load_comments_csv(comments_csv, audio_start_offset_s=audio_start_offset_s)
    return store_output(service, name, run_session_pipeline(segments, raws, delay_s, learner=service.learner), "files",
                        {"delay_s": delay_s, "audio_start_offset_s": audio_start_offset_s})


# =============================================================================
# Scripted demo live (seconds are on the audio clock)
# =============================================================================
DEMO_SEGMENTS = [
    Segment(95, 99, "မင်္ဂလာပါ ဒီနေ့ ပစ္စည်းလေးတွေ ပြမယ်နော်"),
    Segment(100, 108, "Code A12၊ ၂၅,၀၀၀ ကျပ်"),
    Segment(112, 118, "ကျန်တာ သုံးခုပဲ ရှိတော့တယ်နော်"),                 # "three left": a quantity, not a price
    Segment(160, 168, "ကုဒ် B5 သုံးသောင်းပါ"),
    Segment(190, 194, "B5 က သုံးသောင်းပဲနော်"),
    Segment(230, 238, "Code C101၊ ၁၂,၅၀၀ ကျပ်"),
    Segment(280, 288, "ကုဒ် D7 နှစ်သောင်းငါးထောင်"),
]

_DEMO_COMMENTS = [                      # (id, buyer, t_s, text)
    ("c01", "Hnin Hnin", 114, "CF A12"),                       # explicit code
    ("c02", "Ma Su", 112, "cf"),                               # single CF -> A12 by timing
    ("c03", "ကိုကျော်ဇင်", 124, "ယူမယ်ရှင့်"),                       # Burmese order, no code
    ("c04", "Min Min", 130, "ဈေးဘယ်လောက်လဲ"),                   # price question: not an order
    ("c05", "Ma Su", 150, "CF A12"),                           # same buyer again -> possible duplicate
    ("c06", "Aye Aye", 175, "CF"),                             # right after the product change -> ambiguous
    ("c07", "Thida", 190, "yumal 😍"),                          # Burglish order -> B5
    ("c08", "Zaw Zaw", 195, "CF A21"),                         # typo of A12 -> did_you_mean
    ("c09", "Nandar", 200, "CF ရလား?"),                        # question: borderline, not an order
    ("c10", "Su Su", 212, "CFနော်"),                            # CF glued to Burmese -> B5
    ("c11", "Htet Htet", 236, "A12"),                          # bare code: weak order signal
    ("c12", "မအေးအေး", 262, "ယူမယ်"),                            # -> C101
    ("c13", "Phyu Phyu", 310, "cf"),                           # -> D7
    ("c14", "ဒေါ်သီတာ", 330, "ဝယ်မယ်"),                          # late -> D7
    ("c15", "Hnin Hnin", 340, "CF D7"),                        # explicit D7
    ("c16", "Zay Yar", 520, "CF"),                             # long after the live: unmatched
]


def demo_inputs() -> tuple[List[Segment], List[RawComment]]:
    return list(DEMO_SEGMENTS), [RawComment(cid, user, float(t), text) for cid, user, t, text in _DEMO_COMMENTS]


def load_demo_session(service: OrderService, name: Optional[str] = None) -> int:
    segments, raws = demo_inputs()
    out = run_session_pipeline(segments, raws, delay_s=4.0)
    return store_output(service, name or "Demo live (scripted)", out, "demo", {"delay_s": 4.0})