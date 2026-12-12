"""
zaykwet_service.py - business rules for the ZayKwet AI dashboard (used directly by Streamlit AND by FastAPI).

Rules enforced here (so every front end behaves the same)
---------------------------------------------------------
* An order can only be CONFIRMED when it has a product code and a price > 0.
* Editing code / price / quantity of a CONFIRMED order puts it back to PENDING (nothing unreviewed is exported).
* Only CONFIRMED orders are exported. Rejected orders are kept (for accuracy statistics), never deleted.
* The system's original answer (`orig_code`, `orig_price`) is never overwritten: it is the basis of the
  review statistics in `review_report`, e.g. "% of orders the seller accepted without changing anything".
* Overall confidence of an imported order = matcher confidence x classifier P(order).
"""
from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence

from zaykwet_store import Store, now_iso
from zaykwet_learner import MatcherLearner
PRICE_MAX = 1_000_000_000
REVIEW_CONFIDENCE = 0.6          # imported orders below this need the seller's eyes
_UNSET: Any = object()


class ServiceError(ValueError):
    """Invalid input or a rule violation (mapped to HTTP 422 by the API)."""


class NotFound(LookupError):
    """Unknown session / order (mapped to HTTP 404 by the API)."""


# =============================================================================
# Validation helpers
# =============================================================================
_CODE_RE = re.compile(r"[A-Z][A-Z0-9\-]{0,11}")


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def clean_code(v: Any) -> Optional[str]:
    if _missing(v):
        return None
    s = str(v).strip().upper().replace(" ", "")
    if not _CODE_RE.fullmatch(s):
        raise ServiceError(f"Invalid product code {v!r} (examples: A12, B-05)")
    return s


def clean_price(v: Any) -> Optional[int]:
    if _missing(v):
        return None
    try:
        p = int(round(float(str(v).replace(",", ""))))
    except ValueError as e:
        raise ServiceError(f"Invalid price {v!r}") from e
    if not 0 <= p <= PRICE_MAX:
        raise ServiceError(f"Price out of range: {p}")
    return p


def clean_quantity(v: Any) -> int:
    if _missing(v):
        return 1
    try:
        q = int(float(v))
    except ValueError as e:
        raise ServiceError(f"Invalid quantity {v!r}") from e
    if not 1 <= q <= 999:
        raise ServiceError("Quantity must be between 1 and 999")
    return q


# =============================================================================
# Human-readable explanation of why an order looks the way it does
# =============================================================================
FLAG_TEXT = {
    "asr_review": "speech recognition flagged uncertainty; verify product and price",
    "learned_intent": "seller feedback supports order intent; verify current product",
    "learned_correction_risk": "similar orders previously needed corrections",
    "video_ocr": "read from video; verify buyer and text",
    "ambiguous": "two products fit equally well, please check",
    "out_of_window": "no product was being presented at that time",
    "no_timeline": "no products were found in the seller's speech",
    "price_unknown": "price not found",
    "code_not_in_timeline": "seller never said this code",
    "explicit_outside_window": "code was spoken at a different time",
    "possible_duplicate": "same buyer ordered this code recently",
    "weak_order_signal": "comment may not be an order",
    "zawgyi_suspected": "text may be in Zawgyi",
    "price_changed": "price changed during the live",
    "price_from_earlier_mention": "price taken from an earlier mention",
    "added_by_seller": "added by the seller",
    "from_borderline_comment": "created from an uncertain comment",
}


def explain_order(o: Dict[str, Any]) -> str:
    """One short sentence for the 'Why' column."""
    method, cands = o["match_method"], o.get("candidates") or []
    if method == "explicit_code":
        parts = ["buyer wrote the code"]
    elif method == "time_window":
        parts = ["matched by timing: seller was presenting this product"]
        if len(cands) > 1:
            parts.append("also close: " + ", ".join(f"{c} {round(s * 100)}%" for c, s in cands[1:3]))
    elif method == "manual":
        parts = ["added manually"]
    else:
        parts = ["no product matched"]
    for f in o.get("flags") or []:
        if f.startswith("did_you_mean:"):
            parts.append(f"code looks like {f.split(':', 1)[1]}?")
        elif f.startswith("nearest="):
            code, _, secs = f.split("=", 1)[1].partition("@")
            parts.append(f"nearest product: {code}, {secs} away")
        elif f in FLAG_TEXT and not (f == "added_by_seller" and method == "manual"):
            parts.append(FLAG_TEXT[f])
    text = "; ".join(parts)
    return text[:1].upper() + text[1:]                    # not .capitalize(): that would lowercase "A12"


def _decorate(o: Dict[str, Any]) -> Dict[str, Any]:
    o["total"] = o["price"] * o["quantity"] if o["price"] is not None else None
    o["corrected"] = o["match_method"] != "manual" and (o["code"] != o["orig_code"] or o["price"] != o["orig_price"])
    o["reason"] = explain_order(o)
    return o


# =============================================================================
# Service
# =============================================================================
class OrderService:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.learner = MatcherLearner(store)

    # ---- sessions --------------------------------------------------------------------------------------
    def create_session(self, name: str, source: str = "pipeline", meta: Optional[Dict[str, Any]] = None) -> int:
        if not name.strip():
            raise ServiceError("Session name is required")
        return self.store.insert_session(name.strip(), source, meta)

    def list_sessions(self) -> List[Dict[str, Any]]:
        return self.store.query(
            "SELECT s.*, "
            " (SELECT COUNT(*) FROM orders o WHERE o.session_id = s.id) AS n_orders, "
            " (SELECT COUNT(*) FROM orders o WHERE o.session_id = s.id AND o.status = 'confirmed') AS n_confirmed "
            "FROM sessions s ORDER BY s.id DESC")

    def get_session(self, session_id: int) -> Dict[str, Any]:
        s = self.store.query_one("SELECT * FROM sessions WHERE id = ?", (session_id,))
        if s is None:
            raise NotFound(f"Session {session_id} not found")
        return s

    def delete_session(self, session_id: int) -> None:
        self.get_session(session_id)
        self.store.delete_session(session_id)

    # ---- import from the pipeline ----------------------------------------------------------------------
    def import_pipeline(self, session_id: int, comments: Sequence[Any], orders: Sequence[Any]) -> Dict[str, int]:
        """
        comments: ParsedComment objects (zaykwet_comments); orders: Order objects (zaykwet_matcher).
        Re-importing the same session is safe: existing rows (and the seller's edits) are kept.
        """
        self.get_session(session_id)
        by_cid = {c.comment_id: c for c in comments}
        added = skipped = 0
        stamp = now_iso()
        with self.store.tx() as conn:
            for c in comments:
                conn.execute(
                    "INSERT OR IGNORE INTO comments(session_id, comment_id, buyer, text, t_s, is_order, order_score,"
                    " codes, needs_review) VALUES (?,?,?,?,?,?,?,?,?)",
                    (session_id, c.comment_id, c.user, c.raw_text, c.t_s, int(c.is_order), c.order_score,
                     json.dumps(c.codes), int(c.needs_review)))
            for o in orders:
                pc = by_cid.get(o.comment_id)
                score = pc.order_score if pc is not None else 1.0
                conf = round(o.confidence * score, 3)
                flags = list(o.flags)
                if pc is not None:
                    if pc.order_score < 0.7:
                        flags.append("weak_order_signal")
                    flags += [f for f in pc.flags if f == "zawgyi_suspected"]
                flags = list(dict.fromkeys(flags))
                review = bool(o.needs_review) or conf < REVIEW_CONFIDENCE or "weak_order_signal" in flags \
                    or "zawgyi_suspected" in flags
                cur = conn.execute(
                    "INSERT OR IGNORE INTO orders(session_id, ref_id, comment_id, buyer, comment_text, t_s, code, price,"
                    " quantity, orig_code, orig_price, match_method, confidence, needs_review, flags, candidates,"
                    " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (session_id, o.order_id, o.comment_id, o.user, pc.raw_text if pc else "", o.t_s, o.code, o.price, clean_quantity(getattr(o, "quantity", 1)),
                     o.code, o.price, o.match_method, conf, int(review), json.dumps(flags),
                     json.dumps(o.candidates), stamp, stamp))
                if cur.rowcount:
                    added += 1
                    self.store.log(conn, cur.lastrowid, "import", "confidence", None, conf)
                else:
                    skipped += 1
        return {"orders_added": added, "orders_skipped": skipped, "comments": len(comments)}

    def retrain_matcher(self):
        return self.learner.snapshot()

    # ---- reading ---------------------------------------------------------------------------------------
    def _require(self, pk: int) -> Dict[str, Any]:
        o = self.store.query_one("SELECT * FROM orders WHERE id = ?", (pk,))
        if o is None:
            raise NotFound(f"Order {pk} not found")
        return _decorate(o)

    def get_order(self, pk: int) -> Dict[str, Any]:
        return self._require(pk)

    def list_orders(self, session_id: int, status: Optional[Iterable[str]] = None, attention_only: bool = False,
                    search: str = "") -> List[Dict[str, Any]]:
        """attention_only = pending orders the system is unsure about."""
        rows = [_decorate(o) for o in self.store.query(
            "SELECT * FROM orders WHERE session_id = ? ORDER BY t_s, id", (session_id,))]
        if status:
            wanted = {status} if isinstance(status, str) else set(status)
            rows = [o for o in rows if o["status"] in wanted]
        if attention_only:
            rows = [o for o in rows if o["status"] == "pending" and o["needs_review"]]
        if search.strip():
            q = search.strip().lower()
            rows = [o for o in rows if q in f"{o['buyer']} {o['comment_text']} {o['code'] or ''}".lower()]
        return rows

    def list_borderline_comments(self, session_id: int) -> List[Dict[str, Any]]:
        """Uncertain non-order comments (e.g. "CF ရလား?") that did not become orders."""
        return self.store.query(
            "SELECT c.* FROM comments c WHERE c.session_id = ? AND c.is_order = 0 AND c.needs_review = 1 "
            "AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.session_id = c.session_id AND o.comment_id = c.comment_id)"
            " ORDER BY c.t_s", (session_id,))

    # ---- writing ---------------------------------------------------------------------------------------
    def update_order(self, pk: int, *, code: Any = _UNSET, price: Any = _UNSET, quantity: Any = _UNSET,
                     note: Any = _UNSET) -> Dict[str, Any]:
        o = self._require(pk)
        new: Dict[str, Any] = {}
        if code is not _UNSET:
            new["code"] = clean_code(code)
        if price is not _UNSET:
            new["price"] = clean_price(price)
        if quantity is not _UNSET:
            new["quantity"] = clean_quantity(quantity)
        if note is not _UNSET:
            new["note"] = "" if _missing(note) else str(note).strip()[:500]
        changes = {k: v for k, v in new.items() if v != o[k]}
        if not changes:
            return o
        reopen = o["status"] == "confirmed" and bool({"code", "price", "quantity"} & set(changes))
        with self.store.tx() as conn:
            sets = ", ".join(f"{k} = ?" for k in changes)                  # keys come from the whitelist above
            conn.execute(f"UPDATE orders SET {sets}, updated_at = ? WHERE id = ?", (*changes.values(), now_iso(), pk))
            for k, v in changes.items():
                self.store.log(conn, pk, "edit", k, o[k], v)
            if reopen:
                conn.execute("UPDATE orders SET status = 'pending', decided_at = NULL WHERE id = ?", (pk,))
                self.store.log(conn, pk, "reopen", "status", "confirmed", "pending")
        return self._require(pk)

    def _set_status(self, pks: Iterable[int], status: str) -> Dict[str, Any]:
        done, failed = [], []
        with self.store.tx() as conn:
            for pk in pks:
                try:
                    o = self._require(pk)
                except NotFound as e:
                    failed.append({"id": pk, "reason": str(e)})
                    continue
                if status == "confirmed":
                    if not o["code"]:
                        failed.append({"id": pk, "reason": "product code is missing"})
                        continue
                    if not o["price"]:
                        failed.append({"id": pk, "reason": "price is missing"})
                        continue
                if o["status"] == status:
                    continue
                stamp = now_iso()
                conn.execute("UPDATE orders SET status = ?, decided_at = ?, updated_at = ? WHERE id = ?",
                             (status, None if status == "pending" else stamp, stamp, pk))
                action = {"confirmed": "confirm", "rejected": "reject", "pending": "reopen"}[status]
                self.store.log(conn, pk, action, "status", o["status"], status)
                done.append(pk)
        return {"changed": done, "failed": failed}

    def confirm(self, pks: Iterable[int]) -> Dict[str, Any]:
        return self._set_status(pks, "confirmed")

    def reject(self, pks: Iterable[int]) -> Dict[str, Any]:
        return self._set_status(pks, "rejected")

    def reopen(self, pks: Iterable[int]) -> Dict[str, Any]:
        return self._set_status(pks, "pending")

    def confirm_clear(self, session_id: int, min_confidence: float = 0.7) -> Dict[str, Any]:
        """Confirm every pending order the system is sure about (confidence >= threshold, nothing flagged)."""
        ids = [o["id"] for o in self.list_orders(session_id, status="pending")
               if not o["needs_review"] and o["confidence"] >= min_confidence and o["code"] and o["price"]]
        return self._set_status(ids, "confirmed")

    def _insert_manual(self, session_id: int, ref_id: str, buyer: str, text: str, t_s: float, code: Optional[str],
                       price: Optional[int], qty: int, confidence: float, flags: List[str], review: bool) -> int:
        stamp = now_iso()
        with self.store.tx() as conn:
            cur = conn.execute(
                "INSERT INTO orders(session_id, ref_id, comment_id, buyer, comment_text, t_s, code, price, quantity,"
                " match_method, confidence, needs_review, flags, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,'manual',?,?,?,?,?)",
                (session_id, ref_id, "", buyer, text, t_s, code, price, qty, confidence, int(review),
                 json.dumps(flags), stamp, stamp))
            self.store.log(conn, cur.lastrowid, "add_manual")
            return int(cur.lastrowid)

    def add_manual_order(self, session_id: int, buyer: str, code: Any, price: Any = None, quantity: Any = 1,
                         comment_text: str = "") -> Dict[str, Any]:
        self.get_session(session_id)
        if not buyer.strip():
            raise ServiceError("Buyer name is required")
        code = clean_code(code)
        if code is None:
            raise ServiceError("Product code is required")
        pk = self._insert_manual(session_id, f"manual-{uuid.uuid4().hex[:8]}", buyer.strip(), comment_text, 0.0, code,
                                 clean_price(price), clean_quantity(quantity), 1.0, ["added_by_seller"], False)
        return self._require(pk)

    def add_order_from_comment(self, session_id: int, comment_pk: int) -> Dict[str, Any]:
        """Turn an uncertain comment into a pending order (the seller then fills in what is missing)."""
        c = self.store.query_one("SELECT * FROM comments WHERE id = ? AND session_id = ?", (comment_pk, session_id))
        if c is None:
            raise NotFound(f"Comment {comment_pk} not found")
        ref = f"c-{c['comment_id']}"
        if self.store.query_one("SELECT 1 FROM orders WHERE session_id = ? AND ref_id = ?", (session_id, ref)):
            raise ServiceError("This comment is already an order")
        pk = self._insert_manual(session_id, ref, c["buyer"], c["text"], c["t_s"],
                                 c["codes"][0] if c["codes"] else None, None, 1, c["order_score"],
                                 ["from_borderline_comment"], True)
        return self._require(pk)

    # ---- reports ---------------------------------------------------------------------------------------
    def stats(self, session_id: int) -> Dict[str, Any]:
        orders = self.list_orders(session_id)
        count = lambda s: sum(1 for o in orders if o["status"] == s)                 # noqa: E731
        confirmed = [o for o in orders if o["status"] == "confirmed"]
        n_comments = self.store.query_one("SELECT COUNT(*) AS n FROM comments WHERE session_id = ?", (session_id,))
        return {
            "orders": len(orders), "pending": count("pending"), "confirmed": count("confirmed"),
            "rejected": count("rejected"),
            "attention": sum(1 for o in orders if o["status"] == "pending" and o["needs_review"]),
            "revenue": sum(o["total"] or 0 for o in confirmed),
            "comments": n_comments["n"] if n_comments else 0,
        }

    def summaries(self, session_id: int) -> Dict[str, List[Dict[str, Any]]]:
        """Totals of CONFIRMED orders per buyer and per product."""
        by_buyer: Dict[str, Dict[str, Any]] = {}
        by_code: Dict[str, Dict[str, Any]] = {}
        for o in self.list_orders(session_id, status="confirmed"):
            b = by_buyer.setdefault(o["buyer"], {"buyer": o["buyer"], "items": 0, "total": 0})
            b["items"] += o["quantity"]
            b["total"] += o["total"] or 0
            p = by_code.setdefault(o["code"], {"code": o["code"], "quantity": 0, "revenue": 0, "buyers": set()})
            p["quantity"] += o["quantity"]
            p["revenue"] += o["total"] or 0
            p["buyers"].add(o["buyer"])
        return {"by_buyer": sorted(by_buyer.values(), key=lambda r: -r["total"]),
                "by_product": sorted(({**p, "buyers": len(p["buyers"])} for p in by_code.values()),
                                     key=lambda r: -r["revenue"])}

    def review_report(self, session_id: int) -> Dict[str, Any]:
        """
        Seller decisions as an accuracy measure (system output vs. what the seller finally kept).
        accepted_as_is = confirmed with the system's code AND price untouched.
        """
        decided = [o for o in self.list_orders(session_id) if o["status"] != "pending" and o["match_method"] != "manual"]
        rows: Dict[str, Dict[str, Any]] = {}
        for o in decided:
            r = rows.setdefault(o["match_method"], {"method": o["match_method"], "decided": 0, "accepted_as_is": 0,
                                                    "corrected": 0, "rejected": 0})
            r["decided"] += 1
            if o["status"] == "rejected":
                r["rejected"] += 1
            elif o["corrected"]:
                r["corrected"] += 1
            else:
                r["accepted_as_is"] += 1
        n = len(decided)
        as_is = sum(r["accepted_as_is"] for r in rows.values())
        stamps = [datetime.fromisoformat(o["decided_at"]) for o in decided if o["decided_at"]]
        return {"decided": n, "accepted_as_is": as_is, "accepted_as_is_rate": as_is / n if n else None,
                "by_method": sorted(rows.values(), key=lambda r: r["method"]),
                "review_seconds": (max(stamps) - min(stamps)).total_seconds() if len(stamps) > 1 else None}

    def audit(self, session_id: int, limit: int = 100) -> List[Dict[str, Any]]:
        return self.store.query(
            "SELECT a.id, a.ts, a.action, a.field, a.old_value, a.new_value, o.buyer, o.ref_id, o.code "
            "FROM audit_log a JOIN orders o ON o.id = a.order_id WHERE o.session_id = ? "
            "ORDER BY a.id DESC LIMIT ?", (session_id, limit))