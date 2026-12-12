from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from zaykwet_asr import ASRConfig, WhisperTranscriber, build_initial_prompt, run_condition
from zaykwet_comments import load_comments_csv
from zaykwet_export import PDF_MIME, XLSX_MIME, export_pdf, export_xlsx, fmt_time, pdf_capabilities
from zaykwet_pipeline import load_demo_session, run_session_pipeline, store_output
from zaykwet_service import OrderService, ServiceError
from zaykwet_store import Store

DB_PATH = os.getenv("ZAYKWET_DB", "zaykwet.db")
# Streamlit renamed `use_container_width=True` to `width="stretch"`; support both.
STRETCH: Dict[str, Any] = ({"width": "stretch"} if "stretch" in (st.button.__doc__ or "")
                           else {"use_container_width": True})
EDITABLE = {"Code": "code", "Qty": "quantity", "Price": "price", "Note": "note"}
FILTERS = ["All", "Needs attention", "Pending", "Confirmed", "Rejected"]
VIDEO_TYPES = ["mp4", "mov", "mkv", "webm", "avi", "m4v", "wav", "mp3", "m4a"]


# =============================================================================
# Pure helpers (no Streamlit calls: unit-testable)
# =============================================================================
def status_label(o: Dict[str, Any]) -> str:
    if o["status"] == "confirmed":
        return "✅ Confirmed"
    if o["status"] == "rejected":
        return "❌ Rejected"
    return "⚠️ Check" if o["needs_review"] else "⚪ Pending"


def orders_frame(orders: List[Dict[str, Any]]) -> pd.DataFrame:
    """One row per order; the index is the database id so edits can be mapped back."""
    return pd.DataFrame({
        "Select": [False] * len(orders),
        "Status": [status_label(o) for o in orders],
        "Buyer": [o["buyer"] for o in orders],
        "Comment": [o["comment_text"] for o in orders],
        "Time": [fmt_time(o["t_s"]) for o in orders],
        "Code": [o["code"] or "" for o in orders],
        "Qty": [o["quantity"] for o in orders],
        "Price": pd.array([o["price"] for o in orders], dtype="Int64"),
        "Total": pd.array([o["total"] for o in orders], dtype="Int64"),
        "Confidence": [o["confidence"] for o in orders],
        "Why": [o["reason"] for o in orders],
        "Note": [o["note"] for o in orders],
    }, index=pd.Index([o["id"] for o in orders], name="id"))


def _blank(v: Any) -> bool:
    """None, empty text, NaN and pandas NA all count as "empty"."""
    if v is None:
        return True
    if isinstance(v, str):
        return v.strip() == ""
    return bool(pd.isna(v))


def _differs(a: Any, b: Any) -> bool:
    if _blank(a) or _blank(b):
        return _blank(a) != _blank(b)
    try:
        return float(a) != float(b)
    except (TypeError, ValueError):
        return str(a).strip() != str(b).strip()


def collect_edits(original: pd.DataFrame, edited: pd.DataFrame) -> Dict[int, Dict[str, Any]]:
    """{order id: {field: new value}} for the editable columns that changed."""
    changes: Dict[int, Dict[str, Any]] = {}
    for pk in edited.index:
        d = {field: (None if _blank(edited.at[pk, col]) else edited.at[pk, col])
             for col, field in EDITABLE.items() if _differs(original.at[pk, col], edited.at[pk, col])}
        if d:
            changes[int(pk)] = d
    return changes


def apply_edits(svc: OrderService, changes: Dict[int, Dict[str, Any]]) -> Tuple[int, List[str]]:
    saved, errors = 0, []
    for pk, fields in changes.items():
        try:
            svc.update_order(pk, **fields)
            saved += 1
        except ServiceError as e:
            errors.append(f"Order #{pk}: {e}")
    return saved, errors


@st.cache_resource
def _cached_transcriber(model_size: str, language: Optional[str], initial_prompt: Optional[str]) -> WhisperTranscriber:
    cfg = ASRConfig(model_size=model_size, language=language, initial_prompt=initial_prompt, beam_size=3, max_chunk_s=10, word_timestamps=False, local_files_only=Path(model_size).is_dir())
    return WhisperTranscriber(cfg)


def import_video_and_comments(
    svc: OrderService,
    name: str,
    media_path: Path,
    comments_csv_path: Optional[Path],
    *,
    delay_s: float = 4.0,
    audio_start_offset_s: float = 0.0,
    model_size: str = "small",
    language: Optional[str] = "my",
    dsp_condition: str = "none",
    prompt_codes_text: str = "",
    ocr_config=None,
    verified_prices_text: str = "",
    single_product_code: Optional[str] = None,
) -> int:
    """Transcribe a video/audio file directly with Whisper and run the order pipeline."""
    codes = [c.strip() for c in prompt_codes_text.replace("၊", ",").split(",") if c.strip()]
    from zaykwet_catalog import parse_prices
    verified_prices = parse_prices(verified_prices_text)
    init_prompt = build_initial_prompt(codes=codes) if codes else None
    cfg = ASRConfig(model_size=model_size, language=language, initial_prompt=init_prompt, beam_size=3, max_chunk_s=10, word_timestamps=False, local_files_only=Path(model_size).is_dir())

    if dsp_condition != "none":
        segments, asr_stats = run_condition(media_path, dsp_condition, cfg)
    else:
        asr = _cached_transcriber(model_size, language, init_prompt)
        segments = asr.transcribe_file(media_path)
        asr_stats = dict(asr.last_stats)

    raws = load_comments_csv(comments_csv_path, audio_start_offset_s=audio_start_offset_s) if comments_csv_path else []
    out = run_session_pipeline(segments, raws, delay_s=delay_s, learner=svc.learner,
                               video_path=media_path if comments_csv_path is None else None, ocr_config=ocr_config, verified_prices=verified_prices, single_product_code=single_product_code)
    return store_output(
        svc,
        name,
        out,
        source="video_direct",
        meta={
            "media_file": media_path.name,
            "comment_source": "csv" if comments_csv_path else "ocr",
            "delay_s": delay_s,
            "audio_start_offset_s": audio_start_offset_s,
            "model_size": model_size,
            "language": language,
            "dsp_condition": dsp_condition,
            **asr_stats,
        },
    )


# =============================================================================
# Streamlit plumbing
# =============================================================================
@st.cache_resource
def get_service() -> OrderService:
    return OrderService(Store(DB_PATH))


def flash(kind: str, msg: str) -> None:
    """Queue a message that survives the st.rerun() after an action."""
    st.session_state.setdefault("flash", []).append((kind, msg))


def show_flash() -> None:
    for kind, msg in st.session_state.pop("flash", []):
        getattr(st, kind)(msg)


def refresh() -> None:
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1   # drop stale editor state
    st.rerun()


def sidebar(svc: OrderService) -> None:
    st.sidebar.title("🛍️ ZayKwet AI")
    st.sidebar.caption("Live-selling order assistant")
    if st.sidebar.button("▶ Load demo live", type="primary", **STRETCH):
        st.session_state["session_id"] = load_demo_session(svc)
        flash("success", "Demo live loaded: scripted seller speech + 16 buyer comments went through the pipeline.")
        refresh()

    sessions = svc.list_sessions()
    ids = [s["id"] for s in sessions]
    if ids and st.session_state.get("session_id") not in ids:
        st.session_state["session_id"] = ids[0]
    if ids:
        by_id = {s["id"]: s for s in sessions}
        st.sidebar.selectbox("Live session", ids, key="session_id", format_func=lambda i:
                             f"#{i} · {by_id[i]['name']} · {by_id[i]['n_confirmed']}/{by_id[i]['n_orders']} confirmed")

    with st.sidebar.expander("🎥 Import video + comments (no JSON needed)"):
        st.caption("Upload video with visible buyer: comment overlays, or use CSV with video/audio.")
        v_name = st.text_input("Session name", "My video live", key="v_session_name")
        vfile = st.file_uploader("Video / Audio file", type=VIDEO_TYPES, key="v_uploader")
        mode = st.radio("Comment source", ["Video OCR", "CSV"], key="comment_source")
        vcfile = st.file_uploader("Comments (.csv)", type="csv", key="v_comments_uploader") if mode == "CSV" else None
        single = st.checkbox("All selected comments belong to one product")
        single_code = st.text_input("Product code", value="B16") if single else None
        st.caption("Use only for a verified single-product recording and its relevant comments.")
        ocr_config = None
        with st.expander("Advanced settings"):
            if mode == "Video OCR":
                from zaykwet_video_comments import OCRConfig
                left, right = st.slider("OCR horizontal region", 0.0, 1.0, (0.12, 0.80))
                top, bottom = st.slider("OCR vertical region", 0.0, 1.0, (0.50, 0.855))
                interval = st.number_input("OCR sample interval (s)", 0.25, 5.0, 1.0, 0.25)
                exe = st.text_input("Tesseract executable (optional)", value="")
                layout = st.selectbox("OCR layout", ["replay", "inline"])
                offset = None
                if layout == "replay" and st.checkbox("I verified replay clock alignment"):
                    from zaykwet_replay_clock import replay_offset
                    clip_anchor = st.number_input("Clip playback position (seconds)", min_value=0.0)
                    live_anchor = st.number_input("Original live playback position at same instant (seconds)", min_value=0.0)
                    offset = replay_offset(clip_anchor, live_anchor)
                    st.caption("Only use continuous, unedited recordings at normal speed. Comment timestamps are not playback anchors.")
                ocr_config = OCRConfig(interval_s=interval, roi=(left, top, right, bottom), executable=exe, layout=layout, replay_offset_s=offset)

            local_models = [str(p) for p in (Path(__file__).resolve().parent / "models").glob("*") if (p / "model.bin").is_file() and (p / "tokenizer.json").is_file()]
            model_size = st.selectbox("Whisper model", sorted(local_models) + ["tiny", "base", "small", "medium", "large-v3"], index=0 if local_models else 2)
            lang_choice = st.selectbox("Language", ["my", "en", "auto"], index=0)
            dsp_cond = st.selectbox("DSP preset", ["none", "raw", "norm_vad", "spec_sub", "wiener"], index=0)
            prompt_codes = st.text_input("Hint codes (optional)", placeholder="A12, B5, C101",
                                         help="Comma-separated product codes to bias Whisper initial_prompt.")
        from zaykwet_catalog import ProductCatalog
        product_catalog = ProductCatalog()
        verified_prices_text = st.text_area("Verified product prices (CODE=MMK, one per line)", value="\n".join(f"{c}={p}" for c,p in product_catalog.prices().items()), key="persistent_catalog_editor")
        if st.button("Save catalog (replace saved prices)"):
            try:
                product_catalog.replace(verified_prices_text)
                st.success("Catalog saved locally")
            except ValueError as exc:
                st.error(str(exc))
        with st.expander("Product inventory (manual stock count)"):
            inventory = product_catalog.inventory()
            st.dataframe([dict(code=c,name=n,price=p,stock=q) for c,n,p,q in inventory])
            if inventory:
                inv_code = st.selectbox("Inventory product", [r[0] for r in inventory])
                inv_name = st.text_input("Product name")
                inv_stock = st.number_input("Available stock", min_value=0, step=1)
                if st.button("Save stock count"):
                    product_catalog.set_inventory(inv_code, inv_name, int(inv_stock))
                    st.rerun()
            st.caption("Manual stock ledger; order confirmation does not automatically deduct stock.")
        v_delay = st.number_input("Viewer delay (s)", 0.0, 120.0, 4.0, 1.0, key="v_delay")
        v_offset = st.number_input("Audio starts after live start (s)", 0.0, 7200.0, 0.0, 1.0, key="v_offset")

        if st.button("Process recording", disabled=not (vfile and (vcfile or (mode == "Video OCR" and Path(vfile.name).suffix.lower() not in {".wav", ".mp3", ".m4a"}))), **STRETCH):
            if single and not __import__("re").fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,11}", single_code.strip()):
                st.error("Enter a valid product code")
                return
            suffix = Path(vfile.name).suffix or ".mp4"
            with tempfile.TemporaryDirectory() as d:
                media_p = Path(d) / f"input_media{suffix}"
                csv_p = Path(d) / "comments.csv"
                media_p.write_bytes(vfile.getvalue())
                if vcfile:
                    csv_p.write_bytes(vcfile.getvalue())
                try:
                    with st.spinner("Transcribing video with Whisper and matching orders..."):
                        sid = import_video_and_comments(
                            svc,
                            v_name,
                            media_p,
                            csv_p if vcfile else None,
                            delay_s=v_delay,
                            audio_start_offset_s=v_offset,
                            model_size=model_size,
                            language=None if lang_choice == "auto" else lang_choice,
                            dsp_condition=dsp_cond,
                            prompt_codes_text=prompt_codes,
                            ocr_config=ocr_config,
                            verified_prices_text=verified_prices_text,
                            single_product_code=single_code,
                        )
                    st.session_state["_pending_session_id"] = sid
                    st.rerun()
                    flash("success", f"Transcribed video and imported “{v_name}”.")
                    refresh()
                except (ServiceError, KeyError, ValueError, OSError, RuntimeError, ImportError) as e:
                    st.error(f"Could not process video: {e}")

    with st.sidebar.expander("📂 Import transcript JSON + comments"):
        st.caption("Use an existing transcript JSON from zaykwet_asr.save_transcript + comments CSV.")
        name = st.text_input("Session name", "My live", key="t_session_name")
        tfile = st.file_uploader("Transcript (.json)", type="json", key="t_uploader")
        cfile = st.file_uploader("Comments (.csv)", type="csv", key="t_comments_uploader")
        delay = st.number_input("Viewer delay (s)", 0.0, 120.0, 4.0, 1.0,
                                help="Seconds viewers see the stream behind the seller. Calibrate with calibrate_delay().",
                                key="t_delay")
        offset = st.number_input("Audio starts after live start (s)", 0.0, 7200.0, 0.0, 1.0, key="t_offset")
        if st.button("Run pipeline", disabled=not (tfile and cfile), key="run_json_pipeline", **STRETCH):
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "t.json").write_bytes(tfile.getvalue())
                (Path(d) / "c.csv").write_bytes(cfile.getvalue())
                try:
                    from zaykwet_pipeline import import_files
                    st.session_state["session_id"] = import_files(svc, name, Path(d) / "t.json", Path(d) / "c.csv",
                                                                  delay, offset)
                    flash("success", f"Imported “{name}”.")
                    refresh()
                except (ServiceError, KeyError, ValueError, OSError) as e:
                    st.error(f"Could not import: {e}")

    if ids:
        with st.sidebar.expander("🗑 Delete this session"):
            if st.button("Delete permanently", **STRETCH):
                svc.delete_session(st.session_state["session_id"])
                st.session_state.pop("session_id", None)
                refresh()


def metrics_row(stats: Dict[str, Any]) -> None:
    cols = st.columns(6)
    for col, (label, value) in zip(cols, [
            ("Comments analysed", stats["comments"]), ("Orders found", stats["orders"]),
            ("⚠️ Need attention", stats["attention"]), ("✅ Confirmed", stats["confirmed"]),
            ("❌ Rejected", stats["rejected"]), ("Confirmed revenue (MMK)", f"{stats['revenue']:,}")]):
        col.metric(label, value)


def orders_tab(svc: OrderService, sid: int) -> None:
    all_orders = svc.list_orders(sid)
    by_id = {o["id"]: o for o in all_orders}
    top = st.columns([6, 3])
    view = top[0].radio("Show", FILTERS, horizontal=True, label_visibility="collapsed", key="view_filter")
    search = top[1].text_input("Search buyer / comment / code", label_visibility="collapsed",
                               placeholder="🔍 Search buyer, comment or code")
    status = {"Pending": "pending", "Confirmed": "confirmed", "Rejected": "rejected"}.get(view)
    orders = svc.list_orders(sid, status=status, attention_only=(view == "Needs attention"), search=search)

    if not all_orders:
        st.info("No orders in this session yet.")
    elif not orders:
        st.info("No orders match this filter.")
    else:
        base = orders_frame(orders)
        edited = st.data_editor(
            base, key=f"editor_{st.session_state.get('editor_version', 0)}_{sid}_{view}_{search}",
            hide_index=True, num_rows="fixed", **STRETCH,
            column_order=["Select", "Buyer", "Code", "Qty", "Price", "Total", "Status", "Comment"],
            disabled=[c for c in base.columns if c not in ("Select", *EDITABLE)],
            column_config={
                "Select": st.column_config.CheckboxColumn("✓", width="small"),
                "Status": st.column_config.TextColumn(width="medium"),
                "Comment": st.column_config.TextColumn(width="medium"),
                "Time": st.column_config.TextColumn(width="small", help="Comment time on the audio clock"),
                "Code": st.column_config.TextColumn(width="small", help="Edit if the system picked the wrong product",
                                                    validate=r"^([A-Za-z][A-Za-z0-9\-]{0,11})?$"),
                "Qty": st.column_config.NumberColumn(width="small", min_value=1, max_value=999, step=1, format="%d"),
                "Price": st.column_config.NumberColumn("Unit price (MMK)", min_value=0, step=500, format="localized"),
                "Total": st.column_config.NumberColumn("Total (MMK)", format="localized"),
                "Confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent",
                                                              help="Match confidence × P(comment is an order)"),
                "Why": st.column_config.TextColumn("Why this match?", width="large"),
            })
        selected = [int(i) for i in edited.index[edited["Select"]]]
        changes = collect_edits(base, edited)

        b = st.columns([1.2, 1.4, 1.2, 1.2, 3])
        save = b[0].button("💾 Save edits", disabled=not changes, **STRETCH)
        confirm = b[1].button("✅ Confirm selected", type="primary", **STRETCH)
        reject = b[2].button("❌ Reject selected", **STRETCH)
        reopen = b[3].button("↩️ Reopen selected", **STRETCH)
        c = st.columns([2, 3, 4])
        clear = c[0].button("⚡ Confirm all clear orders", **STRETCH,
                            help="Confirms pending orders with nothing flagged and confidence above the slider.")
        min_conf = c[1].slider("Minimum confidence", 0.5, 0.95, 0.7, 0.05, label_visibility="collapsed")
        if changes:
            c[2].caption(f"✏️ {len(changes)} unsaved edit(s). They are saved automatically when you confirm or reject.")

        if save or confirm or reject or reopen or clear:
            saved, errors = apply_edits(svc, changes)
            for e in errors:
                flash("error", e)
            if saved:
                flash("success", f"Saved {saved} edit(s).")
            if errors:
                flash("warning", "Fix the problems above, then try again.")
            elif (confirm or reject or reopen) and not selected:
                flash("info", "Tick the ✓ box of at least one order first.")
            elif confirm or reject or reopen or clear:
                verb, res = (("Confirmed", svc.confirm(selected)) if confirm else
                             ("Rejected", svc.reject(selected)) if reject else
                             ("Reopened", svc.reopen(selected)) if reopen else
                             ("Confirmed", svc.confirm_clear(sid, min_conf)))
                if res["changed"]:
                    flash("success", f"{verb} {len(res['changed'])} order(s).")
                for f in res["failed"]:
                    o = by_id.get(f["id"])
                    flash("warning", f"Not confirmed: {o['buyer'] if o else f['id']} ({o['comment_text'] if o else ''})"
                                     f" - {f['reason']}.")
                if clear and not res["changed"]:
                    flash("info", "No pending order is clear enough. Lower the slider or review them by hand.")
            refresh()

        with st.expander("🔎 Order details (system output vs. your decision)"):
            pick = st.selectbox("Order", [o["id"] for o in orders], key=f"pick_{sid}",
                                format_func=lambda i: f"{by_id[i]['buyer']} · {by_id[i]['comment_text']}")
            o = by_id[pick]
            d1, d2, d3 = st.columns(3)
            d1.markdown(f"**Comment**  \n{o['comment_text']}  \n*{fmt_time(o['t_s'])} · {o['buyer']}*")
            d2.markdown(f"**System said**  \n`{o['orig_code'] or '-'}` · {o['orig_price'] or '-'} MMK  \n"
                        f"**Now**  \n`{o['code'] or '-'}` · {o['price'] or '-'} MMK × {o['quantity']}")
            d3.markdown(f"**Method:** {o['match_method']}  \n**Confidence:** {o['confidence']:.0%}  \n"
                        f"**Flags:** {', '.join(o['flags']) or '-'}")
            if o["candidates"]:
                st.caption("Candidate products considered (share of plausibility):")
                st.dataframe(pd.DataFrame(o["candidates"], columns=["Code", "Share"]), hide_index=True, **STRETCH)

    border = svc.list_borderline_comments(sid)
    if border:
        with st.expander(f"❓ Possible missed orders ({len(border)})"):
            st.caption("Uncertain comments the system did NOT turn into orders, e.g. “CF ရလား?”.")
            for cm in border:
                r = st.columns([1, 6, 2])
                r[0].write(fmt_time(cm["t_s"]))
                r[1].write(f"**{cm['buyer']}**: {cm['text']}")
                if r[2].button("Add as order", key=f"addc_{cm['id']}"):
                    try:
                        svc.add_order_from_comment(sid, cm["id"])
                        flash("success", "Added. Fill in the code and price, then confirm.")
                        refresh()
                    except ServiceError as e:
                        st.error(str(e))

    with st.expander("➕ Add an order manually"):
        with st.form("manual_order", clear_on_submit=True):
            f1, f2, f3, f4 = st.columns([3, 2, 1, 2])
            buyer, code = f1.text_input("Buyer"), f2.text_input("Product code")
            qty = f3.number_input("Qty", 1, 999, 1)
            price = f4.number_input("Unit price (MMK)", 0, 1_000_000_000, 0, 500)
            if st.form_submit_button("Add order"):
                try:
                    svc.add_manual_order(sid, buyer, code, price or None, qty)
                    flash("success", "Order added.")
                    refresh()
                except ServiceError as e:
                    st.error(str(e))


def summary_tab(svc: OrderService, sid: int) -> None:
    s = svc.summaries(sid)
    if not s["by_buyer"]:
        st.info("Confirm some orders to see totals per buyer and product.")
    else:
        left, right = st.columns(2)
        left.subheader("By buyer")
        left.dataframe(pd.DataFrame(s["by_buyer"]).rename(columns={"buyer": "Buyer", "items": "Items",
                                                                      "total": "Total (MMK)"}), hide_index=True,
                       column_config={"Total (MMK)": st.column_config.NumberColumn(format="localized")}, **STRETCH)
        right.subheader("By product")
        prod = pd.DataFrame(s["by_product"]).rename(columns={"code": "Code", "quantity": "Qty", "buyers": "Buyers",
                                                               "revenue": "Revenue (MMK)"})
        right.dataframe(prod, hide_index=True,
                        column_config={"Revenue (MMK)": st.column_config.NumberColumn(format="localized")}, **STRETCH)
        st.bar_chart(prod.set_index("Code")["Revenue (MMK)"])

    st.subheader("How accurate was the system? (from your decisions)")
    r = svc.review_report(sid)
    if not r["decided"]:
        st.caption("Confirm or reject orders and this fills in.")
        return
    m = st.columns(3)
    m[0].metric("Orders decided", r["decided"])
    m[1].metric("Accepted without any change", f"{r['accepted_as_is_rate']:.0%}")
    m[2].metric("Review time (first→last decision)",
                f"{r['review_seconds'] / 60:.1f} min" if r["review_seconds"] else "n/a")
    st.dataframe(pd.DataFrame(r["by_method"]).rename(columns={
        "method": "Match method", "decided": "Decided", "accepted_as_is": "Accepted as is",
        "corrected": "Corrected by seller", "rejected": "Rejected"}), hide_index=True, **STRETCH)
    st.caption("Review time includes idle time: for the user study also record a stopwatch. "
               "“Accepted as is” per match method is a seller-judged extraction accuracy.")


def export_tab(svc: OrderService, sid: int) -> None:
    stats, session = svc.stats(sid), svc.get_session(sid)
    confirmed = svc.list_orders(sid, status="confirmed")
    st.write(f"**{stats['confirmed']}** confirmed order(s), **{stats['revenue']:,} MMK**. "
             "Only confirmed orders are exported.")
    if stats["pending"]:
        st.warning(f"{stats['pending']} order(s) are still pending and will NOT be included "
                   f"({stats['attention']} of them need attention).")
    if not confirmed:
        st.info("Confirm at least one order to enable the downloads.")
    caps = pdf_capabilities()
    if not caps["burmese_ok"]:
        st.warning(f"PDF: {caps['problem']}. Burmese text will show as “?”.")
    summ = svc.summaries(sid)
    stem = f"zaykwet_orders_{sid}"
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download Excel (.xlsx)", export_xlsx(session["name"], confirmed, summ), f"{stem}.xlsx",
                       XLSX_MIME, disabled=not confirmed, type="primary", **STRETCH)
    try:
        pdf_bytes = export_pdf(session["name"], confirmed, summ)
    except Exception as e:                                                      # never break the page on export
        pdf_bytes = b""
        st.error(f"PDF export failed: {e}")
    c2.download_button("⬇️ Download PDF", pdf_bytes, f"{stem}.pdf", PDF_MIME,
                       disabled=not (confirmed and pdf_bytes), **STRETCH)


def activity_tab(svc: OrderService, sid: int) -> None:
    rows = svc.audit(sid, 200)
    if not rows:
        st.info("No activity yet.")
        return
    st.dataframe(pd.DataFrame(rows)[["ts", "buyer", "code", "action", "field", "old_value", "new_value"]].rename(
        columns={"ts": "Time", "buyer": "Buyer", "code": "Code", "action": "Action", "field": "Field",
                 "old_value": "From", "new_value": "To"}), hide_index=True, **STRETCH)


def main() -> None:
    if "_pending_session_id" in st.session_state:
        st.session_state["session_id"] = (
            st.session_state.pop("_pending_session_id")
        )
    st.set_page_config(page_title="ZayKwet AI", page_icon="🛍️", layout="wide")
    st.markdown("<style>[data-testid=stMetric]{border:1px solid #dbe2e8;border-radius:12px;padding:16px;} .block-container{padding-top:2rem;}</style>", unsafe_allow_html=True)
    svc = get_service()
    view = st.sidebar.radio("Workspace", ["Currency recognition V18", "Existing sales dashboard"])
    if view == "Currency recognition V18":
        from zaykwet_currency_ui import workspace
        workspace()
        return
    sidebar(svc)
    st.title("ZayKwet AI | Sales workspace")
    st.caption("Review orders, verify prices and manage your live sales.")
    show_flash()
    sid = st.session_state.get("session_id")
    if sid is None:
        st.info("No live session yet. Click **▶ Load demo live** in the sidebar, or import a transcript and comments.")
        return
    rows = svc.list_orders(sid)
    active = [o for o in rows if o['status'] != 'rejected']
    stats = svc.stats(sid)
    cols = st.columns(4)
    for col, (label, value) in zip(cols, [("Order candidates", len(active)), ("Items requested", sum(o['quantity'] for o in active)), ("Estimated order value (MMK)", f"{sum(o['total'] or 0 for o in active):,}"), ("Confirmed sales (MMK)", f"{stats['revenue']:,}")]):
        col.metric(label, value)
    st.caption(f"{stats['attention']} need review · {sum(o['price'] is None for o in active)} missing prices · estimates may include duplicates.")
    t1, t2, t3, t4 = st.tabs(["📋 Orders", "👥 Summary", "📤 Export", "🧾 Activity"])
    with t1:
        orders_tab(svc, sid)
    with t2:
        summary_tab(svc, sid)
    with t3:
        export_tab(svc, sid)
    with t4:
        activity_tab(svc, sid)


if __name__ == "__main__":
    main()