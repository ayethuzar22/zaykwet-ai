# ZayKwet AI: MVP dashboard

```
 seller speech ──► zaykwet_extract ─┐
 (ASR transcript)   (codes, prices)  ├─► zaykwet_matcher ──► zaykwet_pipeline ──► zaykwet_service ◄── app.py (Streamlit)
 buyer comments ──► zaykwet_comments ┘   (timeline + time       (glue)              (rules)    ◄── zaykwet_api.py (FastAPI)
                    (order / code)        window matching)                              │
                                                                          zaykwet_store (SQLite)   zaykwet_export (xlsx, pdf)
```

## Run

    pip install -r requirements.txt
    streamlit run app.py                 # dashboard  -> click "Load demo live" in the sidebar
    uvicorn zaykwet_api:app --reload     # optional API -> http://127.0.0.1:8000/docs
    python -m unittest discover -p "test_*.py"     # 181 tests

Environment: `ZAYKWET_DB` (default `zaykwet.db`), `ZAYKWET_FONT_DIR` (default `./fonts`).

## 5-minute demo script

1. **Load demo live**: a scripted stream runs through the real pipeline: 16 comments become 14 orders.
2. **Orders tab**: ⚠️ rows need attention; read the "Why this match?" column (e.g. the ambiguous `CF` right after a
   product change, `CF A21` = typo of A12, a bare `A12`, a comment 500 s after the live).
3. Fix `Zaw Zaw`'s price in the table, tick it, **Confirm selected** (edits are saved automatically).
4. Try to confirm the unmatched order: it is refused (no code / no price). Confirm the rest with **Confirm all clear orders**.
5. **Possible missed orders**: add `CF ရလား?` as an order. **Export**: download Excel and PDF.
6. **Summary**: totals, and "accepted without any change" = seller-judged extraction accuracy for the thesis.

## Rules worth mentioning in the defense

* Only confirmed orders are exported; confirming needs a code and a price.
* Editing a confirmed order puts it back to pending.
* The system's original answer is never overwritten, so corrections are measurable (`review_report`).
* Overall confidence = matcher confidence x P(comment is an order). Duplicates and weak signals go to review.

Fonts in `fonts/` are Noto Sans and Noto Sans Myanmar (SIL OFL), needed for Burmese in the PDF.