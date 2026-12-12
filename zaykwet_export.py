"""
zaykwet_export.py - Excel (.xlsx) and PDF export of CONFIRMED orders.

    export_xlsx(session_name, orders, summaries) -> bytes     (openpyxl)
    export_pdf(session_name, orders, summaries)  -> bytes     (fpdf2 + HarfBuzz text shaping)

Why fpdf2 and not reportlab: Burmese needs OpenType shaping (stacked consonants, vowel re-ordering).
reportlab cannot shape, so Burmese text comes out broken; fpdf2 can, via `uharfbuzz`.
The PDF needs two fonts: a Latin font (digits, codes, prices) and a Myanmar font used as fallback.
Both are bundled in ./fonts (SIL OFL). Set ZAYKWET_FONT_DIR to use another folder.

    pip install openpyxl fpdf2 uharfbuzz
"""
from __future__ import annotations
import io
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
PDF_MIME = "application/pdf"
_HEADER_FILL = "1F4E79"
_FONT_FILES = {"NotoSans": ("NotoSans-Regular.ttf", "NotoSans-Bold.ttf"),
               "NotoMM": ("NotoSansMyanmar-Regular.ttf", "NotoSansMyanmar-Bold.ttf")}


def fmt_time(t_s: float) -> str:
    m, s = divmod(int(round(t_s)), 60)
    return f"{m // 60:d}:{m % 60:02d}:{s:02d}" if m >= 60 else f"{m:02d}:{s:02d}"


def _confirmed(orders: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Defence in depth: only confirmed orders can ever be exported."""
    return [o for o in orders if o["status"] == "confirmed"]


# =============================================================================
# Excel
# =============================================================================
def _write_sheet(ws, headers: Sequence[str], rows: Sequence[Sequence[Any]], money_cols: Sequence[int],
                 widths: Sequence[int], total_row: Optional[Sequence[Any]] = None) -> None:
    ws.append(list(headers))
    for r in rows:
        ws.append(list(r))
    if total_row is not None:
        ws.append(list(total_row))
        for c in ws[ws.max_row]:
            c.font = Font(bold=True)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor=_HEADER_FILL)
        c.alignment = Alignment(horizontal="center", vertical="center")
    for col in money_cols:
        for cell in ws[get_column_letter(col)][1:]:
            cell.number_format = "#,##0"
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    if rows:
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows) + 1}"


def export_xlsx(session_name: str, orders: Sequence[Dict[str, Any]], summaries: Dict[str, List[Dict[str, Any]]]) -> bytes:
    """Sheets: Orders (one row per confirmed order), By buyer (packing/collection list), By product."""
    orders = _confirmed(orders)
    wb = Workbook()
    ws = wb.active
    ws.title = "Orders"
    rows = [(i, o["buyer"], o["code"], o["quantity"], o["price"], o["total"], o["comment_text"], fmt_time(o["t_s"]),
             o["note"]) for i, o in enumerate(orders, 1)]
    _write_sheet(ws, ["No.", "Buyer", "Product code", "Qty", "Unit price (MMK)", "Total (MMK)", "Buyer's comment",
                      "Comment time", "Note"], rows, [5, 6], [6, 24, 14, 6, 16, 16, 34, 13, 24],
                 ("", "TOTAL", "", sum(o["quantity"] for o in orders), "", sum(o["total"] or 0 for o in orders)))
    for row in ws.iter_rows(min_row=2, max_col=9):
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=(c.column == 7))

    wb_b = wb.create_sheet("By buyer")
    _write_sheet(wb_b, ["Buyer", "Items", "Total (MMK)"], [(r["buyer"], r["items"], r["total"]) for r in summaries["by_buyer"]],
                 [3], [28, 10, 18], ("TOTAL", sum(r["items"] for r in summaries["by_buyer"]),
                                     sum(r["total"] for r in summaries["by_buyer"])))
    wb_p = wb.create_sheet("By product")
    _write_sheet(wb_p, ["Product code", "Quantity", "Buyers", "Revenue (MMK)"],
                 [(r["code"], r["quantity"], r["buyers"], r["revenue"]) for r in summaries["by_product"]],
                 [4], [16, 10, 10, 18], ("TOTAL", sum(r["quantity"] for r in summaries["by_product"]), "",
                                         sum(r["revenue"] for r in summaries["by_product"])))
    wb.properties.title = f"ZayKwet AI orders - {session_name}"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# =============================================================================
# PDF
# =============================================================================
def find_font_dir() -> Optional[Path]:
    """Folder that contains all four bundled TTF files, or None."""
    for d in (os.getenv("ZAYKWET_FONT_DIR"), Path(__file__).parent / "fonts"):
        if d and all((Path(d) / f).exists() for pair in _FONT_FILES.values() for f in pair):
            return Path(d)
    return None


def pdf_capabilities() -> Dict[str, Any]:
    """What the PDF export can do on this machine (shown in the dashboard)."""
    try:
        import uharfbuzz  # noqa: F401
        shaping = True
    except ImportError:
        shaping = False
    font_dir = find_font_dir()
    return {"font_dir": str(font_dir) if font_dir else None, "burmese_ok": bool(font_dir) and shaping,
            "problem": None if (font_dir and shaping) else
            ("Burmese font files not found in ./fonts" if not font_dir else "install uharfbuzz for Burmese shaping")}


def export_pdf(session_name: str, orders: Sequence[Dict[str, Any]], summaries: Dict[str, List[Dict[str, Any]]]) -> bytes:
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    orders = _confirmed(orders)
    caps = pdf_capabilities()

    class PDF(FPDF):
        def footer(self) -> None:
            self.set_y(-12)
            self.set_font(base, size=8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 8, f"ZayKwet AI   |   page {self.page_no()} / {{nb}}", align="C")

    pdf = PDF(format="A4")
    pdf.alias_nb_pages()
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(True, margin=16)
    if caps["burmese_ok"]:
        d = Path(caps["font_dir"])
        for family, (regular, bold) in _FONT_FILES.items():
            pdf.add_font(family, "", str(d / regular))
            pdf.add_font(family, "B", str(d / bold))
        pdf.set_fallback_fonts(["NotoMM"], exact_match=True)
        pdf.set_text_shaping(True)
        base = "NotoSans"
        clean = lambda s: str(s)                                                       # noqa: E731
    else:                                                                              # degraded but never crashes
        base = "helvetica"
        clean = lambda s: str(s).encode("latin-1", "replace").decode("latin-1")        # noqa: E731
    pdf.add_page()

    head = FontFace(emphasis="BOLD", color=(255, 255, 255), fill_color=(31, 78, 121))
    pdf.set_font(base, "B", 18)
    pdf.cell(0, 10, "ZayKwet AI - Confirmed orders", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(base, "", 11)
    pdf.cell(0, 6, clean(f"Live: {session_name}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"Generated {datetime.now():%Y-%m-%d %H:%M}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    if not caps["burmese_ok"]:
        pdf.set_text_color(180, 0, 0)
        pdf.cell(0, 6, f"Warning: {caps['problem']}; Burmese text replaced by '?'.", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    total = sum(o["total"] or 0 for o in orders)
    items = sum(o["quantity"] for o in orders)
    pdf.set_font(base, "B", 12)
    pdf.cell(0, 8, f"{len(orders)} orders   |   {items} items   |   Total {total:,} MMK", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    def table(title: str, headers: Sequence[str], widths: Sequence[int], aligns: Sequence[str],
              rows: Sequence[Sequence[Any]]) -> None:
        pdf.set_font(base, "B", 13)
        pdf.cell(0, 9, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(base, "", 10)
        with pdf.table(col_widths=tuple(widths), text_align=tuple(aligns), headings_style=head, line_height=7,
                       borders_layout="HORIZONTAL_LINES") as t:
            r = t.row()
            for h in headers:
                r.cell(h)
            for row in rows:
                r = t.row()
                for v in row:
                    r.cell(clean(v))
        pdf.ln(4)

    if not orders:
        pdf.set_font(base, "", 12)
        pdf.cell(0, 10, "No confirmed orders yet.", new_x="LMARGIN", new_y="NEXT")
    else:
        table("Orders", ["No.", "Buyer", "Code", "Qty", "Unit price", "Total"], [12, 66, 24, 14, 30, 30],
              ["CENTER", "LEFT", "LEFT", "RIGHT", "RIGHT", "RIGHT"],
              [(i, o["buyer"], o["code"], o["quantity"], f"{o['price']:,}", f"{o['total']:,}")
               for i, o in enumerate(orders, 1)])
        table("By buyer", ["Buyer", "Items", "Total (MMK)"], [100, 30, 46], ["LEFT", "RIGHT", "RIGHT"],
              [(r["buyer"], r["items"], f"{r['total']:,}") for r in summaries["by_buyer"]])
        table("By product", ["Code", "Quantity", "Buyers", "Revenue (MMK)"], [46, 36, 36, 58],
              ["LEFT", "RIGHT", "RIGHT", "RIGHT"],
              [(r["code"], r["quantity"], r["buyers"], f"{r['revenue']:,}") for r in summaries["by_product"]])
    return bytes(pdf.output())