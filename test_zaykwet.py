"""
Tests for the dashboard stack: store, service rules, Excel/PDF export, FastAPI and the Streamlit app.
Run:  python -m unittest test_zaykwet_app -v      (pytest also works)

Uses the scripted demo live from zaykwet_pipeline: 16 comments -> 14 orders, e.g.
    c01 "CF A12" explicit | c02 "cf" window A12 | c05 repeat buyer (possible_duplicate)
    c06 ambiguous | c08 "CF A21" typo, no price | c11 bare "A12" weak | c16 unmatched
"""
import io
import os
import tempfile
import unittest
from pathlib import Path

os.environ["ZAYKWET_DB"] = ":memory:"          # importing zaykwet_api builds a default app: keep it off disk

from fastapi.testclient import TestClient            # noqa: E402
from openpyxl import load_workbook                   # noqa: E402
from pypdf import PdfReader                          # noqa: E402

import zaykwet_export                                # noqa: E402
from zaykwet_api import create_app                   # noqa: E402
from zaykwet_export import export_pdf, export_xlsx, fmt_time, pdf_capabilities   # noqa: E402
from zaykwet_pipeline import load_demo_session       # noqa: E402
from zaykwet_service import (NotFound, OrderService, ServiceError, clean_code, clean_price,   # noqa: E402
                             clean_quantity, explain_order)
from zaykwet_store import Store                      # noqa: E402

APP_DIR = Path(__file__).parent


def make_service():
    svc = OrderService(Store(":memory:"))
    return svc, load_demo_session(svc)


def by_ref(svc, sid):
    return {o["ref_id"]: o for o in svc.list_orders(sid)}


# =============================================================================
class TestValidation(unittest.TestCase):
    def test_code(self):
        self.assertEqual(clean_code(" b-05 "), "B-05")
        self.assertEqual(clean_code("a 12"), "A12")
        self.assertIsNone(clean_code(""))
        self.assertIsNone(clean_code(None))
        self.assertIsNone(clean_code(float("nan")))
        for bad in ("12", "A12!", "ကုဒ်", "A" * 20):
            with self.subTest(bad=bad):
                with self.assertRaises(ServiceError):
                    clean_code(bad)

    def test_price_and_quantity(self):
        self.assertEqual(clean_price("25,000"), 25000)
        self.assertEqual(clean_price(25000.0), 25000)
        self.assertIsNone(clean_price(""))
        for bad in (-1, "abc", 10 ** 10):
            with self.subTest(bad=bad), self.assertRaises(ServiceError):
                clean_price(bad)
        self.assertEqual(clean_quantity(None), 1)
        self.assertEqual(clean_quantity("3"), 3)
        for bad in (0, 1000, "x"):
            with self.subTest(bad=bad), self.assertRaises(ServiceError):
                clean_quantity(bad)


class TestImport(unittest.TestCase):
    def setUp(self):
        self.svc, self.sid = make_service()

    def test_counts(self):
        s = self.svc.stats(self.sid)
        self.assertEqual((s["comments"], s["orders"], s["pending"]), (16, 14, 14))

    def test_reimport_is_idempotent_and_keeps_seller_edits(self):
        o = by_ref(self.svc, self.sid)["c08"]
        self.svc.update_order(o["id"], price=25000)
        from zaykwet_pipeline import demo_inputs, run_session_pipeline
        out = run_session_pipeline(*demo_inputs())
        res = self.svc.import_pipeline(self.sid, out.comments, out.orders)
        self.assertEqual((res["orders_added"], res["orders_skipped"]), (0, 14))
        self.assertEqual(by_ref(self.svc, self.sid)["c08"]["price"], 25000)

    def test_confidence_combines_matcher_and_classifier(self):
        o = by_ref(self.svc, self.sid)
        self.assertGreater(o["c01"]["confidence"], 0.9)               # "CF A12": explicit + strong order word
        self.assertLess(o["c11"]["confidence"], 0.6)                  # bare "A12": weak order signal
        self.assertIn("weak_order_signal", o["c11"]["flags"])
        self.assertTrue(o["c11"]["needs_review"])

    def test_review_flags(self):
        o = by_ref(self.svc, self.sid)
        for ref in ("c06", "c08", "c11", "c16", "c05"):               # ambiguous, typo, weak, unmatched, duplicate
            self.assertTrue(o[ref]["needs_review"], ref)
        self.assertIn("possible_duplicate", o["c05"]["flags"])
        self.assertFalse(o["c01"]["needs_review"])

    def test_original_system_output_is_kept(self):
        o = by_ref(self.svc, self.sid)["c08"]
        self.assertEqual((o["orig_code"], o["orig_price"]), ("A21", None))

    def test_non_orders_are_not_orders_but_borderline_ones_are_listed(self):
        self.assertNotIn("c04", by_ref(self.svc, self.sid))           # price question
        self.assertEqual([c["comment_id"] for c in self.svc.list_borderline_comments(self.sid)], ["c09"])


class TestRules(unittest.TestCase):
    def setUp(self):
        self.svc, self.sid = make_service()
        self.o = by_ref(self.svc, self.sid)

    def test_cannot_confirm_without_price_or_code(self):
        r = self.svc.confirm([self.o["c08"]["id"], self.o["c16"]["id"]])
        reasons = {f["id"]: f["reason"] for f in r["failed"]}
        self.assertEqual(reasons[self.o["c08"]["id"]], "price is missing")
        self.assertEqual(reasons[self.o["c16"]["id"]], "product code is missing")
        self.assertEqual(r["changed"], [])
        self.assertEqual(self.svc.stats(self.sid)["confirmed"], 0)

    def test_edit_then_confirm_and_correction_is_tracked(self):
        pk = self.o["c08"]["id"]
        self.svc.update_order(pk, code="a12", price="25,000")
        self.assertEqual(self.svc.confirm([pk])["changed"], [pk])
        o = self.svc.get_order(pk)
        self.assertEqual((o["code"], o["price"], o["status"], o["corrected"]), ("A12", 25000, "confirmed", True))
        self.assertEqual((o["orig_code"], o["orig_price"]), ("A21", None))
        self.assertEqual(self.svc.review_report(self.sid)["by_method"][0]["corrected"], 1)

    def test_editing_a_confirmed_order_reopens_it_but_a_note_does_not(self):
        pk = self.o["c01"]["id"]
        self.svc.confirm([pk])
        self.svc.update_order(pk, note="deliver Monday")
        self.assertEqual(self.svc.get_order(pk)["status"], "confirmed")
        self.svc.update_order(pk, quantity=2)
        o = self.svc.get_order(pk)
        self.assertEqual((o["status"], o["quantity"], o["total"]), ("pending", 2, 50000))
        self.assertEqual(self.svc.stats(self.sid)["confirmed"], 0)

    def test_invalid_edit_changes_nothing(self):
        pk = self.o["c01"]["id"]
        with self.assertRaises(ServiceError):
            self.svc.update_order(pk, code="12345", price=1)
        self.assertEqual(self.svc.get_order(pk)["price"], 25000)

    def test_clearing_a_field(self):
        pk = self.o["c01"]["id"]
        self.assertIsNone(self.svc.update_order(pk, price=None)["price"])

    def test_reject_and_reopen(self):
        pk = self.o["c04" if "c04" in self.o else "c06"]["id"]
        self.assertEqual(self.svc.reject([pk])["changed"], [pk])
        self.assertEqual(self.svc.get_order(pk)["status"], "rejected")
        self.assertEqual(self.svc.reopen([pk])["changed"], [pk])
        self.assertEqual(self.svc.get_order(pk)["status"], "pending")
        self.assertEqual([a["action"] for a in self.svc.audit(self.sid) if a["ref_id"] == "c06"][:2],
                         ["reopen", "reject"])

    def test_same_status_is_a_no_op(self):
        pk = self.o["c01"]["id"]
        self.svc.confirm([pk])
        self.assertEqual(self.svc.confirm([pk])["changed"], [])

    def test_unknown_order(self):
        with self.assertRaises(NotFound):
            self.svc.get_order(99999)
        self.assertEqual(self.svc.confirm([99999])["failed"][0]["id"], 99999)

    def test_confirm_clear_only_takes_confident_unflagged_orders(self):
        r = self.svc.confirm_clear(self.sid)                      # default 0.7
        confirmed = {o["ref_id"] for o in self.svc.list_orders(self.sid, status="confirmed")}
        self.assertEqual(confirmed, {"c01", "c02", "c03", "c10", "c14", "c15"})
        self.assertEqual(len(r["changed"]), 6)
        self.assertTrue(all(not o["needs_review"] for o in self.svc.list_orders(self.sid, status="confirmed")))
        self.assertEqual(self.svc.stats(self.sid)["revenue"], 155000)

    def test_confirm_clear_threshold(self):
        self.assertEqual(len(self.svc.confirm_clear(self.sid, 0.9)["changed"]), 2)

    def test_filters_and_search(self):
        self.assertEqual(len(self.svc.list_orders(self.sid, attention_only=True)), 7)
        self.assertEqual([o["ref_id"] for o in self.svc.list_orders(self.sid, search="ကိုကျော်ဇင်")], ["c03"])
        self.assertEqual({o["code"] for o in self.svc.list_orders(self.sid, search="d7")}, {"D7"})
        self.svc.confirm([self.o["c01"]["id"]])
        self.assertEqual(len(self.svc.list_orders(self.sid, status=["confirmed", "rejected"])), 1)

    def test_manual_order(self):
        o = self.svc.add_manual_order(self.sid, "Daw Mya", "b5", 30000, 2)
        self.assertEqual((o["match_method"], o["code"], o["total"], o["status"]), ("manual", "B5", 60000, "pending"))
        self.assertFalse(o["corrected"])
        with self.assertRaises(ServiceError):
            self.svc.add_manual_order(self.sid, "", "B5")
        with self.assertRaises(ServiceError):
            self.svc.add_manual_order(self.sid, "X", "")
        self.assertEqual(self.svc.review_report(self.sid)["decided"], 0)      # manual orders never count as system output

    def test_add_order_from_borderline_comment_once(self):
        cm = self.svc.list_borderline_comments(self.sid)[0]
        o = self.svc.add_order_from_comment(self.sid, cm["id"])
        self.assertEqual((o["buyer"], o["comment_text"], o["status"]), ("Nandar", "CF ရလား?", "pending"))
        self.assertTrue(o["needs_review"])
        self.assertEqual(self.svc.list_borderline_comments(self.sid), [])
        with self.assertRaises(ServiceError):
            self.svc.add_order_from_comment(self.sid, cm["id"])

    def test_delete_session_cascades(self):
        self.svc.delete_session(self.sid)
        self.assertEqual(self.svc.store.query("SELECT COUNT(*) AS n FROM orders")[0]["n"], 0)
        self.assertEqual(self.svc.store.query("SELECT COUNT(*) AS n FROM audit_log")[0]["n"], 0)
        with self.assertRaises(NotFound):
            self.svc.get_session(self.sid)


class TestReports(unittest.TestCase):
    def setUp(self):
        self.svc, self.sid = make_service()
        self.svc.confirm_clear(self.sid)

    def test_summaries(self):
        s = self.svc.summaries(self.sid)
        hnin = next(r for r in s["by_buyer"] if r["buyer"] == "Hnin Hnin")
        self.assertEqual((hnin["items"], hnin["total"]), (2, 50000))
        self.assertEqual(sum(r["total"] for r in s["by_buyer"]), 155000)
        self.assertEqual(sum(r["revenue"] for r in s["by_product"]), 155000)
        self.assertEqual(s["by_buyer"][0]["total"], max(r["total"] for r in s["by_buyer"]))

    def test_review_report_accept_rate(self):
        r = self.svc.review_report(self.sid)
        self.assertEqual((r["decided"], r["accepted_as_is"], r["accepted_as_is_rate"]), (6, 6, 1.0))
        pk = by_ref(self.svc, self.sid)["c06"]["id"]
        self.svc.reject([pk])
        r = self.svc.review_report(self.sid)
        self.assertEqual((r["decided"], r["accepted_as_is_rate"]), (7, 6 / 7))

    def test_explain_keeps_code_case_and_mentions_alternatives(self):
        o = by_ref(self.svc, self.sid)
        self.assertIn("A12", explain_order(o["c06"]))                 # regression: .capitalize() lowercased codes
        self.assertIn("equally well", explain_order(o["c06"]))
        self.assertIn("looks like A12", explain_order(o["c08"]))
        self.assertIn("price not found", explain_order(o["c08"]))
        self.assertIn("buyer wrote the code", explain_order(o["c01"]).lower())
        self.assertIn("no product", explain_order(o["c16"]).lower())


# =============================================================================
class TestExport(unittest.TestCase):
    def setUp(self):
        self.svc, self.sid = make_service()
        self.svc.confirm_clear(self.sid)
        self.o = by_ref(self.svc, self.sid)
        self.svc.update_order(self.o["c08"]["id"], code="A12", price=25000)
        self.svc.confirm([self.o["c08"]["id"], self.o["c03"]["id"]])
        self.confirmed = self.svc.list_orders(self.sid, status="confirmed")
        self.summ = self.svc.summaries(self.sid)

    def test_excel_contents(self):
        wb = load_workbook(io.BytesIO(export_xlsx("Demo", self.confirmed, self.summ)))
        self.assertEqual(wb.sheetnames, ["Orders", "By buyer", "By product"])
        ws = wb["Orders"]
        rows = list(ws.iter_rows(min_row=2, values_only=True))
        data, total = rows[:-1], rows[-1]
        self.assertEqual(len(data), len(self.confirmed))
        self.assertEqual(total[1], "TOTAL")
        self.assertEqual(total[5], sum(o["total"] for o in self.confirmed))
        self.assertIn("ကိုကျော်ဇင်", {r[1] for r in data})                # Burmese survives
        self.assertEqual(ws["E2"].number_format, "#,##0")
        self.assertEqual(ws.freeze_panes, "A2")
        self.assertEqual({r[2] for r in data}, {o["code"] for o in self.confirmed})

    def test_unconfirmed_orders_are_never_exported_even_if_passed(self):
        wb = load_workbook(io.BytesIO(export_xlsx("Demo", self.svc.list_orders(self.sid), self.summ)))
        self.assertEqual(wb["Orders"].max_row, len(self.confirmed) + 2)   # header + rows + total

    def test_pdf_is_valid_and_has_burmese_capable_fonts(self):
        self.assertTrue(pdf_capabilities()["burmese_ok"], pdf_capabilities())
        data = export_pdf("Demo (ဒီနေ့)", self.confirmed, self.summ)
        self.assertTrue(data.startswith(b"%PDF"))
        r = PdfReader(io.BytesIO(data))
        text = "".join(p.extract_text() for p in r.pages)
        for needle in ("ZayKwet AI", "Confirmed orders", "A12", "By buyer", "By product", "25,000"):
            self.assertIn(needle, text)
        names = {f for p in r.pages for f in (p["/Resources"].get("/Font") or {})}
        self.assertTrue(len(names) >= 2)                                  # Latin font + Myanmar fallback embedded

    def test_pdf_with_no_confirmed_orders(self):
        data = export_pdf("Empty", [], {"by_buyer": [], "by_product": []})
        self.assertIn("No confirmed orders yet", PdfReader(io.BytesIO(data)).pages[0].extract_text())

    def test_pdf_degrades_gracefully_without_fonts(self):
        original = zaykwet_export.find_font_dir
        zaykwet_export.find_font_dir = lambda: None
        try:
            data = export_pdf("Demo (ဒီနေ့)", self.confirmed, self.summ)
        finally:
            zaykwet_export.find_font_dir = original
        text = PdfReader(io.BytesIO(data)).pages[0].extract_text()
        self.assertIn("Burmese font files not found", text)
        self.assertIn("A12", text)

    def test_many_orders_paginate(self):
        big = [dict(self.confirmed[0], buyer=f"Buyer {i}", id=1000 + i) for i in range(80)]
        self.assertGreater(len(PdfReader(io.BytesIO(export_pdf("Big", big, self.summ))).pages), 1)

    def test_fmt_time(self):
        self.assertEqual((fmt_time(5), fmt_time(135.4), fmt_time(3725)), ("00:05", "02:15", "1:02:05"))


# =============================================================================
class TestApi(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(":memory:"))
        self.sid = self.client.post("/sessions/demo").json()["session_id"]

    def orders(self, **params):
        return self.client.get(f"/sessions/{self.sid}/orders", params=params).json()

    def test_health_and_lists(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/sessions").json()[0]["n_orders"], 14)
        self.assertEqual(len(self.orders()), 14)
        self.assertEqual(len(self.orders(attention_only=True)), 7)
        self.assertEqual(self.client.get(f"/sessions/{self.sid}/stats").json()["orders"], 14)

    def test_patch_only_changes_sent_fields_and_null_clears(self):
        pk = next(o for o in self.orders() if o["ref_id"] == "c01")["id"]
        r = self.client.patch(f"/orders/{pk}", json={"quantity": 3})
        self.assertEqual((r.status_code, r.json()["quantity"], r.json()["price"]), (200, 3, 25000))
        r = self.client.patch(f"/orders/{pk}", json={"price": None})
        self.assertIsNone(r.json()["price"])

    def test_errors(self):
        pk = self.orders()[0]["id"]
        self.assertEqual(self.client.patch(f"/orders/{pk}", json={"code": "12345"}).status_code, 422)
        self.assertEqual(self.client.patch(f"/orders/{pk}", json={"price": -5}).status_code, 422)
        self.assertEqual(self.client.get("/orders/99999").status_code, 404)
        self.assertEqual(self.client.get("/sessions/999/orders").status_code, 404)

    def test_confirm_flow_and_failures(self):
        o = {x["ref_id"]: x["id"] for x in self.orders()}
        r = self.client.post("/orders/confirm", json={"ids": [o["c01"], o["c08"]]}).json()
        self.assertEqual(r["changed"], [o["c01"]])
        self.assertEqual(r["failed"][0]["reason"], "price is missing")
        self.assertEqual(self.client.post(f"/sessions/{self.sid}/confirm-clear", params={"min_confidence": 0.7}).json()
                         ["changed"].__len__(), 5)                       # c01 was already confirmed
        self.assertEqual(len(self.orders(status="confirmed")), 6)

    def test_manual_borderline_and_summary(self):
        r = self.client.post(f"/sessions/{self.sid}/orders", json={"buyer": "Daw Mya", "code": "b5", "price": 30000})
        self.assertEqual((r.status_code, r.json()["code"]), (201, "B5"))
        cm = self.client.get(f"/sessions/{self.sid}/borderline-comments").json()[0]
        r = self.client.post(f"/sessions/{self.sid}/borderline-comments/{cm['id']}/add-order")
        self.assertEqual(r.status_code, 201)
        self.assertEqual(self.client.post(f"/sessions/{self.sid}/borderline-comments/{cm['id']}/add-order").status_code, 422)
        self.assertEqual(self.client.get(f"/sessions/{self.sid}/summary").json()["by_buyer"], [])

    def test_exports(self):
        self.client.post(f"/sessions/{self.sid}/confirm-clear")
        x = self.client.get(f"/sessions/{self.sid}/export.xlsx")
        self.assertEqual(x.status_code, 200)
        self.assertIn("spreadsheetml", x.headers["content-type"])
        self.assertEqual(load_workbook(io.BytesIO(x.content))["Orders"].max_row, 8)
        p = self.client.get(f"/sessions/{self.sid}/export.pdf")
        self.assertEqual(p.headers["content-type"], "application/pdf")
        self.assertTrue(p.content.startswith(b"%PDF"))
        self.assertIn("attachment", p.headers["content-disposition"])

    def test_delete_session(self):
        self.assertEqual(self.client.delete(f"/sessions/{self.sid}").status_code, 204)
        self.assertEqual(self.client.get("/sessions").json(), [])


# =============================================================================
class TestDashboardHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        cls.app = app

    def setUp(self):
        self.svc, self.sid = make_service()
        self.orders = self.svc.list_orders(self.sid)
        self.base = self.app.orders_frame(self.orders)

    def test_frame_shape_and_nullable_price(self):
        self.assertEqual(len(self.base), 14)
        self.assertEqual(list(self.base.index), [o["id"] for o in self.orders])
        self.assertTrue(self.base["Price"].isna().any())                  # c08 and c16 have no price

    def test_no_edits_means_no_changes(self):
        self.assertEqual(self.app.collect_edits(self.base, self.base.copy()), {})

    def test_collect_edits_detects_real_changes_only(self):
        edited = self.base.copy()
        pk = self.base.index[0]
        edited.at[pk, "Code"] = "B5"
        edited.at[pk, "Price"] = 30000
        pk2 = self.base.index[1]
        edited.at[pk2, "Note"] = ""                                        # "" vs "" is not a change
        edited.at[pk2, "Qty"] = float(self.base.at[pk2, "Qty"])            # 1 vs 1.0 is not a change
        self.assertEqual(self.app.collect_edits(self.base, edited), {int(pk): {"code": "B5", "price": 30000}})

    def test_clearing_a_cell_becomes_none(self):
        edited = self.base.copy()
        pk = self.base.index[0]
        edited.at[pk, "Price"] = pd_na()
        self.assertEqual(self.app.collect_edits(self.base, edited), {int(pk): {"price": None}})

    def test_apply_edits_reports_errors_per_order(self):
        a, b = self.base.index[0], self.base.index[1]
        saved, errors = self.app.apply_edits(self.svc, {int(a): {"quantity": 2}, int(b): {"code": "12345"}})
        self.assertEqual(saved, 1)
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.svc.get_order(int(a))["quantity"], 2)

    def test_status_labels(self):
        o = by_ref(self.svc, self.sid)
        self.assertEqual(self.app.status_label(o["c01"]), "⚪ Pending")
        self.assertEqual(self.app.status_label(o["c06"]), "⚠️ Check")
        self.svc.confirm([o["c01"]["id"]])
        self.assertEqual(self.app.status_label(self.svc.get_order(o["c01"]["id"])), "✅ Confirmed")


def pd_na():
    import pandas as pd
    return pd.NA


class TestStreamlitApp(unittest.TestCase):
    """Runs the real app script headlessly with streamlit's AppTest."""

    def setUp(self):
        import streamlit as st
        st.cache_resource.clear()
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("ZAYKWET_DB")
        os.environ["ZAYKWET_DB"] = str(Path(self._tmp.name) / "ui.db")

    def tearDown(self):
        os.environ["ZAYKWET_DB"] = self._old if self._old is not None else ":memory:"
        self._tmp.cleanup()

    def start(self):
        from streamlit.testing.v1 import AppTest
        return AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=60).run()

    def test_empty_state(self):
        at = self.start()
        self.assertFalse(at.exception)
        self.assertIn("Load demo live", at.info[0].value)

    def test_demo_then_confirm_clear_then_filters(self):
        at = self.start()
        at.sidebar.button[0].click().run()
        self.assertFalse(at.exception)
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual((metrics["Comments analysed"], metrics["Orders found"]), ("16", "14"))
        self.assertEqual(metrics["⚠️ Need attention"], "7")

        next(b for b in at.button if b.label.startswith("⚡")).click().run()
        self.assertFalse(at.exception)
        self.assertIn("Confirmed 6 order(s).", [s.value for s in at.success])
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual((metrics["✅ Confirmed"], metrics["Confirmed revenue (MMK)"]), ("6", "155,000"))
        self.assertFalse(next(d for d in at.get("download_button") if "Excel" in d.label).proto.disabled)

        for view in ("Needs attention", "Confirmed", "Rejected", "All"):
            at.radio[0].set_value(view).run()
            self.assertFalse(at.exception, view)

    def test_confirm_without_selection_gives_a_hint(self):
        at = self.start()
        at.sidebar.button[0].click().run()
        next(b for b in at.button if b.label.startswith("✅ Confirm selected")).click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Tick" in i.value for i in at.info))


if __name__ == "__main__":
    unittest.main()