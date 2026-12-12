"""
zaykwet_api.py - FastAPI wrapper around OrderService (same rules as the Streamlit dashboard).

    uvicorn zaykwet_api:app --reload        then open http://127.0.0.1:8000/docs

Useful for the defense: /docs is a live, clickable description of the backend, and any other client
(mobile app, Telegram bot, Google Sheet script) can use the same endpoints later.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from zaykwet_export import PDF_MIME, XLSX_MIME, export_pdf, export_xlsx
from zaykwet_pipeline import load_demo_session
from zaykwet_service import NotFound, OrderService, ServiceError
from zaykwet_store import Store


class OrderPatch(BaseModel):
    """Only the fields that are sent are changed; send null to clear a code/price."""
    code: Optional[str] = None
    price: Optional[int] = Field(default=None, ge=0)
    quantity: Optional[int] = Field(default=None, ge=1, le=999)
    note: Optional[str] = None


class IdList(BaseModel):
    ids: List[int]


class ManualOrder(BaseModel):
    buyer: str
    code: str
    price: Optional[int] = Field(default=None, ge=0)
    quantity: int = Field(default=1, ge=1, le=999)
    comment_text: str = ""


def create_app(db_path: Optional[str] = None) -> FastAPI:
    svc = OrderService(Store(db_path or os.getenv("ZAYKWET_DB", "zaykwet.db")))
    app = FastAPI(title="ZayKwet AI API", version="0.1",
                  description="Review queue for orders produced by the ZayKwet AI pipeline.")

    @app.exception_handler(ServiceError)
    async def _bad_input(_: Request, e: ServiceError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(e)})

    @app.exception_handler(NotFound)
    async def _missing(_: Request, e: NotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(e)})

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    # ---- sessions --------------------------------------------------------------------------------------
    @app.get("/sessions")
    def sessions() -> List[Dict[str, Any]]:
        return svc.list_sessions()

    @app.post("/sessions/demo", status_code=201)
    def demo() -> Dict[str, int]:
        return {"session_id": load_demo_session(svc)}

    @app.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: int) -> Response:
        svc.delete_session(session_id)
        return Response(status_code=204)

    @app.get("/sessions/{session_id}/stats")
    def stats(session_id: int) -> Dict[str, Any]:
        svc.get_session(session_id)
        return svc.stats(session_id)

    @app.get("/sessions/{session_id}/summary")
    def summary(session_id: int) -> Dict[str, Any]:
        svc.get_session(session_id)
        return svc.summaries(session_id)

    @app.get("/sessions/{session_id}/review-report")
    def review_report(session_id: int) -> Dict[str, Any]:
        svc.get_session(session_id)
        return svc.review_report(session_id)

    # ---- orders ----------------------------------------------------------------------------------------
    @app.get("/sessions/{session_id}/orders")
    def list_orders(session_id: int, status: Optional[List[str]] = Query(default=None),
                    attention_only: bool = False, search: str = "") -> List[Dict[str, Any]]:
        svc.get_session(session_id)
        return svc.list_orders(session_id, status, attention_only, search)

    @app.post("/sessions/{session_id}/orders", status_code=201)
    def add_order(session_id: int, body: ManualOrder) -> Dict[str, Any]:
        return svc.add_manual_order(session_id, body.buyer, body.code, body.price, body.quantity, body.comment_text)

    @app.post("/sessions/{session_id}/confirm-clear")
    def confirm_clear(session_id: int, min_confidence: float = Query(0.7, ge=0, le=1)) -> Dict[str, Any]:
        svc.get_session(session_id)
        return svc.confirm_clear(session_id, min_confidence)

    @app.get("/sessions/{session_id}/borderline-comments")
    def borderline(session_id: int) -> List[Dict[str, Any]]:
        svc.get_session(session_id)
        return svc.list_borderline_comments(session_id)

    @app.post("/sessions/{session_id}/borderline-comments/{comment_pk}/add-order", status_code=201)
    def add_from_comment(session_id: int, comment_pk: int) -> Dict[str, Any]:
        return svc.add_order_from_comment(session_id, comment_pk)

    @app.get("/orders/{pk}")
    def get_order(pk: int) -> Dict[str, Any]:
        return svc.get_order(pk)

    @app.patch("/orders/{pk}")
    def patch_order(pk: int, body: OrderPatch) -> Dict[str, Any]:
        return svc.update_order(pk, **{k: getattr(body, k) for k in body.model_fields_set})

    @app.post("/orders/confirm")
    def confirm(body: IdList) -> Dict[str, Any]:
        return svc.confirm(body.ids)

    @app.post("/orders/reject")
    def reject(body: IdList) -> Dict[str, Any]:
        return svc.reject(body.ids)

    @app.post("/orders/reopen")
    def reopen(body: IdList) -> Dict[str, Any]:
        return svc.reopen(body.ids)

    # ---- export ----------------------------------------------------------------------------------------
    def _export(session_id: int, kind: str) -> Response:
        name = svc.get_session(session_id)["name"]
        orders, summ = svc.list_orders(session_id, status="confirmed"), svc.summaries(session_id)
        data, mime = (export_xlsx(name, orders, summ), XLSX_MIME) if kind == "xlsx" else \
            (export_pdf(name, orders, summ), PDF_MIME)
        return Response(data, media_type=mime,
                        headers={"Content-Disposition": f'attachment; filename="zaykwet_orders_{session_id}.{kind}"'})

    @app.get("/sessions/{session_id}/export.xlsx")
    def export_excel(session_id: int) -> Response:
        return _export(session_id, "xlsx")

    @app.get("/sessions/{session_id}/export.pdf")
    def export_pdf_endpoint(session_id: int) -> Response:
        return _export(session_id, "pdf")

    return app


app = create_app()