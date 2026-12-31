"""
FastAPI application exposing FinSight's multi-agent pipeline.

Run locally with:
    uvicorn src.api.app:app --reload
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    CompaniesResponse,
    EvaluationStatusResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from src.api.service import FinSightService


def _should_warmup_on_startup(explicit: bool | None) -> bool:
    if explicit is not None:
        return explicit
    return os.getenv("FINSIGHT_WARMUP_ON_STARTUP", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def create_app(
    service: FinSightService | None = None,
    *,
    warmup_on_startup: bool | None = None,
) -> FastAPI:
    """Create and configure the FinSight FastAPI app."""
    active_service = service or FinSightService()
    do_warmup = _should_warmup_on_startup(warmup_on_startup)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if do_warmup:
            active_service.warmup()
        try:
            yield
        finally:
            active_service.close()

    application = FastAPI(
        title="FinSight API",
        version="0.1.0",
        description="Hybrid Retrieval and Multi-Agent SEC 10-K Financial Intelligence API",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return active_service.health()

    @application.get("/companies", response_model=CompaniesResponse)
    def companies() -> CompaniesResponse:
        return active_service.list_companies()

    @application.post("/query", response_model=QueryResponse)
    def query(payload: QueryRequest) -> QueryResponse:
        try:
            return active_service.answer_query(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get(
        "/evaluations/{request_id}",
        response_model=EvaluationStatusResponse,
    )
    def evaluation(request_id: str) -> EvaluationStatusResponse:
        return active_service.get_evaluation(request_id)

    return application


app = create_app()
