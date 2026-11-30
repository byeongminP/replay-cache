from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import Field

from workbench.config import get_settings
from workbench.db import check_db_health
from workbench.api.insight import build_router
from workbench.llm import GatewayLLMClient, ReplayMissError
from workbench.models import Principal, RAGResponse, ReplayMode, StrictModel, Variant
from workbench.rag_sut.pipeline import run_rag


class RAGQueryRequest(StrictModel):
    principal: Principal
    query: str = Field(..., min_length=1)
    variant: Variant = "baseline"
    replay_mode: ReplayMode = "auto"
    k: int = Field(default=5, ge=1, le=50)


class StampedeProbeRequest(StrictModel):
    concurrency: int = Field(default=16, ge=1, le=64)
    prompt: str = Field(default="stampede-probe", min_length=1)
    replay_mode: ReplayMode = "auto"


def create_app() -> FastAPI:
    @asynccontextmanager
    async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            llm_client: GatewayLLMClient | None = getattr(application.state, "llm_client", None)
            if llm_client is not None:
                llm_client.close()

    api = FastAPI(title="ReplayCache Workbench API", version="0.1.0", lifespan=_lifespan)
    api.state.llm_client = None

    def _get_llm_client() -> GatewayLLMClient:
        settings = get_settings()
        client: GatewayLLMClient | None = api.state.llm_client
        if (
            client is None
            or client.base_url != settings.replay_cache_url
            or client.client_key != settings.replay_client_key
        ):
            if client is not None:
                client.close()
            client = GatewayLLMClient(
                base_url=settings.replay_cache_url,
                client_key=settings.replay_client_key,
                gen_model=settings.gen_model,
                embed_model=settings.embed_model,
            )
            api.state.llm_client = client
        return client

    @api.exception_handler(ReplayMissError)
    async def _handle_replay_miss(_request: Request, exc: ReplayMissError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "replay_miss", "status_code": 412, "detail": exc.detail},
        )

    @api.get("/health")
    def health() -> JSONResponse:
        settings = get_settings()
        db_ok = check_db_health(settings.owner_database_url)
        return JSONResponse(
            status_code=200 if db_ok else 503,
            content={
                "status": "ok" if db_ok else "degraded",
                "service": "workbench",
                "db_ok": db_ok,
                "replay_cache_url": settings.replay_cache_url,
            },
        )

    api.include_router(build_router(_get_llm_client))

    @api.post("/api/rag/query", response_model=RAGResponse)
    def rag_query(req: RAGQueryRequest) -> RAGResponse:
        return run_rag(
            req.principal,
            req.query,
            variant=req.variant,
            replay_mode=req.replay_mode,
            k=req.k,
            llm_client=_get_llm_client(),
        )

    @api.post("/api/probes/stampede")
    async def stampede_probe(req: StampedeProbeRequest) -> dict[str, object]:
        settings = get_settings()
        url = f"{settings.replay_cache_url.rstrip('/')}/v1beta/models/{settings.gen_model}:generateContent"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": req.prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }
        headers = {
            "x-goog-api-key": settings.replay_client_key,
            "x-replay-mode": req.replay_mode,
        }
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                responses = await asyncio.gather(
                    *(client.post(url, json=payload, headers=headers) for _ in range(req.concurrency))
                )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"ReplayCache unreachable at {settings.replay_cache_url}: {exc}",
            ) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        statuses: dict[int, int] = {}
        for r in responses:
            statuses[r.status_code] = statuses.get(r.status_code, 0) + 1
        return {
            "concurrency": req.concurrency,
            "elapsed_ms": elapsed_ms,
            "status_counts": statuses,
        }

    return api


app = create_app()
