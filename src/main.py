from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api import query, trace, ingest

from src.agent import get_agent

_agent = get_agent()

def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        global _agent
        print("[Startup] Loading Agent…")
        print("[Startup] Agent ready.")
        yield
        print("[Shutdown] Cleaning up.")


    app = FastAPI(
        title="Cyber Ireland 2022 — Agentic Query API",
        description=(
            "Autonomous LLM agent backed by a ChromaDB vector store. "
            "Answers complex, multi-step queries over the Cyber Ireland 2022 Report."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(query.router)
    app.include_router(trace.router)
    app.include_router(ingest.router)

    @app.get("/health")
    async def health() -> Dict[str, str]:
        return {"status": "ok", "agent": "loaded" if _agent else "not_loaded"}
    
    return app





