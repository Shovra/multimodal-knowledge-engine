from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.service import (
    KnowledgeEngineService,
    QueryRequest,
    QueryResponse,
)


def create_app(
    engine: KnowledgeEngineService | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if getattr(application.state, "engine", None) is None:
            application.state.engine = KnowledgeEngineService()
        yield
        if engine is None and getattr(application.state, "engine", None):
            application.state.engine.close()

    application = FastAPI(
        title="Multimodal Enterprise Knowledge Engine",
        version="0.1.0",
        lifespan=lifespan,
    )
    if engine is not None:
        application.state.engine = engine

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/query", response_model=QueryResponse)
    def query_knowledge(req: QueryRequest) -> QueryResponse:
        service: KnowledgeEngineService = application.state.engine
        return service.query(req)

    return application


app = create_app()
