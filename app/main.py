"""FastAPI application. Run with: uvicorn app.main:create_app --factory"""

import re
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__
from .agent import Agent
from .config import Settings, load_settings
from .index import HybridIndex
from .ingest import SUPPORTED
from .llm import LLMUnavailable, make_llm

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    doc_id: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    doc_id: str | None = None


def create_app(settings: Settings | None = None, index=None, llm=None) -> FastAPI:
    settings = settings or load_settings()
    index = index or HybridIndex(settings)
    llm = llm or make_llm(settings)
    agent = Agent(index, llm, settings.max_agent_steps)
    uploads = settings.data_dir / "files"
    uploads.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="PolicyLens", version=__version__)

    @app.get("/", include_in_schema=False)
    def ui():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "documents": len(index.docs), "chunks": len(index.chunks)}

    @app.get("/documents")
    def list_documents():
        return list(index.docs.values())

    @app.post("/documents", status_code=201)
    def upload_document(file: UploadFile = File(...)):
        name = re.sub(r"[^\w.\- ]", "_", Path(file.filename or "").name)
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(415, f"Supported types: {', '.join(sorted(SUPPORTED))}")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 25 MB")
        path = uploads / name
        path.write_bytes(data)
        try:
            return index.add_document(path, name)
        except Exception as exc:  # unreadable or empty document
            raise HTTPException(422, f"Could not ingest document: {exc}")

    @app.get("/documents/{doc_id}")
    def get_document(doc_id: str):
        if doc_id not in index.docs:
            raise HTTPException(404, "Document not found")
        return index.docs[doc_id]

    @app.delete("/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str):
        if not index.delete_document(doc_id):
            raise HTTPException(404, "Document not found")

    @app.post("/search")
    def search(req: SearchRequest):
        return {"results": index.search(req.query, req.k, req.doc_id)}

    @app.post("/ask")
    def ask(req: AskRequest):
        if not index.chunks:
            raise HTTPException(409, "No documents indexed yet")
        try:
            return agent.ask(req.question, req.doc_id)
        except LLMUnavailable as exc:
            raise HTTPException(503, str(exc))

    return app
