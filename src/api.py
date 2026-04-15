"""
api.py — FastAPI wrapper for the RAG production pipeline.

Exposes:
  POST /query   — ask a question, get an answer + sources + metrics
  GET  /health  — liveness check for deployment monitoring

Run locally:
  uvicorn src.api:app --reload --port 8000

Or via Docker:
  docker compose up
"""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Allow imports from src/ when running via uvicorn from project root
sys.path.insert(0, str(Path(__file__).parent))

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Production API",
    description="Production-grade RAG pipeline — built by Jerico Hernandez (agentstoproduction.com)",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str

    model_config = {"json_schema_extra": {"example": {"question": "What is RAG and why does it matter?"}}}


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    tokens_used: int
    latency_ms: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Liveness check. Returns 200 if the API is running."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Run the full RAG pipeline for a single question.

    - Retrieves the top-4 relevant chunks from the vector store
    - Generates an answer grounded in that context (no hallucination)
    - Traces the query in Langfuse if credentials are configured
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")

    try:
        from chain import ask
        result = ask(request.question)
        return QueryResponse(**result)
    except FileNotFoundError as e:
        # ChromaDB not built yet — client needs to run ingest first
        raise HTTPException(
            status_code=503,
            detail=f"Vector store not ready. Run ingest first: {e}",
        )
    except Exception as e:
        logger.error("Query failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal error. Check server logs.")
