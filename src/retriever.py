"""
retriever.py — Vector store retrieval layer.

Loads the persisted ChromaDB collection and exposes two interfaces:
- get_retriever(): LangChain-compatible retriever for use in chains
- retrieve(): direct retrieval with similarity scores for debugging/evals

Design decision on k=4:
  Empirically, k=4 hits the sweet spot between context richness and
  prompt stuffing. At k>6, GPT-4o starts ignoring early context chunks.
  At k<3, recall drops for multi-facet questions. Tune per use case.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
EMBEDDING_MODEL = "text-embedding-3-small"


def _load_vectorstore() -> Chroma:
    """Load the persisted ChromaDB. Raises clear error if not found."""
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            "ChromaDB not found. Run `python src/ingest.py` first to build the index."
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
        )

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=api_key,
    )

    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name="rag_production",
    )
    logger.info("ChromaDB loaded from %s", CHROMA_DIR)
    return vectorstore


def get_retriever(k: int = 4) -> Any:
    """
    Return a LangChain BaseRetriever for use in LCEL chains.

    Args:
        k: Number of documents to retrieve per query.

    Returns:
        LangChain VectorStoreRetriever instance.
    """
    vectorstore = _load_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def retrieve(query: str, k: int = 4) -> list[tuple[Document, float]]:
    """
    Retrieve top-k documents with similarity scores.

    Useful for debugging retrieval quality and for RAGAS evaluation
    where you need to inspect what context the model actually received.

    Args:
        query: The search query string.
        k: Number of documents to return.

    Returns:
        List of (Document, score) tuples, sorted by relevance descending.
        Score is cosine similarity in [0, 1] — higher is more relevant.
    """
    vectorstore = _load_vectorstore()
    results = vectorstore.similarity_search_with_score(query, k=k)
    logger.info("Retrieved %d docs for query: '%s'", len(results), query[:60])
    return results


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "What is RAG and why does it matter?"

    try:
        results = retrieve(query, k=4)
        print(f"\nQuery: {query}")
        print(f"Top {len(results)} results:\n")
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source", "unknown")
            print(f"[{i}] Score: {score:.4f} | Source: {Path(source).name}")
            print(f"    {doc.page_content[:200].strip()}...")
            print()
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
