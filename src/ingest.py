"""
ingest.py — Document ingestion pipeline for production RAG.

Loads .txt and .pdf files from data/, chunks them with overlap,
embeds with OpenAI text-embedding-3-small, and persists to ChromaDB.

Design decisions:
- chunk_size=1000: balances context richness vs. retrieval precision.
  Too small = fragmented context. Too large = diluted relevance scores.
- chunk_overlap=200: prevents answers from falling on chunk boundaries.
  ~20% overlap is the production sweet spot for most doc types.
- text-embedding-3-small: 5x cheaper than ada-002, better benchmarks.
  Use text-embedding-3-large only when recall quality demands it.
"""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"

# Chunking config — documented here so any engineer can revisit the tradeoffs
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EMBEDDING_MODEL = "text-embedding-3-small"


def load_documents() -> list:
    """Load all .txt and .pdf documents from the data/ directory."""
    documents = []

    # Load .txt files
    txt_files = list(DATA_DIR.glob("*.txt"))
    for txt_path in txt_files:
        loader = TextLoader(str(txt_path), encoding="utf-8")
        docs = loader.load()
        documents.extend(docs)
        logger.info("Loaded %d pages from %s", len(docs), txt_path.name)

    # Load .pdf files
    pdf_files = list(DATA_DIR.glob("*.pdf"))
    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        documents.extend(docs)
        logger.info("Loaded %d pages from %s", len(docs), pdf_path.name)

    if not documents:
        raise FileNotFoundError(
            f"No .txt or .pdf files found in {DATA_DIR}. "
            "Add documents to data/ before running ingest."
        )

    logger.info("Total documents loaded: %d", len(documents))
    return documents


def chunk_documents(documents: list) -> list:
    """Split documents into chunks using recursive character splitting."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Separators tried in order — paragraph > sentence > word > char
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(
        "Created %d chunks from %d documents (size=%d, overlap=%d)",
        len(chunks),
        len(documents),
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )
    return chunks


def build_vectorstore(chunks: list) -> Chroma:
    """Embed chunks and persist to ChromaDB."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
        )

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=api_key,
    )

    logger.info("Embedding %d chunks with %s...", len(chunks), EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name="rag_production",
    )

    logger.info("Vector store persisted to %s", CHROMA_DIR)
    return vectorstore


def run_ingestion() -> dict:
    """Full ingestion pipeline. Returns summary stats."""
    documents = load_documents()
    chunks = chunk_documents(documents)
    vectorstore = build_vectorstore(chunks)

    stats = {
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "chroma_path": str(CHROMA_DIR),
        "embedding_model": EMBEDDING_MODEL,
    }
    logger.info("Ingestion complete: %s", stats)
    return stats


if __name__ == "__main__":
    try:
        stats = run_ingestion()
        print("\n--- Ingestion Summary ---")
        for k, v in stats.items():
            print(f"  {k}: {v}")
    except Exception as e:
        logger.error("Ingestion failed: %s", e)
        sys.exit(1)
