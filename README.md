# RAG Production Pipeline

A production-ready Retrieval-Augmented Generation system demonstrating the patterns,
tooling, and operational practices that separate a working prototype from a system
that can serve real users reliably.

Built by **Jerico Hernandez** — AI Production Specialist · [agentstoproduction.com](https://agentstoproduction.com)

---

## What This Demonstrates

| Pattern | Implementation |
|---------|---------------|
| Anti-hallucination prompting | Explicit "say I don't know" instruction in system prompt |
| Evals from day 1 | RAGAS (faithfulness, relevancy, precision, recall) |
| Full observability | Langfuse traces every query with tokens, latency, cost |
| Production chunking | RecursiveCharacterTextSplitter, chunk_size=1000, overlap=200 |
| Retrieval diagnostics | Similarity scores exposed for debugging |
| Error handling | Graceful fallbacks, clear messages, no silent failures |

---

## Stack

| Layer | Tool |
|-------|------|
| LLM | OpenAI GPT-4o |
| Orchestration | LangChain (LCEL) |
| Vector Store | ChromaDB (local) / Pinecone (prod) |
| Embeddings | OpenAI text-embedding-3-small |
| Evals | RAGAS |
| Observability | Langfuse |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up credentials
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 3. Ingest documents
python src/ingest.py

# 4. Ask questions
python src/chain.py

# 5. Run evaluations
python src/evals.py
```

---

## Project Structure

```
rag-production/
├── src/
│   ├── ingest.py      # Document loading, chunking, embedding → ChromaDB
│   ├── retriever.py   # Vector search with similarity scores
│   ├── chain.py       # RAG chain: retrieval + GPT-4o + Langfuse tracing
│   └── evals.py       # RAGAS evaluation runner
├── data/
│   └── sample.txt     # Demo document: AI in production for startups
├── evals/             # Timestamped evaluation results (JSON)
├── notebooks/
│   └── exploration.ipynb  # End-to-end walkthrough with decision rationale
├── .env.example       # Required environment variables
└── requirements.txt   # Pinned dependencies
```

---

## Evaluation Metrics

Running `python src/evals.py` produces scores for:

- **Faithfulness** — Is the answer grounded in retrieved context? (target: ≥ 0.75)
- **Answer Relevancy** — Does the answer address the question? (target: ≥ 0.70)
- **Context Precision** — Are retrieved chunks relevant? (target: ≥ 0.70)
- **Context Recall** — Were all needed chunks retrieved? (target: ≥ 0.70)

Results are saved to `evals/results_{timestamp}.json` for trend tracking.

---

## Observability

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` to enable tracing.
Every query is logged with: full prompt, response, token counts, and latency.

Sign up free at [cloud.langfuse.com](https://cloud.langfuse.com).

---

## The Production Gap

Most RAG prototypes have:
- ✅ Documents loading into a vector store
- ✅ A chain that answers questions

What they're missing:
- ❌ Evaluation baseline (how do you know quality didn't regress?)
- ❌ Observability (which queries are failing? what's the cost per query?)
- ❌ Anti-hallucination prompting (model fabricates when context is weak)
- ❌ Retrieval diagnostics (can't tell if wrong answer is retrieval or generation)

This repo has all four. That's the **$10K Production Sprint**.

→ [agentstoproduction.com](https://agentstoproduction.com)
