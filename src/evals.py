"""
evals.py — RAGAS evaluation runner for the production RAG pipeline.

Evaluates retrieval and generation quality using four core RAGAS metrics:
- faithfulness: Is the answer grounded in the retrieved context?
- answer_relevancy: Does the answer address the actual question?
- context_precision: Are the retrieved chunks relevant to the question?
- context_recall: Did we retrieve all chunks needed to answer?

Why these four?
  Together they cover both retrieval quality (precision/recall) and
  generation quality (faithfulness/relevancy). A prototype might only
  check answer quality. Production requires all four to catch the full
  failure spectrum: hallucination, irrelevant retrieval, missed chunks.

Running: `python src/evals.py`
Results saved to: evals/results_{timestamp}.json
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# Add src to path when running as script
sys.path.insert(0, str(Path(__file__).parent))

from retriever import retrieve

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

EVALS_DIR = Path(__file__).parent.parent / "evals"

# Test set covering different aspects of the sample document.
# In production, generate this from real user queries via Langfuse logs.
TEST_QUESTIONS = [
    "What is RAG and why is it important for production AI systems?",
    "What are the main cost drivers when deploying LLMs at scale?",
    "How does observability help in LLMOps?",
    "What is chunking and why does chunk overlap matter?",
    "What metrics should you track to evaluate a RAG pipeline?",
]

# Ground truth answers derived from sample.txt.
# Required for context_recall — RAGAS compares retrieved context against these.
GROUND_TRUTHS = [
    (
        "RAG (Retrieval-Augmented Generation) combines a retrieval system with an LLM "
        "to ground answers in specific documents. It is critical for production because "
        "it reduces hallucinations, keeps answers current without retraining, and allows "
        "the model to cite sources."
    ),
    (
        "The main cost drivers for LLMs at scale are API token costs (prompt + completion), "
        "embedding costs during ingestion, vector database storage and query costs, and "
        "infrastructure costs for serving. Caching repeated queries can reduce costs significantly."
    ),
    (
        "Observability in LLMOps involves tracing every query with inputs, outputs, latency, "
        "and token usage. Tools like Langfuse provide dashboards to monitor quality regressions, "
        "cost spikes, and latency issues in production."
    ),
    (
        "Chunking splits documents into smaller pieces for embedding. Chunk overlap (typically "
        "10-20% of chunk size) prevents answers from being lost at chunk boundaries, ensuring "
        "that context spanning two chunks is still retrievable."
    ),
    (
        "Key RAG evaluation metrics include faithfulness (is the answer grounded in context), "
        "answer relevancy (does the answer address the question), context precision "
        "(are retrieved chunks relevant), and context recall (were all needed chunks retrieved)."
    ),
]


def build_eval_dataset() -> dict:
    """
    Build the RAGAS evaluation dataset by running retrieval for each question.

    Returns a dict compatible with ragas.evaluate():
      - question: list of questions
      - answer: list of generated answers
      - contexts: list of lists of retrieved chunk texts
      - ground_truth: list of reference answers
    """
    from chain import ask

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for i, (question, ground_truth) in enumerate(zip(TEST_QUESTIONS, GROUND_TRUTHS), 1):
        logger.info("Processing question %d/%d: %s", i, len(TEST_QUESTIONS), question[:60])

        # Get answer from RAG chain
        result = ask(question)
        answer = result["answer"]

        # Get retrieved contexts (raw text chunks)
        retrieved = retrieve(question, k=4)
        context_texts = [doc.page_content for doc, _ in retrieved]

        questions.append(question)
        answers.append(answer)
        contexts.append(context_texts)
        ground_truths.append(ground_truth)

        logger.info("  Answer length: %d chars | Contexts: %d chunks", len(answer), len(context_texts))

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }


def run_ragas_evaluation(eval_data: dict) -> dict:
    """
    Run RAGAS metrics on the evaluation dataset.

    Args:
        eval_data: Dataset dict from build_eval_dataset()

    Returns:
        Dict mapping metric names to scores (0.0 to 1.0, higher is better).
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as e:
        raise ImportError(
            f"RAGAS dependencies not installed: {e}. "
            "Run: pip install ragas datasets"
        ) from e

    dataset = Dataset.from_dict(eval_data)

    logger.info("Running RAGAS evaluation on %d questions...", len(eval_data["question"]))

    results = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        raise_exceptions=False,  # Log failures, don't abort the eval run
    )

    return dict(results)


def save_results(scores: dict, eval_data: dict) -> Path:
    """Save evaluation results to a timestamped JSON file."""
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = EVALS_DIR / f"results_{timestamp}.json"

    payload = {
        "timestamp": datetime.now().isoformat(),
        "num_questions": len(eval_data["question"]),
        "scores": scores,
        "questions": eval_data["question"],
        "answers": eval_data["answer"],
        "ground_truths": eval_data["ground_truth"],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info("Results saved to %s", output_path)
    return output_path


def print_results_table(scores: dict) -> None:
    """Print a formatted results table to stdout."""
    print("\n" + "=" * 50)
    print("  RAGAS Evaluation Results")
    print("=" * 50)

    metric_labels = {
        "faithfulness": "Faithfulness      (anti-hallucination)",
        "answer_relevancy": "Answer Relevancy  (on-topic responses)",
        "context_precision": "Context Precision (retrieval quality)",
        "context_recall": "Context Recall    (retrieval coverage)",
    }

    for metric, label in metric_labels.items():
        score = scores.get(metric, "N/A")
        if isinstance(score, float):
            bar_len = int(score * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            print(f"  {label}")
            print(f"  [{bar}] {score:.4f}")
        else:
            print(f"  {label}: {score}")
        print()

    print("=" * 50)

    # Overall health signal
    numeric_scores = [v for v in scores.values() if isinstance(v, float)]
    if numeric_scores:
        avg = sum(numeric_scores) / len(numeric_scores)
        status = "PASS" if avg >= 0.7 else "NEEDS WORK"
        print(f"  Average: {avg:.4f}  [{status}]")
    print("=" * 50 + "\n")


def run_evaluation() -> dict:
    """Full evaluation pipeline. Returns scores dict."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
        )

    logger.info("Building evaluation dataset...")
    eval_data = build_eval_dataset()

    logger.info("Running RAGAS metrics...")
    scores = run_ragas_evaluation(eval_data)

    output_path = save_results(scores, eval_data)
    print_results_table(scores)
    print(f"Full results: {output_path}")

    return scores


if __name__ == "__main__":
    try:
        run_evaluation()
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except Exception as e:
        logger.error("Evaluation failed: %s", e, exc_info=True)
        sys.exit(1)
