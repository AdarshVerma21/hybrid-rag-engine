"""RAGAS ablation benchmark comparing Dense Only vs Hybrid RRF vs Hybrid + BGE Reranker + 0.35 Gate.

Usage:
    python -m evals.run_ablation --dataset evals/benchmark_dataset.json --ci-gate
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from backend.config import get_settings
from backend.generation.generator import AnswerGenerator
from backend.pipeline import HybridRAGPipeline

logger = logging.getLogger(__name__)


@dataclass
class ConfigResult:
    name: str
    context_recall: float
    faithfulness: float
    abstention_precision: float
    p95_latency_ms: float


async def evaluate_config(
    pipeline: HybridRAGPipeline,
    dataset: List[dict],
    name: str,
    mode: str,
    use_reranker: bool,
    apply_gate: bool,
    limit: Optional[int] = None,
) -> ConfigResult:
    """Evaluate one retrieval configuration across answerable and unanswerable questions."""
    items = dataset[:limit] if limit else dataset
    latencies: List[float] = []

    answerable_questions: List[str] = []
    answerable_answers: List[str] = []
    answerable_contexts: List[List[str]] = []
    answerable_ground_truths: List[str] = []

    unanswerable_total = 0
    unanswerable_abstained = 0

    for row in items:
        q = row["question"]
        t0 = time.perf_counter()

        candidates, _ = pipeline.retriever.search(
            queries=[q],
            top_n=pipeline.settings.rerank_top_n,
            mode=mode,
        )

        abstained = False
        if use_reranker:
            rr = pipeline.reranker.rerank(
                query=q,
                candidates=candidates,
                top_k=pipeline.settings.final_top_k,
                apply_gate=apply_gate,
            )
            contexts = rr.chunks
            abstained = rr.abstained
        else:
            contexts = candidates[: pipeline.settings.final_top_k]

        if abstained:
            answer = AnswerGenerator.build_abstention_answer("Score below 0.35 threshold.")
        else:
            gen = await pipeline.generator.generate(q, contexts)
            answer = gen.answer

        latencies.append((time.perf_counter() - t0) * 1000.0)

        if row.get("answerable", True):
            answerable_questions.append(q)
            answerable_answers.append(answer)
            answerable_contexts.append([c.text for c in contexts])
            answerable_ground_truths.append(row.get("ground_truth", ""))
        else:
            unanswerable_total += 1
            if abstained or "cannot answer" in answer.lower() or "insufficient" in answer.lower():
                unanswerable_abstained += 1

    # Compute RAGAS Context Recall & Faithfulness
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import context_recall, faithfulness

    ragas_ds = Dataset.from_dict(
        {
            "question": answerable_questions,
            "answer": answerable_answers,
            "contexts": answerable_contexts,
            "ground_truth": answerable_ground_truths,
        }
    )
    scores = evaluate(ragas_ds, metrics=[context_recall, faithfulness])
    recall_val = float(scores["context_recall"])
    faith_val = float(scores["faithfulness"])

    abstain_prec = (
        unanswerable_abstained / unanswerable_total if unanswerable_total > 0 else 1.0
    )
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0

    return ConfigResult(
        name=name,
        context_recall=round(recall_val, 4),
        faithfulness=round(faith_val, 4),
        abstention_precision=round(abstain_prec, 4),
        p95_latency_ms=round(p95_ms, 1),
    )


def format_markdown_table(results: List[ConfigResult]) -> str:
    """Render ablation benchmark results as a README-ready Markdown table."""
    lines = [
        "| Configuration | Context Recall | Faithfulness | Abstention Precision | p95 Latency (ms) |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.context_recall:.3f} | {r.faithfulness:.3f} | "
            f"{r.abstention_precision:.3f} | {r.p95_latency_ms:.1f} |"
        )
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAGAS ablation benchmark.")
    parser.add_argument("--dataset", default="evals/benchmark_dataset.json")
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit.")
    parser.add_argument("--ci-gate", action="store_true", help="Exit 1 if quality gates fail.")
    parser.add_argument("--output", default="evals/ablation_report.md")
    args = parser.parse_args()

    settings = get_settings()
    dataset_path = Path(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    pipeline = HybridRAGPipeline(settings=settings)
    configs = [
        ("Dense Only (Qdrant)", "dense", False, False),
        ("Hybrid RRF (k=60)", "hybrid", False, False),
        ("Hybrid + BGE Reranker + 0.35 Gate", "hybrid", True, True),
    ]

    results: List[ConfigResult] = []
    for name, mode, use_rerank, apply_gate in configs:
        logger.info("Evaluating configuration: %s", name)
        res = await evaluate_config(
            pipeline=pipeline,
            dataset=dataset,
            name=name,
            mode=mode,
            use_reranker=use_rerank,
            apply_gate=apply_gate,
            limit=args.limit,
        )
        results.append(res)

    table = format_markdown_table(results)
    print("\n" + table + "\n")
    Path(args.output).write_text(table + "\n", encoding="utf-8")

    # Enforce CI gate on the full production configuration
    prod = results[-1]
    if args.ci_gate:
        min_faith = settings.eval_min_faithfulness
        min_abstain = settings.eval_min_abstention_precision
        failed = []
        if prod.faithfulness < min_faith:
            failed.append(f"Faithfulness {prod.faithfulness:.3f} < {min_faith:.2f}")
        if prod.abstention_precision < min_abstain:
            failed.append(f"Abstention Precision {prod.abstention_precision:.3f} < {min_abstain:.2f}")
        if failed:
            print("CI QUALITY GATE FAILED: " + "; ".join(failed), file=sys.stderr)
            return 1
        print(
            f"CI QUALITY GATE PASSED: Faithfulness={prod.faithfulness:.3f} (>= {min_faith:.2f}), "
            f"Abstention Precision={prod.abstention_precision:.3f} (>= {min_abstain:.2f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
