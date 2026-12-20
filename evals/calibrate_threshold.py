"""Threshold calibration sweep for BAAI/bge-reranker-base abstention gate.

Evaluates thresholds from 0.15 to 0.65 on `evals/benchmark_dataset.json` and prints
a Markdown trade-off table (Answerable Recall, Abstention Precision, F1) to paste
into `ARCHITECTURE.md`.

Usage:
    python -m evals.calibrate_threshold --dataset evals/benchmark_dataset.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

from backend.config import get_settings
from backend.pipeline import HybridRAGPipeline


def sweep_thresholds(
    scored_items: List[Tuple[bool, float]],
    thresholds: List[float],
) -> str:
    """Compute Recall / Abstention Precision / F1 across candidate thresholds."""
    lines = [
        "| Threshold | Answerable Recall | Abstention Precision | Harmonic F1 |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for th in thresholds:
        ans_total = sum(1 for is_ans, _ in scored_items if is_ans)
        ans_kept = sum(1 for is_ans, s in scored_items if is_ans and s >= th)
        unans_total = sum(1 for is_ans, _ in scored_items if not is_ans)
        unans_blocked = sum(1 for is_ans, s in scored_items if not is_ans and s < th)

        recall = ans_kept / ans_total if ans_total else 1.0
        abstain_prec = unans_blocked / unans_total if unans_total else 1.0
        f1 = (2 * recall * abstain_prec / (recall + abstain_prec)) if (recall + abstain_prec) else 0.0
        marker = " ← default" if abs(th - 0.35) < 1e-6 else ""
        lines.append(
            f"| `{th:.2f}`{marker} | {recall:.3f} | {abstain_prec:.3f} | {f1:.3f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate cross-encoder abstention threshold.")
    parser.add_argument("--dataset", default="evals/benchmark_dataset.json")
    parser.add_argument("--output", default="evals/threshold_calibration.md")
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    pipeline = HybridRAGPipeline(settings=get_settings())

    scored: List[Tuple[bool, float]] = []
    for row in dataset:
        candidates, _ = pipeline.retriever.search(queries=[row["question"]], mode="hybrid")
        rr = pipeline.reranker.rerank(row["question"], candidates, apply_gate=False)
        scored.append((bool(row.get("answerable", True)), float(rr.top_score or 0.0)))

    thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    table = sweep_thresholds(scored, thresholds)
    print("\n" + table + "\n")
    Path(args.output).write_text(table + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
