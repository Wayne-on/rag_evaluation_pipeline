from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def run_ragas(records: list[dict[str, Any]], output_dir: str | Path) -> list[Path]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except Exception as exc:  # pragma: no cover - depends on optional deps
        raise RuntimeError(
            "RAGas dependencies are not ready. Install requirements.txt and configure evaluator LLM env vars."
        ) from exc

    output_path = Path(output_dir)
    written: list[Path] = []
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    for chain in sorted({record["chain"] for record in records}):
        chain_records = [record for record in records if record["chain"] == chain and record.get("ok")]
        rows = [_to_ragas_row(record) for record in chain_records]
        rows = [row for row in rows if row["answer"] and row["contexts"]]
        if not rows:
            continue

        dataset = Dataset.from_list(rows)
        result = evaluate(dataset, metrics=metrics, raise_exceptions=False)
        df = result.to_pandas() if hasattr(result, "to_pandas") else pd.DataFrame(result)
        path = output_path / f"ragas_{chain}.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        written.append(path)

    return written


def _to_ragas_row(record: dict[str, Any]) -> dict[str, Any]:
    contexts = [
        context.get("text", "")
        for context in record.get("contexts", [])
        if isinstance(context, dict) and context.get("text")
    ]
    reference = record.get("reference_answer") or ""
    reference_contexts = record.get("reference_contexts") or []
    return {
        "question": record.get("question") or "",
        "answer": record.get("answer") or "",
        "contexts": contexts,
        "ground_truth": reference,
        "user_input": record.get("question") or "",
        "response": record.get("answer") or "",
        "retrieved_contexts": contexts,
        "reference": reference,
        "reference_contexts": reference_contexts,
    }
