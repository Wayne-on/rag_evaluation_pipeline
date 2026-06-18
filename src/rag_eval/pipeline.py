from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from .config import load_config
from .dataset import load_eval_cases
from .judge import run_judge
from .ragas_runner import run_ragas
from .report import write_problem_cases, write_report
from .retrieval_metrics import build_case_comparison, build_retrieval_frames
from .workflow_client import WorkflowClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation.")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--dataset", help="Override dataset path.")
    parser.add_argument("--max-cases", type=int, help="Override max cases.")
    parser.add_argument("--run-ragas", action="store_true", help="Run RAGas scoring after workflow calls.")
    parser.add_argument("--run-judge", action="store_true", help="Run judge scoring after workflow calls.")
    parser.add_argument("--skip-workflows", action="store_true", help="Reuse outputs/raw_results.jsonl.")
    args = parser.parse_args()

    load_dotenv()
    config = load_config(args.config)
    if args.dataset:
        config.dataset_path = Path(args.dataset)
    if args.max_cases is not None:
        config.execution.max_cases = args.max_cases
    if args.run_ragas:
        config.metrics.run_ragas = True
    if args.run_judge:
        config.metrics.run_judge = True

    config.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = config.output_dir / "raw_results.jsonl"

    if args.skip_workflows:
        records = _read_jsonl(raw_path)
    else:
        records = _run_workflows(config)
        _write_jsonl(raw_path, records)

    parsed_path = config.output_dir / "parsed_results.csv"
    _write_parsed_csv(records, parsed_path)

    detail_df, summary_df, comparison_df = build_retrieval_frames(
        records,
        config.metrics.top_k_values,
        config.metrics.baseline_chain,
        config.metrics.candidate_chain,
    )
    _write_frame(detail_df, config.output_dir / "retrieval_detail.csv")
    _write_frame(summary_df, config.output_dir / "retrieval_summary.csv")
    _write_frame(comparison_df, config.output_dir / "retrieval_comparison.csv")
    if config.metrics.baseline_chain and config.metrics.candidate_chain:
        case_comparison_df = build_case_comparison(
            detail_df,
            config.metrics.baseline_chain,
            config.metrics.candidate_chain,
        )
        _write_frame(case_comparison_df, config.output_dir / "case_comparison.csv")

    ragas_paths: list[Path] = []
    if config.metrics.run_ragas:
        ragas_paths = run_ragas(records, config.output_dir)
    judge_paths: list[Path] = []
    if config.metrics.run_judge:
        if not config.judge:
            raise ValueError("Missing judge config.")
        judge_paths = run_judge(
            records,
            config.judge,
            config.output_dir,
            config.metrics.baseline_chain,
            config.metrics.candidate_chain,
        )

    problem_cases_path = write_problem_cases(
        config.output_dir,
        baseline_chain=config.metrics.baseline_chain,
        candidate_chain=config.metrics.candidate_chain,
    )
    report_path = write_report(
        config.output_dir,
        baseline_chain=config.metrics.baseline_chain,
        candidate_chain=config.metrics.candidate_chain,
        top_k_values=config.metrics.top_k_values,
    )

    print(json.dumps(
        {
            "raw_results": str(raw_path),
            "parsed_results": str(parsed_path),
            "retrieval_detail": str(config.output_dir / "retrieval_detail.csv"),
            "retrieval_summary": str(config.output_dir / "retrieval_summary.csv"),
            "retrieval_comparison": str(config.output_dir / "retrieval_comparison.csv"),
            "case_comparison": str(config.output_dir / "case_comparison.csv"),
            "ragas_outputs": [str(path) for path in ragas_paths],
            "judge_outputs": [str(path) for path in judge_paths],
            "problem_cases": str(problem_cases_path) if problem_cases_path else None,
            "report": str(report_path),
        },
        ensure_ascii=False,
        indent=2,
    ))


def _run_workflows(config: Any) -> list[dict[str, Any]]:
    cases = load_eval_cases(config.dataset_path, config.execution.max_cases)
    if not cases:
        raise ValueError(f"No enabled cases found in {config.dataset_path}")

    records: list[dict[str, Any]] = []
    for chain in config.chains:
        client = WorkflowClient(chain, config.execution.request_timeout_seconds)
        for index, case in enumerate(cases, start=1):
            print(f"[{chain.name}] {index}/{len(cases)} {case.case_id}")
            result = client.run(case)
            records.append(result.to_json_record())
            if config.execution.sleep_seconds:
                time.sleep(config.execution.sleep_seconds)
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Cannot reuse missing raw result file: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_parsed_csv(records: list[dict[str, Any]], path: Path) -> None:
    rows = []
    for record in records:
        rows.append(
            {
                "chain": record.get("chain"),
                "case_id": record.get("case_id"),
                "question": record.get("question"),
                "ok": record.get("ok"),
                "status_code": record.get("status_code"),
                "latency_seconds": record.get("latency_seconds"),
                "answer": record.get("answer"),
                "reference_answer": record.get("reference_answer"),
                "reference_doc_ids": "|".join(record.get("reference_doc_ids") or []),
                "reference_context_count": len(record.get("reference_contexts") or []),
                "retrieved_doc_ids": "|".join(record.get("retrieved_doc_ids") or []),
                "retrieved_context_count": len(record.get("contexts") or []),
                "error": record.get("error"),
            }
        )
    _write_frame(pd.DataFrame(rows), path)


def _write_frame(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
