from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_problem_cases(
    output_dir: str | Path,
    threshold: float = 0.8,
    baseline_chain: str | None = None,
    candidate_chain: str | None = None,
) -> Path | None:
    output_path = Path(output_dir)
    score_path = output_path / "judge_scores.csv"
    parsed_path = output_path / "parsed_results.csv"
    if not score_path.exists() or not parsed_path.exists():
        return None

    scores = pd.read_csv(score_path)
    parsed = pd.read_csv(parsed_path)
    if "answer_correctness" not in scores:
        return None

    answer_cols = ["case_id", "chain", "answer", "reference_answer", "retrieved_doc_ids"]
    merged = scores[
        ["case_id", "question", "chain", "answer_correctness", "answer_correctness_reason"]
    ].merge(parsed[answer_cols], on=["case_id", "chain"], how="left")

    chains = [chain for chain in [baseline_chain, candidate_chain] if chain]
    if len(chains) != 2:
        chains = list(merged["chain"].dropna().unique()[:2])

    if len(chains) == 2:
        problem_df = _paired_problem_cases(merged, chains[0], chains[1], threshold)
    else:
        problem_df = merged[merged["answer_correctness"] < threshold].copy()
        problem_df["category"] = "bad"

    path = output_path / "problem_cases.csv"
    problem_df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def write_report(
    output_dir: str | Path,
    baseline_chain: str | None = None,
    candidate_chain: str | None = None,
    top_k_values: list[int] | None = None,
) -> Path:
    output_path = Path(output_dir)
    lines: list[str] = [
        "# RAG Evaluation Report",
        "",
        "## Scope",
        "",
        f"- Baseline chain: `{baseline_chain or 'N/A'}`",
        f"- Candidate chain: `{candidate_chain or 'N/A'}`",
        f"- Retrieval top_k values: `{top_k_values or []}`",
        "",
    ]

    retrieval_summary = _read_csv(output_path / "retrieval_summary.csv")
    retrieval_comparison = _read_csv(output_path / "retrieval_comparison.csv")
    if retrieval_summary is not None:
        lines.extend(["## Retrieval Summary", ""])
        lines.extend(_markdown_table(retrieval_summary))
        lines.append("")
    if retrieval_comparison is not None and not retrieval_comparison.empty:
        lines.extend(["## Retrieval Comparison", ""])
        lines.extend(_markdown_table(retrieval_comparison))
        lines.append("")

    judge_summary = _read_csv(output_path / "judge_summary.csv")
    judge_comparison = _read_csv(output_path / "judge_comparison.csv")
    accuracy = _read_csv(output_path / "answer_accuracy_by_threshold.csv")
    if judge_summary is not None:
        lines.extend(["## Judge Summary", ""])
        lines.extend(_markdown_table(judge_summary))
        lines.append("")
    if judge_comparison is not None and not judge_comparison.empty:
        lines.extend(["## Judge Comparison", ""])
        lines.extend(_markdown_table(judge_comparison))
        lines.append("")
    if accuracy is not None:
        lines.extend(["## Answer Accuracy By Threshold", ""])
        lines.extend(_markdown_table(accuracy))
        lines.append("")

    lines.extend(
        [
            "## Output Files",
            "",
            "- `raw_results.jsonl`: raw workflow responses",
            "- `parsed_results.csv`: parsed answers, contexts, latency, and errors",
            "- `retrieval_detail.csv`: per-case retrieval metrics",
            "- `retrieval_summary.csv`: chain-level retrieval metrics",
            "- `retrieval_comparison.csv`: baseline vs candidate retrieval deltas",
            "- `case_comparison.csv`: per-case retrieval deltas",
            "- `judge_scores.csv`: per-case LLM judge scores, when enabled",
            "- `judge_summary.csv`: chain-level judge metrics, when enabled",
            "- `judge_comparison.csv`: baseline vs candidate judge deltas, when enabled",
            "- `judge_case_comparison.csv`: per-case judge deltas, when enabled",
            "- `problem_cases.csv`: cases below the answer correctness threshold, when judge is enabled",
            "",
        ]
    )

    path = output_path / "eval_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _paired_problem_cases(
    merged: pd.DataFrame,
    baseline_chain: str,
    candidate_chain: str,
    threshold: float,
) -> pd.DataFrame:
    base = merged[["case_id", "question", "reference_answer"]].drop_duplicates("case_id").set_index("case_id")
    wide = base.copy()
    for chain, prefix in [(baseline_chain, "baseline"), (candidate_chain, "candidate")]:
        chain_df = merged[merged["chain"] == chain].set_index("case_id")
        for col in ["answer_correctness", "answer_correctness_reason", "answer", "retrieved_doc_ids"]:
            wide[f"{prefix}_{col}"] = chain_df[col]

    wide = wide.reset_index()
    wide["baseline_bad"] = wide["baseline_answer_correctness"] < threshold
    wide["candidate_bad"] = wide["candidate_answer_correctness"] < threshold
    wide = wide[wide["baseline_bad"] | wide["candidate_bad"]].copy()
    wide["category"] = wide.apply(_problem_category, axis=1)
    cols = [
        "category",
        "case_id",
        "question",
        "reference_answer",
        "baseline_answer_correctness",
        "candidate_answer_correctness",
        "baseline_answer_correctness_reason",
        "candidate_answer_correctness_reason",
        "baseline_answer",
        "candidate_answer",
        "baseline_retrieved_doc_ids",
        "candidate_retrieved_doc_ids",
    ]
    return wide[cols].sort_values(["category", "case_id"])


def _problem_category(row: pd.Series) -> str:
    if bool(row["baseline_bad"]) and bool(row["candidate_bad"]):
        return "both_bad"
    if bool(row["baseline_bad"]):
        return "baseline_only_bad"
    return "candidate_only_bad"


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def _markdown_table(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return ["_No rows._"]
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda value: f"{value:.4f}" if pd.notna(value) else "")
    columns = [str(col) for col in display.columns]
    rows = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in display.iterrows():
        values = [_escape_markdown_cell(row[col]) for col in display.columns]
        rows.append("| " + " | ".join(values) + " |")
    return rows


def _escape_markdown_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("\n", " ").replace("\r", " ")
    return text.replace("|", "\\|")
