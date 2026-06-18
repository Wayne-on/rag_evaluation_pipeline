from __future__ import annotations

from typing import Any

import pandas as pd


def build_retrieval_frames(
    records: list[dict[str, Any]],
    top_k_values: list[int],
    baseline_chain: str | None = None,
    candidate_chain: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    detail_rows = [_score_record(record, top_k_values) for record in records]
    detail_df = pd.DataFrame(detail_rows)
    if detail_df.empty:
        return detail_df, pd.DataFrame(), pd.DataFrame()

    metric_cols = [
        col
        for col in detail_df.columns
        if col.startswith(("hit@", "recall@", "precision@")) or col == "mrr"
    ]
    summary = (
        detail_df.groupby("chain", dropna=False)[
            metric_cols + ["latency_seconds", "retrieved_count", "ok"]
        ]
        .mean(numeric_only=True)
        .reset_index()
    )

    comparison = _build_comparison(detail_df, metric_cols, baseline_chain, candidate_chain)
    return detail_df, summary, comparison


def build_case_comparison(
    detail_df: pd.DataFrame,
    baseline_chain: str,
    candidate_chain: str,
) -> pd.DataFrame:
    if detail_df.empty:
        return pd.DataFrame()

    baseline = detail_df[detail_df["chain"] == baseline_chain].set_index("case_id")
    candidate = detail_df[detail_df["chain"] == candidate_chain].set_index("case_id")
    case_ids = baseline.index.intersection(candidate.index)
    rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        base_row = baseline.loc[case_id]
        cand_row = candidate.loc[case_id]
        delta_mrr = cand_row["mrr"] - base_row["mrr"]
        rows.append(
            {
                "case_id": case_id,
                "question": cand_row["question"],
                "baseline_chain": baseline_chain,
                "candidate_chain": candidate_chain,
                "baseline_first_hit_rank": base_row["first_hit_rank"],
                "candidate_first_hit_rank": cand_row["first_hit_rank"],
                "baseline_mrr": base_row["mrr"],
                "candidate_mrr": cand_row["mrr"],
                "delta_mrr": delta_mrr,
                "outcome": "better" if delta_mrr > 0 else "worse" if delta_mrr < 0 else "equal",
            }
        )
    return pd.DataFrame(rows).sort_values(["delta_mrr", "case_id"], ascending=[False, True])


def _score_record(record: dict[str, Any], top_k_values: list[int]) -> dict[str, Any]:
    refs = _normalize_ids(record.get("reference_doc_ids") or [])
    retrieved = _normalize_ids(record.get("retrieved_doc_ids") or [])
    row: dict[str, Any] = {
        "chain": record.get("chain"),
        "case_id": record.get("case_id"),
        "question": record.get("question"),
        "tags": "|".join(record.get("tags") or []),
        "ok": bool(record.get("ok")),
        "latency_seconds": record.get("latency_seconds"),
        "retrieved_count": len(retrieved),
        "reference_doc_count": len(refs),
        "has_reference_doc_ids": bool(refs),
        "first_hit_rank": _first_hit_rank(refs, retrieved),
    }

    for k in top_k_values:
        top = retrieved[:k]
        matches = set(refs).intersection(top)
        if not refs:
            row[f"hit@{k}"] = None
            row[f"recall@{k}"] = None
            row[f"precision@{k}"] = None
            continue
        row[f"hit@{k}"] = 1.0 if matches else 0.0
        row[f"recall@{k}"] = len(matches) / len(set(refs))
        row[f"precision@{k}"] = len(matches) / max(len(top), 1)

    rank = row["first_hit_rank"]
    row["mrr"] = None if not refs else 0.0 if rank is None else 1.0 / rank
    return row


def _normalize_ids(values: list[Any]) -> list[str]:
    normalized: list[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            normalized.append(text)
    return normalized


def _first_hit_rank(refs: list[str], retrieved: list[str]) -> int | None:
    ref_set = set(refs)
    for index, doc_id in enumerate(retrieved, start=1):
        if doc_id in ref_set:
            return index
    return None


def _build_comparison(
    detail_df: pd.DataFrame,
    metric_cols: list[str],
    baseline_chain: str | None,
    candidate_chain: str | None,
) -> pd.DataFrame:
    chains = list(detail_df["chain"].dropna().unique())
    if baseline_chain and candidate_chain:
        left, right = baseline_chain, candidate_chain
    elif len(chains) == 2:
        left, right = chains[0], chains[1]
    else:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for metric in metric_cols:
        pivot = detail_df.pivot_table(
            index="case_id",
            columns="chain",
            values=metric,
            aggfunc="first",
        )
        if left not in pivot or right not in pivot:
            continue
        delta = pivot[right] - pivot[left]
        rows.append(
            {
                "metric": metric,
                "baseline_chain": left,
                "candidate_chain": right,
                "baseline_mean": pivot[left].mean(),
                "candidate_mean": pivot[right].mean(),
                "delta_candidate_minus_baseline": delta.mean(),
                "candidate_better_cases": int((delta > 0).sum()),
                "candidate_worse_cases": int((delta < 0).sum()),
                "candidate_equal_cases": int((delta == 0).sum()),
            }
        )
    return pd.DataFrame(rows)
