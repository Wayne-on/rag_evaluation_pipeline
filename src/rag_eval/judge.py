from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import JudgeConfig
from .parsing import first_path


JUDGE_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "context_precision",
    "context_recall",
]


JUDGE_PROMPT = """你是一个严谨的 RAG 评估器。请基于给定的用户问题、RAG 回答、检索上下文、标准答案/参考上下文，评估 RAG 效果。

请只输出一个 JSON 对象，不要输出 Markdown，不要输出额外解释。JSON 结构必须如下：
{
  "faithfulness": {"score": 0.0, "reason": "回答是否被检索上下文支持，是否存在未被上下文支持的幻觉"},
  "answer_relevancy": {"score": 0.0, "reason": "回答是否正面回应用户问题"},
  "answer_correctness": {"score": 0.0, "reason": "回答是否覆盖标准答案的核心结论、关键数字、关键条件；额外信息是否影响正确性"},
  "context_precision": {"score": 0.0, "reason": "检索上下文中与问题/答案相关的信息比例是否高，噪音是否少"},
  "context_recall": {"score": 0.0, "reason": "检索上下文是否覆盖标准答案所需的关键信息"}
}

评分规则：
- score 必须是 0 到 1 之间的小数。
- 1 表示完全满足，0 表示完全不满足。
- 如果检索上下文为空，faithfulness、context_precision、context_recall 都应接近 0。
- faithfulness 只看回答是否被检索上下文支持，不因标准答案不同而直接扣分。
- answer_relevancy 只看回答是否回答了用户问题。
- answer_correctness 必须对比 rag_answer 和 reference_answer，重点检查核心结论、关键数字、时间、条件、例外是否正确。
- answer_correctness 评分建议：
  - 0.9-1.0：核心结论、关键数字、关键条件全部正确，表达可以不同。
  - 0.75-0.89：核心答案正确，只缺少少量非关键细节，或有轻微冗余信息但不误导。
  - 0.6-0.74：关键内容基本正确，但存在部分干扰信息、非关键遗漏、表述不够精确；只要核心数字/结论正确，不应低于 0.6。
  - 0.4-0.59：命中部分关键点，但遗漏重要条件，或混入可能误导用户的重要无关信息。
  - 0.1-0.39：只有少量相关内容，核心答案大多缺失或关键数字/条件错误。
  - 0：答非所问，或核心结论/关键数字完全错误。
- 额外补充信息不等于错误。只有当额外信息与标准答案冲突、改变适用条件、或会误导用户时，才明显扣分。
- context_precision 关注检索内容是否精准，错误/无关上下文越多分数越低。
- context_recall 关注检索内容是否覆盖 reference_answer 或 reference_contexts 中的关键信息。
- 如果信息不足，请给保守分数，并在 reason 中说明。
"""


@dataclass
class JudgeClient:
    config: JudgeConfig

    def __post_init__(self) -> None:
        if self.config.provider != "http_workflow":
            raise ValueError(f"Unsupported judge provider: {self.config.provider}")
        self.api_key = os.getenv(self.config.api_key_env)
        if not self.api_key:
            raise ValueError(f"Missing environment variable: {self.config.api_key_env}")

    def score_record(self, record: dict[str, Any]) -> dict[str, Any]:
        input_text = _build_input_text(record)
        payload = {
            "inputs": {
                self.config.prompt_input_key: JUDGE_PROMPT,
                self.config.input_text_key: input_text,
            },
            "response_mode": self.config.response_mode,
            "user": self.config.user,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        start = time.perf_counter()
        status_code: int | None = None
        raw_response: Any | None = None
        judge_text = ""
        parsed: dict[str, Any] | None = None
        error: str | None = None

        try:
            response = requests.post(
                self.config.endpoint,
                headers=headers,
                json=payload,
                timeout=self.config.timeout_seconds,
            )
            status_code = response.status_code
            raw_response = _parse_response(response)
            if 200 <= response.status_code < 300:
                value = first_path(raw_response, self.config.answer_paths)
                judge_text = "" if value is None else str(value)
                parsed = _parse_json_object(judge_text)
                if parsed is None:
                    error = "Judge output is not valid JSON."
            else:
                error = response.text[:2000]
        except requests.RequestException as exc:
            error = repr(exc)

        return _score_row(
            record=record,
            status_code=status_code,
            latency_seconds=time.perf_counter() - start,
            judge_text=judge_text,
            parsed=parsed,
            error=error,
            raw_response=raw_response,
        )


def run_judge(
    records: list[dict[str, Any]],
    config: JudgeConfig,
    output_dir: str | Path,
    baseline_chain: str | None = None,
    candidate_chain: str | None = None,
) -> list[Path]:
    client = JudgeClient(config)
    output_path = Path(output_dir)
    rows: list[dict[str, Any]] = []

    ok_records = [record for record in records if record.get("ok")]
    for index, record in enumerate(ok_records, start=1):
        print(f"[judge:{config.provider}] {index}/{len(ok_records)} {record.get('chain')} {record.get('case_id')}")
        rows.append(client.score_record(record))
        if config.sleep_seconds:
            time.sleep(config.sleep_seconds)

    detail_df = pd.DataFrame(rows)
    detail_path = output_path / "judge_scores.csv"
    detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")

    summary_path = output_path / "judge_summary.csv"
    summary_df = _build_summary(detail_df)
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    written = [detail_path, summary_path]
    if baseline_chain and candidate_chain:
        comparison_path = output_path / "judge_comparison.csv"
        comparison_df = _build_metric_comparison(detail_df, baseline_chain, candidate_chain)
        comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig")
        written.append(comparison_path)

        case_path = output_path / "judge_case_comparison.csv"
        case_df = _build_case_comparison(detail_df, baseline_chain, candidate_chain)
        case_df.to_csv(case_path, index=False, encoding="utf-8-sig")
        written.append(case_path)

    accuracy_path = output_path / "answer_accuracy_by_threshold.csv"
    accuracy_df = _build_accuracy_by_threshold(detail_df)
    accuracy_df.to_csv(accuracy_path, index=False, encoding="utf-8-sig")
    written.append(accuracy_path)

    return written


def _build_input_text(record: dict[str, Any]) -> str:
    contexts = [
        item.get("text", "")
        for item in record.get("contexts", [])
        if isinstance(item, dict) and item.get("text")
    ]
    payload = {
        "case_id": record.get("case_id"),
        "chain": record.get("chain"),
        "question": record.get("question"),
        "rag_answer": record.get("answer"),
        "retrieved_contexts": contexts,
        "retrieved_doc_ids": record.get("retrieved_doc_ids") or [],
        "reference_answer": record.get("reference_answer") or "",
        "reference_doc_ids": record.get("reference_doc_ids") or [],
        "reference_contexts": record.get("reference_contexts") or [],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _score_row(
    record: dict[str, Any],
    status_code: int | None,
    latency_seconds: float,
    judge_text: str,
    parsed: dict[str, Any] | None,
    error: str | None,
    raw_response: Any | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "chain": record.get("chain"),
        "case_id": record.get("case_id"),
        "question": record.get("question"),
        "status_code": status_code,
        "ok": error is None and parsed is not None,
        "latency_seconds": latency_seconds,
        "error": error,
        "judge_text": judge_text,
        "raw_response": json.dumps(raw_response, ensure_ascii=False) if raw_response is not None else "",
    }

    for metric in JUDGE_METRICS:
        score, reason = _metric_value(parsed, metric)
        row[metric] = score
        row[f"{metric}_reason"] = reason
    return row


def _metric_value(parsed: dict[str, Any] | None, metric: str) -> tuple[float | None, str]:
    if not parsed:
        return None, ""
    value = parsed.get(metric)
    if isinstance(value, dict):
        return _coerce_score(value.get("score")), str(value.get("reason") or "")
    return _coerce_score(value), ""


def _coerce_score(value: Any) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, score))


def _build_summary(detail_df: pd.DataFrame) -> pd.DataFrame:
    if detail_df.empty:
        return pd.DataFrame()
    cols = JUDGE_METRICS + ["latency_seconds", "ok"]
    summary = detail_df.groupby("chain", dropna=False)[cols].mean(numeric_only=True).reset_index()
    accuracy = (
        detail_df.assign(answer_accuracy_at_0_8=detail_df["answer_correctness"] >= 0.8)
        .groupby("chain", dropna=False)["answer_accuracy_at_0_8"]
        .mean()
        .reset_index()
    )
    return summary.merge(accuracy, on="chain", how="left")


def _build_accuracy_by_threshold(detail_df: pd.DataFrame) -> pd.DataFrame:
    if detail_df.empty or "answer_correctness" not in detail_df:
        return pd.DataFrame()
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    rows: list[dict[str, Any]] = []
    for chain, group in detail_df.groupby("chain", dropna=False):
        row: dict[str, Any] = {
            "chain": chain,
            "cases": len(group),
            "mean_answer_correctness": group["answer_correctness"].mean(),
        }
        for threshold in thresholds:
            hits = group["answer_correctness"] >= threshold
            label = f"{threshold:.1f}"
            row[f"accuracy@{label}"] = hits.mean()
            row[f"correct_count@{label}"] = int(hits.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _build_metric_comparison(
    detail_df: pd.DataFrame,
    baseline_chain: str,
    candidate_chain: str,
) -> pd.DataFrame:
    if detail_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for metric in JUDGE_METRICS:
        pivot = detail_df.pivot_table(index="case_id", columns="chain", values=metric, aggfunc="first")
        if baseline_chain not in pivot or candidate_chain not in pivot:
            continue
        delta = pivot[candidate_chain] - pivot[baseline_chain]
        rows.append(
            {
                "metric": metric,
                "baseline_chain": baseline_chain,
                "candidate_chain": candidate_chain,
                "baseline_mean": pivot[baseline_chain].mean(),
                "candidate_mean": pivot[candidate_chain].mean(),
                "delta_candidate_minus_baseline": delta.mean(),
                "candidate_better_cases": int((delta > 0).sum()),
                "candidate_worse_cases": int((delta < 0).sum()),
                "candidate_equal_cases": int((delta == 0).sum()),
            }
        )
    acc_pivot = detail_df.assign(answer_accuracy_at_0_8=detail_df["answer_correctness"] >= 0.8).pivot_table(
        index="case_id",
        columns="chain",
        values="answer_accuracy_at_0_8",
        aggfunc="first",
    )
    if baseline_chain in acc_pivot and candidate_chain in acc_pivot:
        base = acc_pivot[baseline_chain].astype(float)
        cand = acc_pivot[candidate_chain].astype(float)
        delta = cand - base
        rows.append(
            {
                "metric": "answer_accuracy_at_0_8",
                "baseline_chain": baseline_chain,
                "candidate_chain": candidate_chain,
                "baseline_mean": base.mean(),
                "candidate_mean": cand.mean(),
                "delta_candidate_minus_baseline": delta.mean(),
                "candidate_better_cases": int((delta > 0).sum()),
                "candidate_worse_cases": int((delta < 0).sum()),
                "candidate_equal_cases": int((delta == 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def _build_case_comparison(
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
        row: dict[str, Any] = {
            "case_id": case_id,
            "question": cand_row["question"],
            "baseline_chain": baseline_chain,
            "candidate_chain": candidate_chain,
        }
        total_delta = 0.0
        for metric in JUDGE_METRICS:
            delta = cand_row[metric] - base_row[metric]
            row[f"baseline_{metric}"] = base_row[metric]
            row[f"candidate_{metric}"] = cand_row[metric]
            row[f"delta_{metric}"] = delta
            total_delta += delta
        row["baseline_answer_accuracy_at_0_8"] = bool(base_row["answer_correctness"] >= 0.8)
        row["candidate_answer_accuracy_at_0_8"] = bool(cand_row["answer_correctness"] >= 0.8)
        row["delta_answer_accuracy_at_0_8"] = (
            int(row["candidate_answer_accuracy_at_0_8"]) - int(row["baseline_answer_accuracy_at_0_8"])
        )
        row["mean_delta"] = total_delta / len(JUDGE_METRICS)
        row["outcome"] = "better" if row["mean_delta"] > 0 else "worse" if row["mean_delta"] < 0 else "equal"
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["mean_delta", "case_id"], ascending=[False, True])


def _parse_response(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return {"text": response.text}


def _parse_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.S)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
