from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExecutionConfig:
    max_cases: int | None = None
    sleep_seconds: float = 0.0
    request_timeout_seconds: int = 60


@dataclass
class MetricsConfig:
    top_k_values: list[int] = field(default_factory=lambda: [1, 3, 5, 10])
    run_ragas: bool = False
    run_judge: bool = False
    baseline_chain: str | None = None
    candidate_chain: str | None = None


@dataclass
class JudgeConfig:
    endpoint: str
    api_key_env: str
    provider: str = "http_workflow"
    user: str = "rag-eval-judge"
    response_mode: str = "blocking"
    prompt_input_key: str = "prompt"
    input_text_key: str = "input_text"
    answer_paths: list[str] = field(default_factory=lambda: ["data.outputs.ans", "data.outputs.answer", "answer"])
    timeout_seconds: int = 120
    sleep_seconds: float = 0.2


@dataclass
class ChainConfig:
    name: str
    endpoint: str
    api_key_env: str
    user: str
    provider: str = "http_workflow"
    response_mode: str = "blocking"
    question_input_key: str = "USER_INPUT"
    inputs: dict[str, Any] = field(default_factory=dict)
    answer_paths: list[str] = field(default_factory=list)
    contexts_paths: list[str] = field(default_factory=list)
    retrieved_doc_ids_paths: list[str] = field(default_factory=list)
    context_text_paths: list[str] = field(default_factory=list)
    context_doc_id_paths: list[str] = field(default_factory=list)


@dataclass
class EvalConfig:
    dataset_path: Path
    output_dir: Path
    execution: ExecutionConfig
    metrics: MetricsConfig
    chains: list[ChainConfig]
    judge: JudgeConfig | None = None


def load_config(path: str | Path) -> EvalConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    root = config_path.parent.parent
    execution = ExecutionConfig(**(raw.get("execution") or {}))
    metrics = MetricsConfig(**(raw.get("metrics") or {}))
    chains = [ChainConfig(**item) for item in raw.get("chains", [])]
    judge_raw = raw.get("judge")
    judge = JudgeConfig(**judge_raw) if judge_raw else None

    return EvalConfig(
        dataset_path=_resolve_path(root, raw["dataset_path"]),
        output_dir=_resolve_path(root, raw["output_dir"]),
        execution=execution,
        metrics=metrics,
        chains=chains,
        judge=judge,
    )


def _resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path
