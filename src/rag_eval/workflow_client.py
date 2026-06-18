from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import requests

from .config import ChainConfig
from .dataset import EvalCase
from .parsing import ContextItem, coerce_contexts, first_path


@dataclass
class WorkflowResult:
    chain: str
    case_id: str
    question: str
    reference_answer: str
    reference_doc_ids: list[str]
    reference_contexts: list[str]
    tags: list[str]
    metadata: dict[str, Any]
    status_code: int | None
    ok: bool
    latency_seconds: float
    answer: str
    contexts: list[ContextItem]
    retrieved_doc_ids: list[str]
    error: str | None
    raw_response: Any | None

    def to_json_record(self) -> dict[str, Any]:
        return {
            "chain": self.chain,
            "case_id": self.case_id,
            "question": self.question,
            "reference_answer": self.reference_answer,
            "reference_doc_ids": self.reference_doc_ids,
            "reference_contexts": self.reference_contexts,
            "tags": self.tags,
            "metadata": self.metadata,
            "status_code": self.status_code,
            "ok": self.ok,
            "latency_seconds": self.latency_seconds,
            "answer": self.answer,
            "contexts": [ctx.to_dict() for ctx in self.contexts],
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "error": self.error,
            "raw_response": self.raw_response,
        }


class WorkflowClient:
    def __init__(self, chain: ChainConfig, timeout_seconds: int):
        if chain.provider != "http_workflow":
            raise ValueError(f"Unsupported workflow provider: {chain.provider}")
        self.chain = chain
        self.timeout_seconds = timeout_seconds
        self.api_key = os.getenv(chain.api_key_env)
        if not self.api_key:
            raise ValueError(f"Missing environment variable: {chain.api_key_env}")

    def run(self, case: EvalCase) -> WorkflowResult:
        payload = {
            "inputs": _render_value(self.chain.inputs, case),
            "response_mode": self.chain.response_mode,
            "user": self.chain.user,
        }
        payload["inputs"][self.chain.question_input_key] = case.question

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        start = time.perf_counter()
        status_code: int | None = None
        raw: Any | None = None
        error: str | None = None
        ok = False
        answer = ""
        contexts: list[ContextItem] = []
        retrieved_doc_ids: list[str] = []

        try:
            response = requests.post(
                self.chain.endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
            status_code = response.status_code
            raw = _parse_response(response)
            ok = 200 <= response.status_code < 300
            if ok:
                answer_value = first_path(raw, self.chain.answer_paths)
                answer = "" if answer_value is None else str(answer_value)
                context_value = first_path(raw, self.chain.contexts_paths)
                contexts = coerce_contexts(
                    context_value,
                    self.chain.context_text_paths,
                    self.chain.context_doc_id_paths,
                )
                retrieved_doc_ids = _as_text_list(first_path(raw, self.chain.retrieved_doc_ids_paths))
                if not retrieved_doc_ids:
                    retrieved_doc_ids = [ctx.doc_id for ctx in contexts if ctx.doc_id]
                _attach_doc_ids(contexts, retrieved_doc_ids)
            else:
                error = response.text[:2000]
        except requests.RequestException as exc:
            error = repr(exc)

        latency = time.perf_counter() - start
        return WorkflowResult(
            chain=self.chain.name,
            case_id=case.case_id,
            question=case.question,
            reference_answer=case.reference_answer,
            reference_doc_ids=case.reference_doc_ids,
            reference_contexts=case.reference_contexts,
            tags=case.tags,
            metadata=case.metadata,
            status_code=status_code,
            ok=ok,
            latency_seconds=latency,
            answer=answer,
            contexts=contexts,
            retrieved_doc_ids=retrieved_doc_ids,
            error=error,
            raw_response=raw,
        )


def _render_value(value: Any, case: EvalCase) -> Any:
    if isinstance(value, str):
        return (
            value.replace("{question}", case.question)
            .replace("{case_id}", case.case_id)
            .replace("{reference_answer}", case.reference_answer)
        )
    if isinstance(value, list):
        return [_render_value(item, case) for item in value]
    if isinstance(value, dict):
        return {key: _render_value(item, case) for key, item in value.items()}
    return value


def _parse_response(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return {"text": response.text}


def _as_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        values = value
    else:
        values = [value]
    result: list[str] = []
    for item in values:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            result.append(text)
    return result


def _attach_doc_ids(contexts: list[ContextItem], doc_ids: list[str]) -> None:
    for context, doc_id in zip(contexts, doc_ids):
        if not context.doc_id:
            context.doc_id = doc_id
