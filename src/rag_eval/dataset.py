from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EvalCase:
    case_id: str
    question: str
    reference_answer: str
    reference_doc_ids: list[str]
    reference_contexts: list[str]
    tags: list[str]
    metadata: dict[str, Any]


def load_eval_cases(path: str | Path, max_cases: int | None = None) -> list[EvalCase]:
    source_path = Path(path)
    if source_path.suffix.lower() in {".jsonl", ".json"}:
        return _load_jsonl_eval_cases(source_path, max_cases)

    rows: list[EvalCase] = []
    with source_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"case_id", "question"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

        for row in reader:
            if not _enabled(row.get("enabled", "true")):
                continue
            question = (row.get("question") or "").strip()
            if not question:
                continue
            rows.append(
                EvalCase(
                    case_id=(row.get("case_id") or f"case_{len(rows) + 1:04d}").strip(),
                    question=question,
                    reference_answer=(row.get("reference_answer") or "").strip(),
                    reference_doc_ids=_split_multi(row.get("reference_doc_ids") or ""),
                    reference_contexts=_split_multi(row.get("reference_contexts") or ""),
                    tags=_split_multi(row.get("tags") or ""),
                    metadata={},
                )
            )
            if max_cases and len(rows) >= max_cases:
                break
    return rows


def _load_jsonl_eval_cases(path: Path, max_cases: int | None) -> list[EvalCase]:
    rows: list[EvalCase] = []
    used_case_ids: set[str] = set()
    table_lines: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                table_lines.append(line.rstrip("\n"))
                continue

            case = _case_from_json_obj(obj, f"line_{line_no:04d}", used_case_ids)
            if case:
                rows.append(case)
                used_case_ids.add(case.case_id)
            if max_cases and len(rows) >= max_cases:
                return rows

    for case in _parse_tsv_cases(table_lines, used_case_ids):
        rows.append(case)
        used_case_ids.add(case.case_id)
        if max_cases and len(rows) >= max_cases:
            break
    return rows


def _case_from_json_obj(obj: dict[str, Any], fallback_id: str, used_case_ids: set[str]) -> EvalCase | None:
    if not _enabled(str(obj.get("enabled", "true"))):
        return None

    question = _first_text(obj, ["question", "query", "user_input"])
    if not question:
        return None

    reference_answer = _first_text(obj, ["ground_truth", "reference_answer", "answer", "reference"])
    reference_doc_ids = _json_values(obj.get("reference_doc_ids"))
    if not reference_doc_ids:
        reference_doc_ids = _json_values(obj.get("ref_title"))
    if not reference_doc_ids:
        reference_doc_ids = _json_values(obj.get("source_document"))

    reference_contexts = _json_values(obj.get("reference_contexts"))
    if not reference_contexts:
        reference_contexts = _json_values(obj.get("ref_contents"))

    raw_case_id = str(obj.get("case_id") or obj.get("question_id") or obj.get("id") or fallback_id)
    return EvalCase(
        case_id=_unique_case_id(raw_case_id, used_case_ids),
        question=question,
        reference_answer=reference_answer,
        reference_doc_ids=reference_doc_ids,
        reference_contexts=reference_contexts,
        tags=_json_values(obj.get("tags")),
        metadata=obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {},
    )


def _parse_tsv_cases(lines: list[str], used_case_ids: set[str]) -> list[EvalCase]:
    text = "\n".join(line for line in lines if line.strip())
    if not text.strip():
        return []

    cases: list[EvalCase] = []
    reader = csv.reader(text.splitlines(), delimiter="\t", quotechar='"')
    for index, row in enumerate(reader, start=1):
        if len(row) < 4:
            continue
        original_id = row[0].strip()
        question = row[1].strip()
        reference_answer = row[2].strip()
        source_document = row[3].strip()
        if not question:
            continue
        raw_case_id = f"tsv_{int(original_id):04d}" if original_id.isdigit() else f"tsv_{index:04d}"
        case_id = _unique_case_id(raw_case_id, used_case_ids)
        cases.append(
            EvalCase(
                case_id=case_id,
                question=question,
                reference_answer=reference_answer,
                reference_doc_ids=[source_document] if source_document else [],
                reference_contexts=[],
                tags=[],
                metadata={"original_id": original_id, "source_format": "tsv"},
            )
        )
        used_case_ids.add(case_id)
    return cases


def _enabled(value: str) -> bool:
    return value.strip().lower() not in {"0", "false", "no", "n", "否"}


def _split_multi(value: str) -> list[str]:
    parts = re.split(r"[|,，；;]+", value)
    return [part.strip() for part in parts if part.strip()]


def _first_text(obj: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _json_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return _split_multi(value) if "|" in value else [value.strip()] if value.strip() else []
    if isinstance(value, list):
        values: list[str] = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                values.append(text)
        return values
    text = str(value).strip()
    return [text] if text else []


def _unique_case_id(case_id: str, used_case_ids: set[str]) -> str:
    base = case_id.strip() or "case"
    if base not in used_case_ids:
        return base
    suffix = 2
    while f"{base}_{suffix}" in used_case_ids:
        suffix += 1
    return f"{base}_{suffix}"
