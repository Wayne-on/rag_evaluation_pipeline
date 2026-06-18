from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class ContextItem:
    text: str
    doc_id: str | None = None
    raw: Any | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def first_path(data: Any, paths: list[str]) -> Any:
    for path in paths:
        value = read_path(data, path)
        if value is not None:
            return value
    return None


def read_path(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if current is None:
            return None
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit():
            index = int(part)
            if index >= len(current):
                return None
            current = current[index]
        else:
            return None
    return current


def coerce_contexts(
    value: Any,
    text_paths: list[str],
    doc_id_paths: list[str],
) -> list[ContextItem]:
    items = _as_items(value)
    contexts: list[ContextItem] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, str):
            text = item.strip()
            if text:
                contexts.append(ContextItem(text=text, raw=item))
            continue

        if isinstance(item, dict):
            text = first_path(item, text_paths) if text_paths else None
            if text is None:
                text = _fallback_text(item)
            doc_id = first_path(item, doc_id_paths) if doc_id_paths else None
            contexts.append(
                ContextItem(
                    text=str(text).strip(),
                    doc_id=str(doc_id).strip() if doc_id not in (None, "") else None,
                    raw=item,
                )
            )
            continue

        contexts.append(ContextItem(text=str(item), raw=item))

    return [ctx for ctx in contexts if ctx.text]


def _as_items(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        parsed = _try_json(value)
        if parsed is not None and parsed is not value:
            return _as_items(parsed)
        return [value]
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("contexts", "retriever_resources", "source_documents", "documents", "items"):
            nested = value.get(key)
            if isinstance(nested, list):
                return nested
        return [value]
    return [value]


def _try_json(value: str) -> Any:
    stripped = value.strip()
    if not stripped or stripped[0] not in "[{":
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def _fallback_text(item: dict[str, Any]) -> str:
    for key in ("content", "text", "answer", "page_content"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return json.dumps(item, ensure_ascii=False)

