"""English-only guards for experiment prompts and task inputs."""

from __future__ import annotations

import re
from typing import Any


HAN_RE = re.compile(r"[\u4e00-\u9fff]")
HAN_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")


def contains_han(value: Any) -> bool:
    """Return True if a value contains CJK Han characters."""
    return bool(HAN_RE.search(str(value or "")))


def sanitize_han_text(value: Any, *, replacement: str = "[Chinese text omitted]") -> str:
    """Replace CJK Han spans before model-generated text is shown to judges."""
    return HAN_SPAN_RE.sub(replacement, str(value or ""))


def find_han_paths(node: Any, *, prefix: str = "$", limit: int = 20) -> list[str]:
    """Return JSON-like paths whose string values contain Han characters."""
    out: list[str] = []

    def visit(value: Any, path: str) -> None:
        if len(out) >= limit:
            return
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, f"{path}.{key}")
        elif isinstance(value, list):
            for idx, child in enumerate(value):
                visit(child, f"{path}[{idx}]")
        elif isinstance(value, str) and contains_han(value):
            snippet = value.replace("\n", " ")[:120]
            out.append(f"{path}: {snippet}")

    visit(node, prefix)
    return out


def assert_no_han(value: Any, *, context: str) -> None:
    """Fail fast if experiment-facing content still contains Chinese text."""
    if isinstance(value, (dict, list)):
        hits = find_han_paths(value, limit=10)
        if hits:
            details = "\n".join(hits)
            raise ValueError(f"English-only check failed for {context}; found Han text:\n{details}")
        return
    if contains_han(value):
        snippet = str(value).replace("\n", " ")[:240]
        raise ValueError(f"English-only check failed for {context}; found Han text: {snippet}")
