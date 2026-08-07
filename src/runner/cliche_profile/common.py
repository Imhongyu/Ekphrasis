"""Common helpers for cliché profile runners."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from prompts.task_normalization import normalized_task_type_and_concept
from src.clients.llm_gateway import LLMGateway


def parse_json_from_llm(text: str) -> dict[str, Any]:
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder(strict=False)
        obj, _ = decoder.raw_decode(raw)
        if not isinstance(obj, dict):
            raise
        return obj


def chat_json(gateway: LLMGateway, model_cfg: dict[str, Any], prompt: dict[str, str]) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"]},
    ]
    resp = gateway.chat(model_config=model_cfg, messages=messages)
    text = gateway.extract_text(model_config=model_cfg, response=resp)
    return parse_json_from_llm(text)


def load_chat_model(models_config_path: Path, model_name: str) -> dict[str, Any]:
    with models_config_path.open("r", encoding="utf-8") as f:
        models = list((yaml.safe_load(f) or {}).get("models") or [])
    model = next((m for m in models if (m.get("name") or m.get("model_id")) == model_name), None)
    if not model:
        raise ValueError(f"Model not found: {model_name}")
    gateway = LLMGateway()
    if not gateway.supports_model(model):
        raise ValueError(f"No runtime for model: {model_name}")
    return model


def load_task_brief(task: dict[str, Any]) -> tuple[str, str]:
    task_type, concept = normalized_task_type_and_concept(task)
    return task_type, concept


def slug_text(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "atom"


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
