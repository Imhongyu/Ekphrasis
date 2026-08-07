"""
LLM-based extraction of idea and visual_description from generation raw_output.

Replaces regex splitting with structured JSON output from a configured model
(default: deepseek-v4-flash-openrouter).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Optional, Tuple

from src.clients.llm_gateway import LLMGateway
from src.utils.datetime_cn import now_iso_cn

EXTRACT_SYSTEM = (
    "You split creative benchmark outputs into two fields and return strict JSON only.\n"
    "Rules:\n"
    "- Copy wording faithfully from the source; do not invent scenes or rewrite stylistically.\n"
    "- If sections overlap, assign content to the most appropriate field without duplicating full paragraphs across both.\n"
    "- idea: only the core creative concept (typically a few sentences). Exclude scene-by-scene visual prose.\n"
    "- visual_description: only concrete visual/scene description (environment, composition, lighting, colors, objects).\n"
    "- If a field is missing in the source, use null.\n"
    "- Output must be a single JSON object with keys idea and visual_description only. No markdown fences."
)


def _extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output")
    return json.loads(text[start : end + 1])


def _normalize_fields(obj: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    idea = obj.get("idea")
    vd = obj.get("visual_description")
    if idea is not None:
        idea = str(idea).strip() or None
    if vd is not None:
        vd = str(vd).strip() or None
    return idea, vd


def extract_fields_llm(
    raw_output: str,
    gateway: LLMGateway,
    model_config: Dict[str, Any],
    *,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Call the LLM once (with retries) to obtain idea + visual_description.

    Returns a dict suitable for merging into an extracted JSON record, including
    extraction metadata keys.
    """
    raw_hash = hashlib.sha256((raw_output or "").encode("utf-8")).hexdigest()
    cfg = json.loads(json.dumps(model_config))
    params = dict(cfg.get("params") or {})
    params["max_tokens"] = max(int(params.get("max_tokens") or 4096), 8192)
    cfg["params"] = params

    user_body = (
        "## Raw model output\n\n"
        f"{raw_output}\n\n"
        "## Output format\n"
        'Return JSON only: {"idea": string or null, "visual_description": string or null}'
    )

    messages = [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": user_body},
    ]

    last_err: Optional[str] = None
    for attempt in range(max_retries):
        try:
            resp = gateway.chat(cfg, messages)
            text = gateway.extract_text(cfg, resp)
            obj = _extract_json_object(text)
            extra = set(obj.keys()) - {"idea", "visual_description"}
            if extra:
                raise ValueError(f"Unexpected JSON keys: {sorted(extra)}")
            idea, vd = _normalize_fields(obj)
            return {
                "idea": idea,
                "visual_description": vd,
                "extract_model": cfg.get("name", ""),
                "raw_output_sha256": raw_hash,
                "extracted_at": now_iso_cn(),
                "extract_attempts": attempt + 1,
                "extract_last_error": None,
            }
        except Exception as e:
            last_err = str(e)
            if attempt + 1 >= max_retries:
                break
            hint = (
                f"\n\nParse/validation failed ({last_err}). "
                "Reply with ONLY valid JSON: "
                '{"idea": "<string or null>", "visual_description": "<string or null>"}. '
                "No markdown fences."
            )
            messages = [
                {"role": "system", "content": EXTRACT_SYSTEM},
                {"role": "user", "content": user_body + hint},
            ]

    return {
        "idea": None,
        "visual_description": None,
        "extract_model": cfg.get("name", ""),
        "raw_output_sha256": raw_hash,
        "extracted_at": now_iso_cn(),
        "extract_attempts": max_retries,
        "extract_last_error": last_err,
    }
