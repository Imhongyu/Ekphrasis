from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import yaml

from src.clients.llm_gateway import LLMGateway


DIRECTION_MAP = {
    "decayed_degraded": "decayed_degraded",
    "geological_fossilized": "geological_fossilized",
    "technological_evolved": "technological_evolved",
}


def _load_model_cfg(models_config_path: Path, model_name: str) -> Dict[str, Any]:
    with models_config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    for m in data.get("models", []):
        if (m.get("name") or m.get("model_id")) == model_name:
            return dict(m)
    raise ValueError(f"Model not found in config/models.yaml: {model_name}")


def _parse_json(text: str) -> Dict[str, Any]:
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    return json.loads(raw)


def _build_prompt(per_direction: int) -> List[Dict[str, str]]:
    sys = (
        "You are building a temporal-state lexicon for visual transformation tasks. "
        "Return strict JSON only, no markdown."
    )
    user = f"""Generate temporal-state adjective tokens for 3 temporal transformation directions.

Requirements:
- Output exactly {per_direction} items for each direction:
  1) decayed_degraded: degradation, aging, erosion, ruin, corrosion, abandonment
  2) geological_fossilized: fossilization, petrification, mineralization, sedimentation, deep geological time
  3) technological_evolved: futuristic evolution, cybernetic upgrading, synthetic/biomechanical adaptation
- Every state_token MUST be an adjective or adjectival phrase that can directly modify an object.
- Good examples: "weathered", "rust-corroded", "fossilized", "petrified", "mineral-encrusted", "cyberized", "bio-mechanized".
- Bad examples: "sunken ship ribs", "layered sediment strata", "new roof shingles", "museum display", "deep-space artifact".
- Do NOT output standalone nouns, places, scenes, artifacts, or full clauses.
- Prefer vivid, imageable, concrete descriptors suitable for static image prompts.
- Avoid unsafe/violent-only wording, ideology/politics-heavy wording, and vague abstract words.
- Keep tokens concise (1-5 words), in English.
- Include a short Chinese gloss.

Use this JSON schema exactly:
{{
  "decayed_degraded": [{{"state_token":"...", "zh":"..."}}],
  "geological_fossilized": [{{"state_token":"...", "zh":"..."}}],
  "technological_evolved": [{{"state_token":"...", "zh":"..."}}]
}}
"""
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def run_build_temporal_state_pool(
    *,
    output_tsv: Path,
    report_json: Path,
    models_config_path: Path,
    label_model_name: str = "gpt-5.4-nano-openrouter",
    per_direction: int = 14,
) -> None:
    model_cfg = _load_model_cfg(models_config_path, label_model_name)
    gateway = LLMGateway()
    if not gateway.supports_model(model_cfg):
        raise ValueError(f"No runtime for model: {label_model_name}")

    messages = _build_prompt(per_direction)
    resp = gateway.chat(model_config=model_cfg, messages=messages)
    txt = gateway.extract_text(model_config=model_cfg, response=resp)
    parsed = _parse_json(txt)

    rows: List[Dict[str, str]] = []
    idx = 1
    for key, direction in DIRECTION_MAP.items():
        items = parsed.get(key) or []
        if not isinstance(items, list):
            items = []
        for it in items[:per_direction]:
            token = str((it or {}).get("state_token") or "").strip()
            zh = str((it or {}).get("zh") or "").strip()
            if not token:
                continue
            rows.append(
                {
                    "state_id": f"tmp_state_{idx:03d}",
                    "subtask": "temporal",
                    "temporal_direction": direction,
                    "state_token": token,
                    "state_zh": zh,
                    "notes": "",
                }
            )
            idx += 1

    if not rows:
        raise ValueError("LLM returned empty temporal state pool.")

    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    with output_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            delimiter="\t",
            fieldnames=["state_id", "subtask", "temporal_direction", "state_token", "state_zh", "notes"],
        )
        w.writeheader()
        w.writerows(rows)

    by_dir: Dict[str, int] = {}
    for d in DIRECTION_MAP.values():
        by_dir[d] = sum(1 for r in rows if r["temporal_direction"] == d)

    report = {
        "label_model": label_model_name,
        "requested_per_direction": per_direction,
        "generated_total": len(rows),
        "by_direction": by_dir,
        "output_tsv": str(output_tsv),
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

