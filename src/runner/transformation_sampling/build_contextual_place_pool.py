from __future__ import annotations

import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml
from tqdm import tqdm

from src.clients.llm_gateway import LLMGateway


GENERIC_SCENES = {
    "area",
    "campus",
    "corridor",
    "field",
    "garden",
    "hall",
    "interior",
    "outdoor",
    "outdoors",
    "place",
    "public",
    "room",
    "scene",
    "space",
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


def _parse_places365_line(line: str) -> Dict[str, str] | None:
    line = line.strip()
    if not line:
        return None
    m = re.match(r"^(/.+?)\s+(\d+)$", line)
    if not m:
        return None
    raw_path = m.group(1)
    idx = m.group(2)
    # /a/airplane_cabin -> airplane_cabin
    parts = [p for p in raw_path.split("/") if p]
    if len(parts) < 2:
        return None
    scene = "/".join(parts[1:])
    return {
        "place_id": f"ctx_place_{int(idx) + 1:03d}",
        "source_index": idx,
        "raw_path": raw_path,
        "scene_token": scene.replace("/", "_"),
    }


def _canonical_scene_key(scene_token: str) -> str:
    s = scene_token.lower()
    s = s.replace("/indoor", "").replace("/outdoor", "")
    s = s.replace("_indoor", "").replace("_outdoor", "")
    s = s.replace("_natural", "").replace("_urban", "")
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _heuristic_step1_filter(rows: List[Dict[str, str]]) -> tuple[List[Dict[str, str]], Dict[str, int]]:
    dedup: Dict[str, Dict[str, str]] = {}
    removed_duplicates = 0
    removed_generic = 0
    for r in rows:
        tok = r["scene_token"]
        canon = _canonical_scene_key(tok)
        if not canon:
            continue
        bits = set(canon.split("_"))
        if bits and bits.issubset(GENERIC_SCENES):
            removed_generic += 1
            continue
        # Keep the first one; variants become duplicates.
        if canon in dedup:
            removed_duplicates += 1
            continue
        rr = dict(r)
        rr["scene_canonical"] = canon
        dedup[canon] = rr
    kept = list(dedup.values())
    stats = {
        "removed_duplicates": removed_duplicates,
        "removed_generic": removed_generic,
        "kept_after_step1": len(kept),
    }
    return kept, stats


def _identity_batch_prompt(batch: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    sys = (
        "You classify place names into environment types for contextual transformation tasks. "
        "Return strict JSON only."
    )
    lines = [f"- place_id={r['place_id']}; scene={r['scene_token']}" for r in batch]
    user = """Classify each place into exactly one type:
- nature: mainly formed by natural processes; minimal human-built traces.
- build: mainly human-designed/built/modified environments.
- extreme: humans cannot naturally survive long-term or rarely directly access; unusual medium/scale/conditions.

Return:
{"results":[{"place_id":"...","place_type":"nature|build|extreme","reason":"<short>"}]}

Places:
""" + "\n".join(lines)
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def _screen_identity_batch(
    gateway: LLMGateway,
    model_cfg: Dict[str, Any],
    batch: Sequence[Dict[str, str]],
) -> Dict[str, Dict[str, str]]:
    msgs = _identity_batch_prompt(batch)
    for _ in range(3):
        try:
            resp = gateway.chat(model_config=model_cfg, messages=msgs)
            txt = gateway.extract_text(model_config=model_cfg, response=resp)
            obj = _parse_json(txt)
            out: Dict[str, Dict[str, str]] = {}
            for it in (obj.get("results") or []):
                pid = str(it.get("place_id") or "").strip()
                place_type = str(it.get("place_type") or "").strip().lower()
                reason = str(it.get("reason") or "").strip()
                if pid and place_type in {"nature", "build", "extreme"}:
                    out[pid] = {"place_type": place_type, "reason": reason}
            if out:
                return out
        except Exception:
            continue
    return {}


def run_build_contextual_place_pool(
    *,
    source_txt: Path,
    output_tsv: Path,
    report_json: Path,
    models_config_path: Path,
    label_model_name: str = "gpt-5.4-nano-openrouter",
    batch_size: int = 40,
    batch_workers: int = 4,
) -> None:
    lines = source_txt.read_text(encoding="utf-8").splitlines()
    parsed = [x for x in (_parse_places365_line(ln) for ln in lines) if x is not None]

    step1_rows, step1_stats = _heuristic_step1_filter(parsed)

    model_cfg = _load_model_cfg(models_config_path, label_model_name)
    gateway = LLMGateway()
    if not gateway.supports_model(model_cfg):
        raise ValueError(f"No runtime for model: {label_model_name}")

    batches = [step1_rows[i : i + max(1, batch_size)] for i in range(0, len(step1_rows), max(1, batch_size))]
    screened: Dict[str, Dict[str, str]] = {}
    workers = max(1, int(batch_workers))
    if workers <= 1:
        for b in tqdm(batches, desc="screen contextual place identity", unit="batch", leave=True):
            screened.update(_screen_identity_batch(gateway, model_cfg, b))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_screen_identity_batch, gateway, model_cfg, b) for b in batches]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"screen place identity ({workers} workers)", unit="batch", leave=True):
                screened.update(fut.result())

    final_rows: List[Dict[str, str]] = []
    for r in step1_rows:
        rs = screened.get(r["place_id"])
        if not rs:
            continue
        rr = {
            "place_id": r["place_id"],
            "scene_name": r["scene_token"],
            "place_type": rs["place_type"],
            "notes": rs["reason"],
        }
        final_rows.append(rr)

    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    with output_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            delimiter="\t",
            fieldnames=[
                "place_id",
                "scene_name",
                "place_type",
                "notes",
            ],
        )
        w.writeheader()
        w.writerows(final_rows)

    by_type: Dict[str, int] = {"nature": 0, "build": 0, "extreme": 0}
    for r in final_rows:
        t = r["place_type"]
        if t in by_type:
            by_type[t] += 1

    report = {
        "label_model": label_model_name,
        "input_total": len(parsed),
        **step1_stats,
        "screened_total": len(screened),
        "classified_total": len(final_rows),
        "by_place_type": by_type,
        "output_tsv": str(output_tsv),
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

