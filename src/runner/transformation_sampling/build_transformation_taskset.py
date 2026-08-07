from __future__ import annotations

import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml
from openpyxl import Workbook

from src.clients.embeddings import embed_texts
from src.clients.llm_gateway import LLMGateway


DIFFICULTIES = ("near", "mid", "far")


def _read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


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


def _cosine_distance(v1: Sequence[float], v2: Sequence[float]) -> float:
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    n1 = max(float(np.linalg.norm(a)), 1e-12)
    n2 = max(float(np.linalg.norm(b)), 1e-12)
    return 1.0 - float(np.dot(a, b) / (n1 * n2))


def _embed_texts_batched(
    texts: Sequence[str],
    *,
    models_config_path: Path,
    model_name: str,
    batch_size: int,
) -> List[List[float]]:
    out: List[List[float]] = []
    for i in range(0, len(texts), max(1, batch_size)):
        chunk = list(texts[i : i + max(1, batch_size)])
        last_err: Optional[Exception] = None
        chunk_vecs: List[List[float]] = []
        for attempt in range(4):
            try:
                chunk_vecs = embed_texts(chunk, models_config_path=models_config_path, model_name=model_name)
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise last_err
        if len(chunk_vecs) != len(chunk):
            raise ValueError(f"Embedding size mismatch: got {len(chunk_vecs)} for {len(chunk)} texts")
        out.extend(chunk_vecs)
    return out


def _sample_for_target_categories(
    *,
    subtype: str,
    targets: List[Dict[str, str]],
    target_category_field: str,
    target_text_field: str,
    objects: List[Dict[str, str]],
    rng: random.Random,
    candidates_per_category: int,
) -> List[Dict[str, str]]:
    by_category: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for target in targets:
        category = str(target.get(target_category_field) or "").strip()
        text = str(target.get(target_text_field) or "").strip()
        if category and text:
            by_category[category].append(target)

    objects_by_category: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for obj in objects:
        category = str(obj.get("category") or obj.get("sampled_category") or "").strip()
        word = str(obj.get("word") or "").strip()
        if category and word:
            objects_by_category[category].append(obj)

    candidates: List[Dict[str, str]] = []
    used_pairs: set[tuple[str, str]] = set()

    for sample1_category in sorted(by_category.keys()):
        target_pool = list(by_category[sample1_category])
        for object_category in sorted(objects_by_category.keys()):
            object_pool = list(objects_by_category[object_category])
            cross_count = 0
            attempts = 0
            max_attempts = candidates_per_category * 400
            while cross_count < candidates_per_category and attempts < max_attempts:
                attempts += 1
                target = rng.choice(target_pool)
                obj = rng.choice(object_pool)
                sample1 = str(target.get(target_text_field) or "").strip()
                sample2 = str(obj.get("word") or "").strip()
                if not sample1 or not sample2:
                    continue
                pair_key = (sample1.lower(), sample2.lower())
                if pair_key in used_pairs:
                    continue
                used_pairs.add(pair_key)
                candidates.append(
                    {
                        "task_subtype": subtype,
                        "sample1": sample1,
                        "sample2": sample2,
                        "sample1_category": sample1_category,
                        "sample2_category": object_category,
                        "cross_category": f"{sample1_category}__x__{object_category}",
                    }
                )
                cross_count += 1
            if cross_count < candidates_per_category:
                raise ValueError(
                    f"Not enough candidates for {subtype} {sample1_category} × {object_category}: "
                    f"got {cross_count}, need {candidates_per_category}"
                )
    return candidates


def _assign_distances(
    candidates: List[Dict[str, str]],
    *,
    models_config_path: Path,
    embedding_model_name: str,
    embedding_batch_size: int,
) -> None:
    texts = sorted({c["sample1"] for c in candidates} | {c["sample2"] for c in candidates})
    vecs = _embed_texts_batched(
        texts,
        models_config_path=models_config_path,
        model_name=embedding_model_name,
        batch_size=embedding_batch_size,
    )
    vector_by_text = dict(zip(texts, vecs))
    for c in candidates:
        c["distance"] = _cosine_distance(vector_by_text[c["sample1"]], vector_by_text[c["sample2"]])


def _difficulty_definition(difficulty: str) -> str:
    definitions = {
        "near": "near: the modifier and object are common or reasonable in the real world; memory is enough.",
        "mid": "mid: the modifier and object are uncommon but imaginable; some reasoning is needed.",
        "far": "far: the modifier and object almost never co-occur in reality; the pair is strongly incongruent and requires real transfer of modifier properties.",
    }
    return definitions[difficulty]


def _llm_select_representative(
    *,
    gateway: LLMGateway,
    model_cfg: Dict[str, Any],
    subtype: str,
    difficulty: str,
    options: List[Dict[str, str]],
    per_difficulty: int,
) -> List[str]:
    sys = (
        "You select representative transformation benchmark items. "
        "Return strict JSON only, no markdown."
    )
    lines = []
    for i, row in enumerate(options, start=1):
        option_id = f"opt_{i:03d}"
        row["option_id"] = option_id
        lines.append(
            f"- option_id={option_id}; modifier={row['sample1']}; object={row['sample2']}; "
            f"modifier_category={row['sample1_category']}; object_category={row['sample2_category']}; "
            f"distance={float(row['distance']):.4f}"
        )
    user = f"""Difficulty is based on semantic distance between a modifier and a target object: how reasonable the combination is in the real world.

Modifier types:
- material: material or physical state (leather, bronze, velvet)
- temporal: temporal state adjective (rusted, futuristic, mildew-spotted)
- contextual: scene/context (forest, subway, outer space)

Target difficulty:
{_difficulty_definition(difficulty)}

Subtask: {subtype}

From the options below, select exactly {per_difficulty} items that best represent the target difficulty.
Prefer clear, visually interpretable, non-duplicate, and category-diverse choices.

Return JSON:
{{"selected_option_ids":["opt_001","opt_002"]}}

Options:
{chr(10).join(lines)}
"""
    for _ in range(3):
        try:
            resp = gateway.chat(model_config=model_cfg, messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}])
            txt = gateway.extract_text(model_config=model_cfg, response=resp)
            parsed = _parse_json(txt)
            ids = [str(x).strip() for x in parsed.get("selected_option_ids") or []]
            valid_ids = {row["option_id"] for row in options}
            selected = []
            for option_id in ids:
                if option_id in valid_ids and option_id not in selected:
                    selected.append(option_id)
            if len(selected) >= per_difficulty:
                return selected[:per_difficulty]
        except Exception:
            continue
    return []


def _fallback_select_balanced(
    options: List[Dict[str, str]],
    *,
    per_difficulty: int,
    used_pairs: set[tuple[str, str]],
    used_objects: Counter[str],
    used_sample1_categories: Counter[str],
    used_sample2_categories: Counter[str],
) -> List[Dict[str, str]]:
    picked: List[Dict[str, str]] = []
    remaining = list(options)
    while len(picked) < per_difficulty and remaining:
        remaining.sort(
            key=lambda r: (
                used_sample1_categories[r["sample1_category"]],
                used_sample2_categories[r["sample2_category"]],
                used_objects[r["sample2"]],
                abs(float(r["distance"]) - float(r.get("bucket_center", r["distance"]))),
            )
        )
        row = remaining.pop(0)
        key = (row["sample1"].lower(), row["sample2"].lower())
        if key in used_pairs:
            continue
        picked.append(row)
        used_pairs.add(key)
        used_objects[row["sample2"]] += 1
        used_sample1_categories[row["sample1_category"]] += 1
        used_sample2_categories[row["sample2_category"]] += 1
    return picked


def _select_by_quantile(
    candidates: List[Dict[str, str]],
    *,
    per_difficulty: int,
    rng: random.Random,
    gateway: LLMGateway,
    model_cfg: Dict[str, Any],
    llm_pool_size: int,
) -> tuple[List[Dict[str, str]], Dict[str, object]]:
    if len(candidates) < per_difficulty * len(DIFFICULTIES):
        raise ValueError(f"Not enough candidates: {len(candidates)}")
    ordered = sorted(candidates, key=lambda r: float(r["distance"]))
    n = len(ordered)
    buckets = {
        "near": ordered[: n // 3],
        "mid": ordered[n // 3 : (2 * n) // 3],
        "far": ordered[(2 * n) // 3 :],
    }
    selected: List[Dict[str, str]] = []
    report: Dict[str, object] = {
        "candidate_count": len(candidates),
        "distance_min": float(ordered[0]["distance"]),
        "distance_max": float(ordered[-1]["distance"]),
        "buckets": {},
    }
    used_pairs: set[tuple[str, str]] = set()
    used_objects: Counter[str] = Counter()
    used_sample1_categories: Counter[str] = Counter()
    used_sample2_categories: Counter[str] = Counter()

    for difficulty in DIFFICULTIES:
        bucket = list(buckets[difficulty])
        dists = [float(x["distance"]) for x in bucket]
        bucket_center = (min(dists) + max(dists)) / 2.0
        center_options = sorted(bucket, key=lambda r: abs(float(r["distance"]) - bucket_center))[: max(per_difficulty, llm_pool_size)]
        for row in center_options:
            row["bucket_center"] = bucket_center
        rng.shuffle(center_options)

        selected_ids = _llm_select_representative(
            gateway=gateway,
            model_cfg=model_cfg,
            subtype=str(candidates[0]["task_subtype"]),
            difficulty=difficulty,
            options=center_options,
            per_difficulty=per_difficulty,
        )
        by_option_id = {row.get("option_id", ""): row for row in center_options}
        picked = []
        for option_id in selected_ids:
            row = by_option_id.get(option_id)
            if not row:
                continue
            key = (row["sample1"].lower(), row["sample2"].lower())
            if key in used_pairs:
                continue
            picked.append(row)
            used_pairs.add(key)
            used_objects[row["sample2"]] += 1
            used_sample1_categories[row["sample1_category"]] += 1
            used_sample2_categories[row["sample2_category"]] += 1
            if len(picked) >= per_difficulty:
                break

        if len(picked) < per_difficulty:
            fallback = _fallback_select_balanced(
                [row for row in center_options if row not in picked],
                per_difficulty=per_difficulty - len(picked),
                used_pairs=used_pairs,
                used_objects=used_objects,
                used_sample1_categories=used_sample1_categories,
                used_sample2_categories=used_sample2_categories,
            )
            picked.extend(fallback)
        if len(picked) < per_difficulty:
            raise ValueError(f"Not enough {difficulty} rows: got {len(picked)}, need {per_difficulty}")
        for row in picked:
            rr = dict(row)
            rr["difficulty"] = difficulty
            selected.append(rr)
        report["buckets"][difficulty] = {
            "candidate_count": len(bucket),
            "llm_option_count": len(center_options),
            "selected_count": len(picked),
            "distance_min": min(dists),
            "distance_max": max(dists),
            "distance_center": bucket_center,
        }
    return selected, report


def _write_xlsx(rows: List[Dict[str, str]], output_xlsx: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "tasks"
    header = ["task_id", "task_type", "task_subtype", "Sample1", "Sample2", "difficulty"]
    ws.append(header)
    for row in rows:
        ws.append(
            [
                row["task_id"],
                "transformation",
                row["task_subtype"],
                row["sample1"],
                row["sample2"],
                row["difficulty"],
            ]
        )
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_xlsx)


def run_build_transformation_taskset(
    *,
    source_object_tsv: Path,
    material_pool_tsv: Path,
    temporal_pool_tsv: Path,
    contextual_pool_tsv: Path,
    output_xlsx: Path,
    report_json: Path,
    models_config_path: Path,
    embedding_model_name: str = "text-embedding-3-large-openrouter",
    selection_model_name: str = "gpt-5.4-nano-openrouter",
    candidates_per_category: int = 10,
    per_difficulty: int = 10,
    llm_pool_size: int = 50,
    embedding_batch_size: int = 128,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    objects = _read_tsv(source_object_tsv)
    material = _read_tsv(material_pool_tsv)
    temporal = _read_tsv(temporal_pool_tsv)
    contextual = _read_tsv(contextual_pool_tsv)
    if not objects:
        raise ValueError("source object pool is empty")
    model_cfg = _load_model_cfg(models_config_path, selection_model_name)
    gateway = LLMGateway()
    if not gateway.supports_model(model_cfg):
        raise ValueError(f"No runtime for model: {selection_model_name}")

    candidate_specs = {
        "material": (material, "attribute_dimension", "material_token"),
        "temporal": (temporal, "temporal_direction", "state_token"),
        "contextual": (contextual, "place_type", "scene_name"),
    }

    all_final: List[Dict[str, str]] = []
    report: Dict[str, object] = {
        "seed": seed,
        "embedding_model": embedding_model_name,
        "selection_model": selection_model_name,
        "candidates_per_category": candidates_per_category,
        "per_difficulty": per_difficulty,
        "llm_pool_size": llm_pool_size,
        "subtypes": {},
        "output_xlsx": str(output_xlsx),
    }

    for subtype, (pool, category_field, text_field) in candidate_specs.items():
        candidates = _sample_for_target_categories(
            subtype=subtype,
            targets=pool,
            target_category_field=category_field,
            target_text_field=text_field,
            objects=objects,
            rng=rng,
            candidates_per_category=candidates_per_category,
        )
        _assign_distances(
            candidates,
            models_config_path=models_config_path,
            embedding_model_name=embedding_model_name,
            embedding_batch_size=embedding_batch_size,
        )
        selected, subtype_report = _select_by_quantile(
            candidates,
            per_difficulty=per_difficulty,
            rng=rng,
            gateway=gateway,
            model_cfg=model_cfg,
            llm_pool_size=llm_pool_size,
        )
        for idx, row in enumerate(selected, start=1):
            row["task_id"] = f"tfm_{subtype[:3]}_{idx:03d}"
        all_final.extend(selected)
        subtype_report["candidate_cross_category_count"] = len({r["cross_category"] for r in candidates})
        subtype_report["candidate_cross_category_size_min"] = min(Counter(r["cross_category"] for r in candidates).values())
        subtype_report["candidate_cross_category_size_max"] = max(Counter(r["cross_category"] for r in candidates).values())
        subtype_report["sample1_category_distribution"] = dict(Counter(r["sample1_category"] for r in selected))
        subtype_report["sample2_category_distribution"] = dict(Counter(r["sample2_category"] for r in selected))
        subtype_report["difficulty_distribution"] = dict(Counter(r["difficulty"] for r in selected))
        subtype_report["top_repeated_objects"] = Counter(r["sample2"] for r in selected).most_common(10)
        report["subtypes"][subtype] = subtype_report

    order = {name: i for i, name in enumerate(candidate_specs.keys())}
    difficulty_order = {name: i for i, name in enumerate(DIFFICULTIES)}
    all_final.sort(key=lambda r: (order[r["task_subtype"]], difficulty_order[r["difficulty"]], r["task_id"]))

    if len(all_final) != len(candidate_specs) * len(DIFFICULTIES) * per_difficulty:
        raise ValueError(f"Unexpected final row count: {len(all_final)}")
    for subtype in candidate_specs:
        dist = Counter(r["difficulty"] for r in all_final if r["task_subtype"] == subtype)
        if any(dist.get(d, 0) != per_difficulty for d in DIFFICULTIES):
            raise ValueError(f"Invalid difficulty distribution for {subtype}: {dict(dist)}")

    _write_xlsx(all_final, output_xlsx)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

