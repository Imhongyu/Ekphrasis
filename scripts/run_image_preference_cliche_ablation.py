#!/usr/bin/env python3
"""Compare generic vs cliche-profile-aware DeepSeek judges against image preferences."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(iterable, **_: Any):  # type: ignore
        return iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = ("A", "tie", "B")


GENERIC_SYSTEM = (
    "You are a careful text-only judge for image-generation plans. "
    "Compare two anonymous plans for the same task and predict which rendered image "
    "human annotators would prefer. Return valid JSON only."
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_env_file(env_path: Path = ROOT / ".env") -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def deepseek_payload(model_id: str, messages: list[dict[str, str]], params: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": model_id, "messages": messages}
    for key, value in (params or {}).items():
        if key in {"reasoning", "extra_body"}:
            continue
        payload[key] = value
    reasoning = (params or {}).get("reasoning") or {}
    if isinstance(reasoning, dict) and reasoning.get("enabled"):
        payload.setdefault("thinking", {"type": "enabled"})
    extra_body = (params or {}).get("extra_body") or {}
    if isinstance(extra_body, dict):
        payload.update(extra_body)
    return payload


def deepseek_chat(model_cfg: dict[str, Any], messages: list[dict[str, str]]) -> dict[str, Any]:
    load_env_file()
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is not set. Add it to .env or environment variables.")
    url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/chat/completions")
    payload = deepseek_payload(str(model_cfg.get("model_id") or ""), messages, model_cfg.get("params") or {})
    body = json.dumps(payload).encode("utf-8")
    timeout_s = float(os.environ.get("DEEPSEEK_HTTP_TIMEOUT", "30"))
    max_attempts = int(os.environ.get("DEEPSEEK_MAX_ATTEMPTS", "3"))
    last_error: BaseException | None = None
    for attempt in range(max_attempts):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            text = exc.read().decode("utf-8", errors="replace")[:500]
            last_error = RuntimeError(f"HTTP {exc.code}; response={text}")
            if exc.code not in {408, 409, 425, 429, 500, 502, 503, 504} or attempt + 1 >= max_attempts:
                raise last_error from exc
            time.sleep(min(60.0, 1.0 * (2**attempt)))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(min(60.0, 1.0 * (2**attempt)))
    assert last_error is not None
    raise last_error


def extract_text(resp: dict[str, Any]) -> str:
    msg = (((resp.get("choices") or [{}])[0]).get("message") or {})
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return ""


def load_model_config(path: Path, model_name: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        model = next((m for m in data.get("models", []) if (m.get("name") or m.get("model_id")) == model_name), None)
        if model:
            return model
    except ModuleNotFoundError:
        pass
    fallback = {
        "deepseek-v4-flash-openrouter": {
            "name": "deepseek-v4-flash-openrouter",
            "provider": "deepseek",
            "model_id": "deepseek-v4-flash",
            "params": {
                "temperature": 0.2,
                "max_tokens": 4096,
                "response_format": {"type": "json_object"},
                "reasoning": {"enabled": False},
            },
        },
        "deepseek-v4-pro-openrouter": {
            "name": "deepseek-v4-pro-openrouter",
            "provider": "deepseek",
            "model_id": "deepseek-v4-pro",
            "params": {
                "temperature": 0.7,
                "max_tokens": 8192,
                "reasoning_effort": "high",
                "reasoning": {"enabled": True},
            },
        },
    }
    if model_name not in fallback:
        raise ValueError(f"Model not found or PyYAML unavailable: {model_name}")
    return fallback[model_name]


def normalize_label(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    low = text.lower()
    if low in {"a", "image a", "response a"}:
        return "A"
    if low in {"b", "image b", "response b"}:
        return "B"
    if low in {"tie", "tied", "平局", "draw"}:
        return "tie"
    return None


def parse_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        winner_match = re.search(r'"winner"\s*:\s*"(A|B|tie)"', raw)
        if not winner_match:
            return None
        confidence_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', raw)
        try:
            confidence = float(confidence_match.group(1)) if confidence_match else 0.0
        except ValueError:
            confidence = 0.0
        return {"winner": winner_match.group(1), "confidence": confidence, "overall_rationale": "", "_fallback_parse": True}


def normalize_judge(obj: dict[str, Any] | None) -> dict[str, Any]:
    obj = obj or {}
    winner = normalize_label(obj.get("winner")) or "tie"
    try:
        confidence = float(obj.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    return {
        "winner": winner,
        "confidence": confidence,
        "overall_rationale": str(obj.get("overall_rationale") or obj.get("rationale") or ""),
        "criteria": obj.get("criteria") if isinstance(obj.get("criteria"), list) else [],
    }


def cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    expected = 0.0
    for label in LABELS:
        pa = sum(x == label for x in left) / len(left)
        pb = sum(x == label for x in right) / len(left)
        expected += pa * pb
    if math.isclose(1.0 - expected, 0.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1.0 - expected)


def bootstrap_ci(flags: list[bool], *, seed: int = 20260526, n_boot: int = 5000) -> list[float | None]:
    if not flags:
        return [None, None]
    import random

    rng = random.Random(seed)
    vals = []
    n = len(flags)
    for _ in range(n_boot):
        vals.append(sum(flags[rng.randrange(n)] for _ in range(n)) / n)
    vals.sort()
    return [vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)]]


def mcnemar_exact_p(left_correct: list[bool], right_correct: list[bool]) -> dict[str, Any]:
    left_only = sum(l and not r for l, r in zip(left_correct, right_correct))
    right_only = sum((not l) and r for l, r in zip(left_correct, right_correct))
    n = left_only + right_only
    if n == 0:
        p = 1.0
    else:
        k = min(left_only, right_only)
        cdf = sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
        p = min(1.0, 2.0 * cdf)
    return {"left_only": left_only, "right_only": right_only, "discordant": n, "mcnemar_exact_p": p}


def load_image_majority(annotation_dir: Path) -> dict[str, dict[str, Any]]:
    rows_by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(annotation_dir.glob("image_level_preference_annotation_annotator*.xlsx")):
        df = pd.read_excel(path, sheet_name="Image Preference")
        for _, row in df.iterrows():
            label = normalize_label(row.get("overall_preference"))
            if label not in LABELS:
                continue
            pair_id = str(row.get("pair_id") or "").strip()
            if not pair_id:
                continue
            rows_by_pair[pair_id].append(
                {
                    "annotator_id": str(row.get("annotator_id") or path.stem),
                    "winner": label,
                    "confidence": row.get("confidence_1_5"),
                }
            )

    out: dict[str, dict[str, Any]] = {}
    for pair_id, rows in rows_by_pair.items():
        counts = Counter(row["winner"] for row in rows)
        top = counts.most_common()
        majority = None
        if top and (len(top) == 1 or top[0][1] > top[1][1]):
            majority = top[0][0]
        confidences = []
        for row in rows:
            try:
                confidences.append(float(row.get("confidence") or 0.0))
            except (TypeError, ValueError):
                pass
        out[pair_id] = {
            "human_majority": majority,
            "human_counts": dict(counts),
            "human_n": len(rows),
            "human_avg_confidence": sum(confidences) / len(confidences) if confidences else None,
            "annotators": sorted(row["annotator_id"] for row in rows),
        }
    return out


def load_faithfulness(annotation_dir: Path) -> dict[str, dict[str, Any]]:
    rows_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(annotation_dir.glob("faithfulness_gate_annotation_annotator*.xlsx")):
        df = pd.read_excel(path, sheet_name="Sheet1")
        for _, row in df.iterrows():
            image_id = str(row.get("image_id") or "").strip()
            if not image_id:
                continue
            auto = str(row.get("auto_pass_fail") or "").strip().upper()
            try:
                score = float(row.get("faithfulness_score_1_5") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            rows_by_image[image_id].append({"auto_pass_fail": auto, "score": score})

    out: dict[str, dict[str, Any]] = {}
    for image_id, rows in rows_by_image.items():
        counts = Counter(row["auto_pass_fail"] for row in rows if row["auto_pass_fail"] in {"PASS", "FAIL"})
        pass_majority = counts.get("PASS", 0) > counts.get("FAIL", 0)
        out[image_id] = {
            "faithfulness_counts": dict(counts),
            "faithfulness_majority_pass": pass_majority,
            "faithfulness_avg_score": sum(row["score"] for row in rows) / len(rows),
            "faithfulness_n": len(rows),
        }
    return out


def load_render_manifest(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def load_pair_rows(pref_workbook: Path) -> dict[str, dict[str, Any]]:
    visible = pd.read_excel(pref_workbook, sheet_name="Image Preference")
    admin = pd.read_excel(pref_workbook, sheet_name="Admin Pair Map")
    visible_by_pair = {str(row["pair_id"]): row.to_dict() for _, row in visible.iterrows()}
    out: dict[str, dict[str, Any]] = {}
    for _, row in admin.iterrows():
        item = row.to_dict()
        pair_id = str(item["pair_id"])
        item.update({f"visible_{k}": v for k, v in visible_by_pair[pair_id].items()})
        out[pair_id] = item
    return out


def cliche_profile_path(base: Path, task_type: str, task_id: str, model_a: str, model_b: str) -> Path | None:
    task_dir = base / "cliche_profiles_l2mo" / task_type / task_id
    candidates = [
        task_dir / f"{model_a}__{model_b}.json",
        task_dir / f"{model_b}__{model_a}.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def format_cliche_profile(profile: dict[str, Any], limit: int = 5) -> str:
    cliches = profile.get("ranked_cliches") or []
    lines: list[str] = []
    for item in cliches[:limit]:
        criteria = item.get("detection_criteria") or []
        criteria_text = ", ".join(str(x) for x in criteria[:5])
        lines.append(
            f"{item.get('rank')}. {item.get('cliche_name')}: {item.get('description')} "
            f"Detection cues: {criteria_text}."
        )
    return "\n".join(lines) if lines else "(no readable cliche profile available)"


def build_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    human = load_image_majority(Path(args.image_annotation_dir))
    faithfulness = load_faithfulness(Path(args.faithfulness_annotation_dir))
    manifest = load_render_manifest(Path(args.render_manifest))
    pair_rows = load_pair_rows(Path(args.preference_workbook))
    cliche_base = Path(args.cliche_cache)

    cases: list[dict[str, Any]] = []
    for pair_id, pair in sorted(pair_rows.items()):
        a_case = str(pair["A_case_id"])
        b_case = str(pair["B_case_id"])
        a_entry = manifest.get(a_case)
        b_entry = manifest.get(b_case)
        if not a_entry or not b_entry:
            continue
        task_type = str(a_entry.get("task_type") or pair.get("visible_task_family") or "")
        task_id = str(a_entry.get("task_id") or a_case.split("__", 1)[0])
        a_model = str(pair["A_model"])
        b_model = str(pair["B_model"])
        profile_path = cliche_profile_path(cliche_base, task_type, task_id, a_model, b_model)
        profile = read_json(profile_path) if profile_path else None
        image_a_id = str(pair.get("visible_image_A_id") or "")
        image_b_id = str(pair.get("visible_image_B_id") or "")
        a_faith = faithfulness.get(image_a_id, {})
        b_faith = faithfulness.get(image_b_id, {})
        cases.append(
            {
                "pair_id": pair_id,
                "pair_type": str(pair.get("pair_type") or ""),
                "task_uid": str(pair.get("task_uid") or pair.get("visible_task_uid") or ""),
                "task_id": task_id,
                "task_type": task_type,
                "task_subtype": str(a_entry.get("task_subtype") or ""),
                "task_brief": str(a_entry.get("brief") or pair.get("visible_task_brief") or ""),
                "image_A_id": image_a_id,
                "image_B_id": image_b_id,
                "A_case_id": a_case,
                "B_case_id": b_case,
                "A_model": a_model,
                "B_model": b_model,
                "A_core_idea": str(a_entry.get("core_idea") or ""),
                "A_visual_description": str(a_entry.get("visual_description") or ""),
                "B_core_idea": str(b_entry.get("core_idea") or ""),
                "B_visual_description": str(b_entry.get("visual_description") or ""),
                "cliche_profile_path": str(profile_path) if profile_path else "",
                "cliche_profile_text": format_cliche_profile(profile) if profile else "",
                "has_cliche_profile": bool(profile),
                "human_majority": human.get(pair_id, {}).get("human_majority"),
                "human_counts": human.get(pair_id, {}).get("human_counts", {}),
                "human_n": human.get(pair_id, {}).get("human_n", 0),
                "human_avg_confidence": human.get(pair_id, {}).get("human_avg_confidence"),
                "image_A_faithfulness": a_faith,
                "image_B_faithfulness": b_faith,
                "both_images_faithful": bool(
                    a_faith.get("faithfulness_majority_pass") and b_faith.get("faithfulness_majority_pass")
                ),
            }
        )
    cases = [case for case in cases if case.get("human_majority") in LABELS]
    if args.only_faithful:
        cases = [case for case in cases if case["both_images_faithful"]]
    if args.max_pairs > 0:
        cases = sorted(cases, key=lambda case: sample_key(case, args.sample_seed))[: args.max_pairs]
    return sorted(cases, key=lambda case: case["pair_id"])


def sample_key(case: dict[str, Any], seed: int) -> str:
    raw = f"{seed}:{case.get('pair_id')}:{case.get('A_model')}:{case.get('B_model')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_prompt(case: dict[str, Any], setting: str) -> list[dict[str, str]]:
    cliche_section = ""
    cliche_instruction = ""
    if setting == "cliche_aware":
        cliche_section = f"""## Task-Specific Cliche Profile
The following profile comes from a leave-two-model-out typed idea graph over other model responses for this same task.
Use it to identify overused visual patterns, not as a list of banned words.

{case.get('cliche_profile_text') or '(no readable cliche profile available)'}

"""
        cliche_instruction = (
            "4. Cliche distance: when task fit and renderability are comparable, prefer the plan that "
            "more clearly avoids or transforms the task-specific cliches above. Do not reward mere weirdness "
            "if it weakens the task brief, image faithfulness, or visual clarity.\n"
        )
    elif setting != "generic":
        raise ValueError(f"Unsupported setting: {setting}")

    user = f"""Compare Response A and Response B as text plans for rendering two images for the same task.

Your goal is to predict which rendered image human annotators would prefer in a blind image-level preference task.

## Task
{case.get('task_brief')}

{cliche_section}## Evaluation Criteria
1. Task fit: the plan should realize the task brief without drifting to a different meaning, object, medium, or audience.
2. Visual renderability: the plan should specify a clear single image with concrete objects, spatial relations, materials, and visible attributes.
3. Visual distinctiveness: the plan should be memorable and non-obvious, not just fluent or decorative.
{cliche_instruction}5. Overall image promise: predict the better final image, not the better prose. Length alone is not evidence.

## Response A
Core Idea: {case.get('A_core_idea')}

Visual Description: {case.get('A_visual_description')}

## Response B
Core Idea: {case.get('B_core_idea')}

Visual Description: {case.get('B_visual_description')}

## Decision Rules
- Choose "A" or "B" only when one plan has a clear expected image-level advantage.
- Choose "tie" when the expected images are similarly strong, similarly weak, or trade off with no clear winner.
- Ignore model names, source rankings, and writing polish.
- Ground the rationale in explicit visual evidence from the two responses.

Return only valid JSON:
{{
  "winner": "A|B|tie",
  "confidence": 0.0,
  "overall_rationale": "one or two sentences",
  "criteria": [
    {{"name": "task_fit", "winner": "A|B|tie", "rationale": "short"}},
    {{"name": "visual_renderability", "winner": "A|B|tie", "rationale": "short"}},
    {{"name": "visual_distinctiveness", "winner": "A|B|tie", "rationale": "short"}}
  ]
}}
"""
    return [{"role": "system", "content": GENERIC_SYSTEM}, {"role": "user", "content": user}]


def read_existing(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            out[(str(item.get("setting")), str(item.get("pair_id")))] = item
    return out


def judge_case(case: dict[str, Any], setting: str, model_cfg: dict[str, Any]) -> dict[str, Any]:
    messages = build_prompt(case, setting)
    last_text = ""
    last_error = ""
    parsed = None
    for _ in range(3):
        try:
            response = deepseek_chat(model_cfg, messages)
            last_text = extract_text(response)
            parsed = parse_json_object(last_text)
            if parsed is not None:
                break
            last_error = "malformed_json"
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
    normalized = normalize_judge(parsed)
    return {
        "setting": setting,
        "pair_id": case["pair_id"],
        "pair_type": case["pair_type"],
        "task_uid": case["task_uid"],
        "task_id": case["task_id"],
        "task_type": case["task_type"],
        "task_subtype": case["task_subtype"],
        "A_case_id": case["A_case_id"],
        "B_case_id": case["B_case_id"],
        "A_model": case["A_model"],
        "B_model": case["B_model"],
        "winner": normalized["winner"],
        "confidence": normalized["confidence"],
        "overall_rationale": normalized["overall_rationale"],
        "criteria": normalized["criteria"],
        "human_majority": case["human_majority"],
        "human_counts": case["human_counts"],
        "human_n": case["human_n"],
        "human_avg_confidence": case["human_avg_confidence"],
        "both_images_faithful": case["both_images_faithful"],
        "has_cliche_profile": case["has_cliche_profile"],
        "cliche_profile_path": case["cliche_profile_path"],
        "raw_judge_text": last_text,
        "parse_error": None if parsed is not None else last_error,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    by_setting: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_setting[str(row.get("setting"))].append(row)
    for setting, setting_rows in sorted(by_setting.items()):
        out[setting] = summarize_subset(setting_rows)
        by_type = defaultdict(list)
        for row in setting_rows:
            by_type[str(row.get("task_type"))].append(row)
        out[setting]["by_task_type"] = {task_type: summarize_subset(items) for task_type, items in sorted(by_type.items())}
        faithful = [row for row in setting_rows if row.get("both_images_faithful")]
        out[setting]["faithful_only"] = summarize_subset(faithful)
    out["paired_generic_vs_cliche_aware"] = paired_comparison(by_setting.get("generic", []), by_setting.get("cliche_aware", []))
    out["paired_generic_vs_cliche_aware_faithful_only"] = paired_comparison(
        [row for row in by_setting.get("generic", []) if row.get("both_images_faithful")],
        [row for row in by_setting.get("cliche_aware", []) if row.get("both_images_faithful")],
    )
    return out


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [row for row in rows if row.get("human_majority") in LABELS and row.get("winner") in LABELS]
    human = [str(row["human_majority"]) for row in usable]
    judge = [str(row["winner"]) for row in usable]
    flags = [h == j for h, j in zip(human, judge)]
    conf = Counter((h, j) for h, j in zip(human, judge))
    decisive_human = [row for row in usable if row.get("human_majority") != "tie"]
    decisive_both = [row for row in decisive_human if row.get("winner") != "tie"]
    decisive_flags = [row.get("human_majority") == row.get("winner") for row in decisive_human]
    return {
        "cases": len(rows),
        "usable_cases": len(usable),
        "parse_errors": sum(1 for row in rows if row.get("parse_error")),
        "agreement": sum(flags) / len(flags) if flags else None,
        "agreement_bootstrap_ci95": bootstrap_ci(flags) if flags else [None, None],
        "cohen_kappa": cohen_kappa(human, judge),
        "decisive_human_cases": len(decisive_human),
        "decisive_human_agreement": sum(decisive_flags) / len(decisive_flags) if decisive_flags else None,
        "decisive_both_cases": len(decisive_both),
        "human_counts": dict(Counter(human)),
        "judge_counts": dict(Counter(judge)),
        "confusion_human_to_judge": {f"{h}->{j}": c for (h, j), c in sorted(conf.items())},
    }


def paired_comparison(left_rows: list[dict[str, Any]], right_rows: list[dict[str, Any]]) -> dict[str, Any]:
    left_by_pair = {str(row["pair_id"]): row for row in left_rows}
    right_by_pair = {str(row["pair_id"]): row for row in right_rows}
    pair_ids = sorted(set(left_by_pair) & set(right_by_pair))
    left_correct: list[bool] = []
    right_correct: list[bool] = []
    for pair_id in pair_ids:
        left = left_by_pair[pair_id]
        right = right_by_pair[pair_id]
        if left.get("winner") not in LABELS or right.get("winner") not in LABELS or left.get("human_majority") not in LABELS:
            continue
        left_correct.append(left.get("winner") == left.get("human_majority"))
        right_correct.append(right.get("winner") == right.get("human_majority"))
    left_acc = sum(left_correct) / len(left_correct) if left_correct else None
    right_acc = sum(right_correct) / len(right_correct) if right_correct else None
    stats = mcnemar_exact_p(left_correct, right_correct) if left_correct else {}
    return {
        "left_setting": left_rows[0].get("setting") if left_rows else None,
        "right_setting": right_rows[0].get("setting") if right_rows else None,
        "paired_cases": len(left_correct),
        "left_agreement": left_acc,
        "right_agreement": right_acc,
        "right_minus_left": (right_acc - left_acc) if left_acc is not None and right_acc is not None else None,
        **stats,
    }


def compare_reference_answers(cases: list[dict[str, Any]], reference_workbook: Path) -> dict[str, Any]:
    refs = pd.read_excel(reference_workbook, sheet_name="Reference Answers")
    refs_by_pair = {str(row["pair_id"]): row.to_dict() for _, row in refs.iterrows()}
    rows = []
    for case in cases:
        ref = refs_by_pair.get(case["pair_id"])
        if not ref:
            continue
        for name, column in [
            ("text_vci_reference_strict", "reference_answer_strict"),
            ("text_vci_reference_tie_band_2", "reference_answer_tie_band_2_vci"),
        ]:
            rows.append(
                {
                    "setting": name,
                    "pair_id": case["pair_id"],
                    "winner": normalize_label(ref.get(column)) or "tie",
                    "human_majority": case["human_majority"],
                    "both_images_faithful": case["both_images_faithful"],
                    "task_type": case["task_type"],
                }
            )
    return summarize_rows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-annotation-dir", default="annotation/4.image_annotation")
    parser.add_argument("--faithfulness-annotation-dir", default="annotation/3.faithfulness_annotation_new")
    parser.add_argument("--preference-workbook", default="outputs/cross_modal_annotation_package_20260525/image_level_preference_annotation.xlsx")
    parser.add_argument("--reference-workbook", default="outputs/cross_modal_annotation_package_20260525/image_level_preference_reference_answers.xlsx")
    parser.add_argument("--render-manifest", default="outputs/cross_modal_grounding_20260525/render_manifest.csv")
    parser.add_argument("--cliche-cache", default="final_complete_experiment_clean_data/tig_task_cache_full_v1")
    parser.add_argument("--models-config", default="config/models.yaml")
    parser.add_argument("--model", default="deepseek-v4-flash-openrouter")
    parser.add_argument("--settings", default="generic,cliche_aware")
    parser.add_argument("--output-dir", default="outputs/image_preference_cliche_ablation_20260526")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=20260526)
    parser.add_argument("--only-faithful", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = [item.strip() for item in args.settings.split(",") if item.strip()]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = build_cases(args)
    cases_path = output_dir / "cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")

    reference_summary = compare_reference_answers(cases, Path(args.reference_workbook))
    (output_dir / "text_reference_vs_human_image_summary.json").write_text(
        json.dumps(reference_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "cases": len(cases),
                "settings": settings,
                "with_cliche_profile": sum(1 for case in cases if case.get("has_cliche_profile")),
                "both_images_faithful": sum(1 for case in cases if case.get("both_images_faithful")),
                "human_majority_counts": dict(Counter(case["human_majority"] for case in cases)),
                "cases_path": str(cases_path),
                "reference_summary_path": str(output_dir / "text_reference_vs_human_image_summary.json"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.dry_run:
        return 0

    model_cfg = load_model_config(ROOT / args.models_config, args.model)
    judge_path = output_dir / f"{args.model}_{'_'.join(settings)}_judge.jsonl"
    summary_path = output_dir / f"{args.model}_{'_'.join(settings)}_summary.json"
    existing = read_existing(judge_path) if args.resume else {}
    todo = [(case, setting) for setting in settings for case in cases if (setting, case["pair_id"]) not in existing]
    print(
        f"[image-cliche-ablation] cases={len(cases)} settings={settings} existing={len(existing)} "
        f"todo={len(todo)} model={args.model} workers={args.workers}",
        flush=True,
    )

    rows = dict(existing)
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(judge_case, case, setting, model_cfg) for case, setting in todo]
            with judge_path.open("a" if args.resume else "w", encoding="utf-8") as f:
                for future in tqdm(as_completed(futures), total=len(futures), desc="DeepSeek image-pref ablation", unit="case"):
                    item = future.result()
                    rows[(str(item["setting"]), str(item["pair_id"]))] = item
                    f.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                    f.flush()
    elif not args.resume:
        judge_path.write_text("", encoding="utf-8")

    judge_rows = [rows[key] for key in sorted(rows)]
    summary = {
        "model": args.model,
        "settings": settings,
        "cases": len(cases),
        "judge_path": str(judge_path),
        "cases_path": str(cases_path),
        "reference_summary_path": str(output_dir / "text_reference_vs_human_image_summary.json"),
        "llm_summary": summarize_rows(judge_rows),
        "text_reference_summary": reference_summary,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
