#!/usr/bin/env python3
"""Run an LLM judge on the release annotation data and compare to human majority."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prompts.evaluation.pairwise import build_pairwise_evaluation_prompt, default_checklist_items  # noqa: E402
from src.clients.llm_gateway import LLMGateway  # noqa: E402

LABELS = ("A", "tie", "B")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_config(path: Path, model_name: str) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    model = next((m for m in data.get("models", []) if (m.get("name") or m.get("model_id")) == model_name), None)
    if not model:
        raise ValueError(f"Model not found: {model_name}")
    return model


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
        rationale_match = re.search(
            r'"overall_rationale"\s*:\s*"((?:[^"\\]|\\.)*)"',
            raw,
            flags=re.S,
        )
        try:
            confidence = float(confidence_match.group(1)) if confidence_match else 0.0
        except ValueError:
            confidence = 0.0
        return {
            "winner": winner_match.group(1),
            "confidence": confidence,
            "overall_rationale": rationale_match.group(1) if rationale_match else "",
            "per_item_outcomes": [],
            "_fallback_parse": True,
        }


def normalize_judge(obj: dict[str, Any] | None) -> dict[str, Any]:
    obj = obj or {}
    winner = str(obj.get("winner") or "tie").strip()
    if winner not in LABELS:
        winner = "tie"
    try:
        confidence = float(obj.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    outcomes = obj.get("per_item_outcomes") or []
    if not isinstance(outcomes, list):
        outcomes = []
    return {
        "winner": winner,
        "confidence": confidence,
        "overall_rationale": str(obj.get("overall_rationale") or ""),
        "per_item_outcomes": outcomes,
    }


def iter_cases(
    release_dir: Path,
    selected_dimensions: set[str] | None,
    manifest_path: str,
) -> list[dict[str, Any]]:
    manifest_file = Path(manifest_path)
    if not manifest_file.is_absolute():
        manifest_file = release_dir / manifest_file
    manifest = read_json(manifest_file)
    files = manifest.get("files") or {}
    out: list[dict[str, Any]] = []
    for dimension, rel_path in files.items():
        if selected_dimensions and dimension not in selected_dimensions:
            continue
        dataset = read_json(release_dir / rel_path)
        for case in dataset.get("cases") or []:
            case = dict(case)
            case["_dataset_path"] = str(release_dir / rel_path)
            out.append(case)
    return out


def case_sample_key(case: dict[str, Any], seed: int) -> str:
    key = f"{seed}:{case_key(case)}:{case.get('metadata', {}).get('comparison_key')}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def sample_cases(
    cases: list[dict[str, Any]],
    max_cases: int,
    max_cases_per_dimension: int,
    seed: int,
) -> list[dict[str, Any]]:
    if max_cases_per_dimension > 0:
        by_dim: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for case in cases:
            by_dim[str(case.get("dimension"))].append(case)
        sampled: list[dict[str, Any]] = []
        for dim in sorted(by_dim):
            dim_cases = sorted(by_dim[dim], key=lambda case: case_sample_key(case, seed))
            sampled.extend(dim_cases[:max_cases_per_dimension])
        cases = sampled
    if max_cases > 0:
        cases = sorted(cases, key=lambda case: case_sample_key(case, seed))[:max_cases]
    return sorted(cases, key=case_key)


def case_key(case: dict[str, Any]) -> str:
    return f"{case.get('dimension')}::{case.get('human_question_id')}"


def response_text(case: dict[str, Any], side: str, dimension: str) -> str:
    response = case[f"response_{side.lower()}"]
    if dimension == "expressiveness":
        return str(response.get("visual_compact") or response.get("visual_description") or "")
    if dimension in {"usefulness", "novelty"}:
        return str(response.get("idea_general") or response.get("core_idea") or response.get("evaluated_text") or "")
    return str(response.get("evaluated_text") or response.get("core_idea") or response.get("visual_description") or "")


def displayed_order(case: dict[str, Any], mode: str, seed: int) -> tuple[str, str]:
    """Return original response sides shown as displayed A and displayed B."""
    if mode == "original":
        return "a", "b"
    if mode == "swap":
        return "b", "a"
    if mode == "random":
        key = f"{seed}:{case_key(case)}:{case.get('metadata', {}).get('comparison_key')}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return ("b", "a") if int(digest[:8], 16) % 2 else ("a", "b")
    raise ValueError(f"Unsupported order mode: {mode}")


def map_display_winner_to_original(winner: str, order: tuple[str, str]) -> str:
    if winner == "tie":
        return "tie"
    if winner == "A":
        return order[0].upper()
    if winner == "B":
        return order[1].upper()
    return "tie"


def remap_per_item_outcomes(outcomes: list[Any], order: tuple[str, str]) -> list[Any]:
    remapped: list[Any] = []
    for item in outcomes:
        if not isinstance(item, dict):
            remapped.append(item)
            continue
        item = dict(item)
        item["winner_displayed"] = item.get("winner")
        item["winner"] = map_display_winner_to_original(str(item.get("winner") or "tie"), order)
        remapped.append(item)
    return remapped


def checklist_for_case(case: dict[str, Any], mode: str) -> list[str]:
    dimension = str(case.get("dimension") or "")
    if mode == "original":
        return [str(x) for x in case.get("checklist_items") or []]
    if mode == "no_graph":
        return default_checklist_items(dimension)
    raise ValueError(f"Unsupported checklist mode: {mode}")


def judge_case(
    case: dict[str, Any],
    model_cfg: dict[str, Any],
    order_mode: str,
    seed: int,
    checklist_mode: str,
) -> dict[str, Any]:
    gateway = LLMGateway()
    order = displayed_order(case, order_mode, seed)
    dimension = str(case.get("dimension") or "")
    prompt = build_pairwise_evaluation_prompt(
        question=str(case.get("task", {}).get("brief") or ""),
        dimension=dimension,
        checklist_items=checklist_for_case(case, checklist_mode),
        response_a=response_text(case, order[0], dimension),
        response_b=response_text(case, order[1], dimension),
    )
    messages = [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"]},
    ]
    last_text = ""
    last_error = ""
    parsed: dict[str, Any] | None = None
    for attempt in range(1, 4):
        try:
            resp = gateway.chat(model_cfg, messages)
            last_text = gateway.extract_text(model_cfg, resp)
            parsed = parse_json_object(last_text)
            if parsed is not None:
                break
            last_error = "malformed_json"
        except Exception as exc:
            last_error = str(exc)
    normalized = normalize_judge(parsed)
    displayed_winner = normalized["winner"]
    original_winner = map_display_winner_to_original(displayed_winner, order)
    return {
        "run_id": case.get("run_id"),
        "dimension": case.get("dimension"),
        "human_question_id": case.get("human_question_id"),
        "task_id": case.get("task", {}).get("task_id"),
        "comparison_key": case.get("metadata", {}).get("comparison_key"),
        "order_mode": order_mode,
        "checklist_mode": checklist_mode,
        "displayed_A_original_side": order[0].upper(),
        "displayed_B_original_side": order[1].upper(),
        "model_A": case.get("response_a", {}).get("model_id"),
        "model_B": case.get("response_b", {}).get("model_id"),
        "winner": original_winner,
        "winner_displayed": displayed_winner,
        "confidence": normalized["confidence"],
        "overall_rationale": normalized["overall_rationale"],
        "per_item_outcomes": remap_per_item_outcomes(normalized["per_item_outcomes"], order),
        "per_item_outcomes_displayed": normalized["per_item_outcomes"],
        "raw_judge_text": last_text,
        "parse_error": None if parsed is not None else last_error,
    }


def read_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            out[f"{item.get('dimension')}::{item.get('human_question_id')}"] = item
    return out


def load_latest_human_rows(labels_path: Path) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    with labels_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (
                str(row.get("annotator_id") or ""),
                str(row.get("run_id") or ""),
                str(row.get("dimension") or ""),
                str(row.get("human_question_id") or ""),
            )
            if all(key):
                latest[key] = {**row, "_line": line_no}
    return list(latest.values())


def load_human_majority(labels_path: Path) -> dict[str, dict[str, Any]]:
    latest = load_latest_human_rows(labels_path)
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in latest:
        if row.get("valid_time") is True and row.get("winner") in LABELS:
            by_item[f"{row.get('dimension')}::{row.get('human_question_id')}"].append(row)

    majority: dict[str, dict[str, Any]] = {}
    for key, rows in by_item.items():
        counts = Counter(row["winner"] for row in rows)
        top = counts.most_common()
        label = None
        if top and (len(top) == 1 or top[0][1] > top[1][1]):
            label = top[0][0]
        majority[key] = {
            "human_majority": label,
            "human_counts": dict(counts),
            "human_n": len(rows),
            "human_avg_confidence": sum(human_confidence(row) for row in rows) / max(1, len(rows)),
            "annotators": sorted(str(row.get("annotator_id")) for row in rows),
        }
    return majority


def human_confidence(row: dict[str, Any]) -> float:
    try:
        return float(row.get("confidence") or 0)
    except (TypeError, ValueError):
        return 0.0


def item_vote(items: list[Any], require_full: bool) -> str | None:
    clean = [item for item in (items or []) if isinstance(item, dict)]
    if require_full and len(clean) != 3:
        return None
    if not require_full and not clean:
        return None
    winners = [str(item.get("winner") or "") for item in clean]
    winners = [winner for winner in winners if winner in LABELS]
    if require_full and len(winners) != 3:
        return None
    if not winners:
        return None
    counts = Counter(winners)
    top = counts.most_common()
    if top and (len(top) == 1 or top[0][1] > top[1][1]):
        return top[0][0]
    return None


def load_human_checklist_majority(labels_path: Path, require_full: bool) -> dict[str, dict[str, Any]]:
    latest = load_latest_human_rows(labels_path)
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    row_votes_by_item: dict[str, list[str]] = defaultdict(list)
    used_rows = 0
    for row in latest:
        if row.get("valid_time") is not True:
            continue
        vote = item_vote(row.get("per_item_outcomes") or [], require_full=require_full)
        if vote not in LABELS:
            continue
        key = f"{row.get('dimension')}::{row.get('human_question_id')}"
        by_item[key].append(row)
        row_votes_by_item[key].append(vote)
        used_rows += 1

    majority: dict[str, dict[str, Any]] = {}
    for key, votes in row_votes_by_item.items():
        counts = Counter(votes)
        top = counts.most_common()
        label = None
        if top and (len(top) == 1 or top[0][1] > top[1][1]):
            label = top[0][0]
        rows = by_item[key]
        majority[key] = {
            "human_majority": label,
            "human_counts": dict(counts),
            "human_n": len(votes),
            "human_avg_confidence": sum(human_confidence(row) for row in rows) / max(1, len(rows)),
            "annotators": sorted(str(row.get("annotator_id")) for row in rows),
        }
    majority["_meta"] = {"used_rows": used_rows, "require_full": require_full}  # type: ignore[assignment]
    return majority


def cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    expected = 0.0
    for label in LABELS:
        pa = sum(x == label for x in left) / len(left)
        pb = sum(x == label for x in right) / len(right)
        expected += pa * pb
    if math.isclose(1.0 - expected, 0.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1.0 - expected)


def summarize(judge_rows: list[dict[str, Any]], human: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_dim: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in judge_rows:
        key = f"{row.get('dimension')}::{row.get('human_question_id')}"
        merged = {**row, **human.get(key, {})}
        by_dim[str(row.get("dimension"))].append(merged)

    summary: dict[str, Any] = {"dimensions": {}}
    for dim, rows in sorted(by_dim.items()):
        usable = [r for r in rows if r.get("human_majority") in LABELS]
        llm = [str(r["winner"]) for r in usable]
        hum = [str(r["human_majority"]) for r in usable]
        agree = sum(a == b for a, b in zip(llm, hum))
        conf = Counter((r.get("human_majority"), r.get("winner")) for r in usable)
        no_majority = [r for r in rows if r.get("human_majority") not in LABELS]
        summary["dimensions"][dim] = {
            "judge_cases": len(rows),
            "usable_human_majority_cases": len(usable),
            "no_human_majority_cases": len(no_majority),
            "agreement": agree / len(usable) if usable else None,
            "cohen_kappa": cohen_kappa(hum, llm),
            "human_majority_counts": dict(Counter(hum)),
            "llm_winner_counts": dict(Counter(llm)),
            "confusion_human_llm": {f"{h}->{l}": c for (h, l), c in sorted(conf.items())},
            "disagreements": [
                {
                    "human_question_id": r.get("human_question_id"),
                    "task_id": r.get("task_id"),
                    "human_majority": r.get("human_majority"),
                    "human_counts": r.get("human_counts"),
                    "llm_winner": r.get("winner"),
                    "llm_confidence": r.get("confidence"),
                    "comparison_key": r.get("comparison_key"),
                }
                for r in usable
                if r.get("human_majority") != r.get("winner")
            ],
        }
    all_usable = []
    for rows in by_dim.values():
        all_usable.extend([r for r in rows if r.get("human_majority") in LABELS])
    if all_usable:
        summary["overall"] = {
            "usable_human_majority_cases": len(all_usable),
            "agreement": sum(r.get("human_majority") == r.get("winner") for r in all_usable) / len(all_usable),
            "cohen_kappa": cohen_kappa(
                [str(r.get("human_majority")) for r in all_usable],
                [str(r.get("winner")) for r in all_usable],
            ),
        }
    return summary


def summarize_against_references(judge_rows: list[dict[str, Any]], labels_path: Path) -> dict[str, Any]:
    refs = {
        "human_final_majority": load_human_majority(labels_path),
        "human_checklist_full3_majority": load_human_checklist_majority(labels_path, require_full=True),
        "human_checklist_any_majority": load_human_checklist_majority(labels_path, require_full=False),
    }
    out: dict[str, Any] = {}
    for name, ref in refs.items():
        meta = ref.pop("_meta", None)
        summary = summarize(judge_rows, ref)
        if meta:
            summary["human_reference_meta"] = meta
        out[name] = summary
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run release LLM judge and compare to human majority")
    parser.add_argument("--release-dir", default="phantasia_annotation_release")
    parser.add_argument("--model", default="deepseek-v4-flash-openrouter")
    parser.add_argument("--models-config", default="config/models.yaml")
    parser.add_argument("--dimensions", default="usefulness,expressiveness,novelty")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--order-mode", choices=["original", "swap", "random"], default="original")
    parser.add_argument("--random-seed", type=int, default=20260521)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--max-cases-per-dimension", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=20260521)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checklist-mode", choices=["original", "no_graph"], default="original")
    args = parser.parse_args()

    release_dir = ROOT / args.release_dir
    output_dir = Path(args.output_dir) if args.output_dir else release_dir / "llm_judge"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.order_mode if args.order_mode != "random" else f"random_seed{args.random_seed}"
    if args.checklist_mode != "original":
        suffix += f"_{args.checklist_mode}"
    if args.max_cases_per_dimension > 0:
        suffix += f"_sample{args.max_cases_per_dimension}perdim_seed{args.sample_seed}"
    elif args.max_cases > 0:
        suffix += f"_sample{args.max_cases}_seed{args.sample_seed}"
    judge_path = output_dir / f"{args.model}_{suffix}_judge.jsonl"
    summary_path = output_dir / f"{args.model}_{suffix}_human_agreement_summary.json"

    selected = {x.strip() for x in args.dimensions.split(",") if x.strip()}
    cases = iter_cases(release_dir, selected, args.manifest)
    cases = sample_cases(cases, args.max_cases, args.max_cases_per_dimension, args.sample_seed)
    model_cfg = load_model_config(ROOT / args.models_config, args.model)
    existing = read_existing(judge_path) if args.resume else {}
    todo = [case for case in cases if case_key(case) not in existing]

    print(
        f"[llm-human] cases={len(cases)} existing={len(existing)} todo={len(todo)} "
        f"model={args.model} order={args.order_mode} workers={args.workers} "
        f"max_cases={args.max_cases} max_cases_per_dimension={args.max_cases_per_dimension} "
        f"checklist_mode={args.checklist_mode}",
        flush=True,
    )
    rows = dict(existing)
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [
                pool.submit(judge_case, case, model_cfg, args.order_mode, args.random_seed, args.checklist_mode)
                for case in todo
            ]
            with judge_path.open("a" if args.resume else "w", encoding="utf-8") as f:
                for fut in tqdm(as_completed(futures), total=len(futures), desc="deepseek judge", unit="case"):
                    item = fut.result()
                    rows[f"{item.get('dimension')}::{item.get('human_question_id')}"] = item
                    f.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                    f.flush()
    elif not args.resume:
        judge_path.write_text("", encoding="utf-8")

    judge_rows = [rows[key] for key in sorted(rows)]
    summary = summarize_against_references(judge_rows, release_dir / "server_data" / "labels.jsonl")
    summary["judge_model"] = args.model
    summary["order_mode"] = args.order_mode
    summary["checklist_mode"] = args.checklist_mode
    summary["random_seed"] = args.random_seed if args.order_mode == "random" else None
    summary["max_cases"] = args.max_cases
    summary["max_cases_per_dimension"] = args.max_cases_per_dimension
    summary["sample_seed"] = args.sample_seed
    summary["judge_path"] = str(judge_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary_path)


if __name__ == "__main__":
    main()
