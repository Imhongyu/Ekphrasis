import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from tqdm import tqdm

from prompts.checklist.usefulness import format_usefulness_brief
from prompts.evaluation.usefulness import build_checklist_evaluation_prompt
from src.clients.llm_gateway import LLMGateway
from src.utils.datetime_cn import now_iso_cn, utc_iso_to_cn
from src.utils.io import read_json, write_json
from src.utils.task_sheet import load_task_difficulties

# Dedicated small model for formatting malformed judge JSON (not for (re-)scoring).
DEFAULT_JSON_REPAIR_MODEL_NAME = "deepseek-v4-flash-official"


def _load_models_config(config_path: Path) -> List[Dict[str, Any]]:
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("models", [])


def _parse_json_from_llm(text: str) -> Dict[str, Any]:
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    return json.loads(raw)


def _repair_json_with_llm(
    *,
    raw_text: str,
    repair_cfg: Dict[str, Any],
    gateway: LLMGateway,
    repair_model_name: str,
) -> Dict[str, Any]:
    """Convert malformed judge output into strict JSON using a lightweight model (default: gpt-4o-mini)."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a JSON repair assistant. Convert the user's malformed JSON-like text "
                "into valid JSON only. Do not add commentary or markdown fences."
            ),
        },
        {
            "role": "user",
            "content": (
                "Repair this into valid JSON. Preserve all fields, scores, evidence quotes, "
                "and rationales. Escape any double quotes inside string values.\n\n"
                f"{raw_text}"
            ),
        },
    ]
    resp = gateway.chat(model_config=repair_cfg, messages=messages)
    repaired_text = gateway.extract_text(model_config=repair_cfg, response=resp)
    try:
        return _parse_json_from_llm(repaired_text)
    except json.JSONDecodeError as e:
        snippet = repaired_text[:500] + ("..." if len(repaired_text) > 500 else "")
        raise RuntimeError(
            f"JSON repair model ({repair_model_name}) produced invalid JSON: {e}; "
            f"preview={snippet!r}"
        ) from e


_eval_gateway_local = threading.local()


def _eval_thread_gateway() -> LLMGateway:
    gw = getattr(_eval_gateway_local, "gw", None)
    if gw is None:
        gw = LLMGateway()
        _eval_gateway_local.gw = gw
    return gw


def _pct_from_evaluation(parsed: Dict[str, Any]) -> Optional[float]:
    ev = parsed or {}
    tot = ev.get("total_score")
    mx = ev.get("max_score")
    if tot is None or mx is None:
        tot = ev.get("total_usefulness_score")
        mx = ev.get("max_usefulness_score")
    if tot is None or mx is None or int(mx) <= 0:
        return None
    return 100.0 * float(tot) / float(mx)


def _zero_evaluation_for_empty_response(dimension: str, checklist_items: List[Any]) -> Dict[str, Any]:
    per_item_scores = []
    for idx, item in enumerate(checklist_items, start=1):
        item_text = item.get("item") if isinstance(item, dict) else str(item)
        per_item_scores.append(
            {
                "item_index": idx,
                "item": item_text,
                "score": 0,
                "evidence_quote": None,
                "rationale": "The evaluated response text is empty, so no evidence is present for this checklist item.",
            }
        )
    return {
        "dimension": dimension,
        "per_item_scores": per_item_scores,
        "total_score": 0,
        "max_score": 3 * len(per_item_scores),
    }


def _evaluate_one_path(
    tpath: Path,
    dimension: str,
    checklist_key: str,
    judge_cfg: Dict[str, Any],
    judge_model_name: str,
    repair_cfg: Dict[str, Any],
    repair_model_name: str,
    subject_model_name: str,
    extracted_dir: Path,
    out_root: Path,
    gateway: LLMGateway,
    difficulty_map: Dict[str, str],
    run_id: Optional[str] = None,
) -> None:
    task = read_json(tpath)
    task_id = task.get("task_id", tpath.stem)
    checklist_payload = (task.get("checklists") or {}).get(dimension) or {}
    checklist_items = checklist_payload.get(checklist_key) or []
    if not checklist_items:
        tqdm.write(f"[eval:{dimension}] skip {task_id}: no {dimension} checklist")
        return

    ext_path = extracted_dir / subject_model_name / f"{task_id}.json"
    if not ext_path.exists():
        tqdm.write(f"[eval:{dimension}] skip {task_id}: missing extracted {ext_path}")
        return
    ext = read_json(ext_path)
    idea_text = (ext.get("idea") or "").strip()
    visual_description_text = (ext.get("visual_description") or "").strip()
    evaluated_field = "visual_description" if dimension == "expressiveness" else "idea"
    evaluated_text = visual_description_text if dimension == "expressiveness" else idea_text

    question = format_usefulness_brief(task)
    if not evaluated_text:
        tqdm.write(f"[eval:{dimension}] empty {evaluated_field} for {task_id}; writing zero-score record")
        parsed = _zero_evaluation_for_empty_response(dimension, checklist_items)
    else:
        prompt = build_checklist_evaluation_prompt(
            question=question,
            dimension=dimension,
            checklist_items=checklist_items,
            model_output=evaluated_text,
        )
        messages = [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ]
        resp = gateway.chat(model_config=judge_cfg, messages=messages)
        raw_text = gateway.extract_text(model_config=judge_cfg, response=resp)
        try:
            parsed = _parse_json_from_llm(raw_text)
        except json.JSONDecodeError:
            tqdm.write(
                f"[eval:{dimension}] JSON parse failed for {task_id}; repairing with {repair_model_name}"
            )
            parsed = _repair_json_with_llm(
                raw_text=raw_text,
                repair_cfg=repair_cfg,
                gateway=gateway,
                repair_model_name=repair_model_name,
            )
    brief_text = question.strip()
    diff_label = difficulty_map.get(task_id, "unknown")
    pct = _pct_from_evaluation(parsed)
    record: Dict[str, Any] = {
        "task_id": task_id,
        "task_brief": brief_text,
        "difficulty": diff_label,
        "dimension": dimension,
        "subject_model_id": subject_model_name,
        "judge_model_id": judge_model_name,
        "evaluated_field": evaluated_field,
        "evaluated_text": evaluated_text,
        "idea": idea_text,
        "visual_description": visual_description_text,
        "evaluation": parsed,
        f"{dimension}_pct": pct,
        "timestamp": now_iso_cn(),
        "timezone": "Asia/Shanghai",
    }
    if run_id:
        record["run_id"] = run_id
    out_path = out_root / f"{task_id}.json"
    write_json(out_path, record)


def _write_evaluation_folder_summary(
    out_root: Path,
    dimension: str,
    difficulty_map: Dict[str, str],
    subject_model_name: str,
    judge_model_name: str,
    run_id: Optional[str],
    task_xlsx_path: Optional[Path],
) -> None:
    """Aggregate per-task evaluation JSON under out_root into summary.json."""
    strata = ("hard", "mid", "easy")
    combined: List[float] = []
    by_d: Dict[str, List[float]] = defaultdict(list)

    for jf in sorted(out_root.glob("*.json")):
        if jf.name == "summary.json":
            continue
        data = read_json(jf)
        ev = data.get("evaluation") or {}
        pct = _pct_from_evaluation(ev)
        if pct is None:
            continue
        tid = str(data.get("task_id") or jf.stem)
        d = str(data.get("difficulty") or difficulty_map.get(tid, "unknown")).lower()
        combined.append(pct)
        if d in strata:
            by_d[d].append(pct)
        else:
            by_d["unknown"].append(pct)

    overall: Optional[float] = None
    if combined:
        overall = sum(combined) / len(combined)

    mean_by_difficulty: Dict[str, Optional[float]] = {}
    for s in strata:
        xs = by_d.get(s, [])
        mean_by_difficulty[s] = sum(xs) / len(xs) if xs else None
    unk = by_d.get("unknown", [])
    if unk:
        mean_by_difficulty["unknown"] = sum(unk) / len(unk)

    summary: Dict[str, Any] = {
        "dimension": dimension,
        "subject_model_id": subject_model_name,
        "judge_model_id": judge_model_name,
        "run_id": run_id,
        "timezone": "Asia/Shanghai",
        "generated_at": now_iso_cn(),
        "task_xlsx": str(task_xlsx_path) if task_xlsx_path else None,
        "task_count_graded": len(combined),
        f"overall_mean_{dimension}_pct": (None if overall is None else round(overall, 6)),
        f"mean_{dimension}_pct_by_difficulty": {
            k: (None if v is None else round(v, 6)) for k, v in mean_by_difficulty.items()
        },
    }

    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tqdm.write(
        f"[eval:{dimension}] summary → {summary_path} | "
        f"overall_mean_pct={summary.get(f'overall_mean_{dimension}_pct')} | "
        f"by_difficulty={summary.get(f'mean_{dimension}_pct_by_difficulty')}"
    )


def run_evaluate_checklist_dimension(
    dimension: str,
    tasks_with_checklists_dir: Path,
    extracted_dir: Path,
    output_dir: Path,
    models_config_path: Path,
    judge_model_name: str,
    subject_model_name: str,
    task_limit: Optional[int] = 5,
    max_workers: int = 1,
    run_id: Optional[str] = None,
    task_xlsx_path: Optional[Path] = None,
    json_repair_model_name: Optional[str] = None,
) -> None:
    checklist_key = f"{dimension}_checklist"
    models = _load_models_config(models_config_path)
    judge_cfg = next((m for m in models if (m.get("name") or m.get("model_id")) == judge_model_name), None)
    if not judge_cfg:
        raise ValueError(f"Judge model not found: {judge_model_name}")

    repair_model_name_resolved = json_repair_model_name or DEFAULT_JSON_REPAIR_MODEL_NAME
    repair_cfg = next(
        (m for m in models if (m.get("name") or m.get("model_id")) == repair_model_name_resolved),
        None,
    )
    if not repair_cfg:
        raise ValueError(f"JSON repair model not found in config: {repair_model_name_resolved}")

    gateway = LLMGateway()
    if not gateway.supports_model(judge_cfg):
        raise ValueError(f"No runtime for judge model: {judge_model_name}")
    if not gateway.supports_model(repair_cfg):
        raise ValueError(f"No runtime for JSON repair model: {repair_model_name_resolved}")

    paths = sorted(p for p in tasks_with_checklists_dir.glob("*.json") if p.name != "summary.json")
    if task_limit is not None and task_limit > 0:
        paths = paths[:task_limit]

    difficulty_map: Dict[str, str] = {}
    if task_xlsx_path and task_xlsx_path.is_file():
        _, difficulty_map = load_task_difficulties(task_xlsx_path, limit=None)

    out_root = output_dir / subject_model_name / judge_model_name
    workers = max(1, int(max_workers))
    tqdm.write(
        f"[eval:{dimension}] json_repair_model={repair_model_name_resolved} "
        "(used only when judge output is not valid JSON)"
    )

    def _run(tpath: Path) -> None:
        gw = _eval_thread_gateway() if workers > 1 else gateway
        task_id = tpath.stem
        try:
            _evaluate_one_path(
                tpath,
                dimension,
                checklist_key,
                judge_cfg,
                judge_model_name,
                repair_cfg,
                repair_model_name_resolved,
                subject_model_name,
                extracted_dir,
                out_root,
                gw,
                difficulty_map,
                run_id=run_id,
            )
        except Exception as e:
            tqdm.write(f"[eval:{dimension}] failed task_id={task_id}: {e}")

    if workers <= 1:
        for tpath in tqdm(
            paths,
            desc=f"eval {dimension} [{subject_model_name} ← {judge_model_name}]",
            unit="task",
            leave=True,
        ):
            _run(tpath)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_run, p) for p in paths]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"eval {dimension} [{subject_model_name} ← {judge_model_name}] ({workers} workers)",
                unit="task",
                leave=True,
            ):
                fut.result()

    _write_evaluation_folder_summary(
        out_root,
        dimension,
        difficulty_map,
        subject_model_name,
        judge_model_name,
        run_id,
        task_xlsx_path,
    )


def run_evaluate_usefulness(
    tasks_with_checklists_dir: Path,
    extracted_dir: Path,
    output_dir: Path,
    models_config_path: Path,
    judge_model_name: str,
    subject_model_name: str,
    task_limit: Optional[int] = 5,
    max_workers: int = 1,
    run_id: Optional[str] = None,
    task_xlsx_path: Optional[Path] = None,
    json_repair_model_name: Optional[str] = None,
) -> None:
    run_evaluate_checklist_dimension(
        dimension="usefulness",
        tasks_with_checklists_dir=tasks_with_checklists_dir,
        extracted_dir=extracted_dir,
        output_dir=output_dir,
        models_config_path=models_config_path,
        judge_model_name=judge_model_name,
        subject_model_name=subject_model_name,
        task_limit=task_limit,
        max_workers=max_workers,
        run_id=run_id,
        task_xlsx_path=task_xlsx_path,
        json_repair_model_name=json_repair_model_name,
    )


def run_evaluate_expressiveness(
    tasks_with_checklists_dir: Path,
    extracted_dir: Path,
    output_dir: Path,
    models_config_path: Path,
    judge_model_name: str,
    subject_model_name: str,
    task_limit: Optional[int] = 5,
    max_workers: int = 1,
    run_id: Optional[str] = None,
    task_xlsx_path: Optional[Path] = None,
    json_repair_model_name: Optional[str] = None,
) -> None:
    run_evaluate_checklist_dimension(
        dimension="expressiveness",
        tasks_with_checklists_dir=tasks_with_checklists_dir,
        extracted_dir=extracted_dir,
        output_dir=output_dir,
        models_config_path=models_config_path,
        judge_model_name=judge_model_name,
        subject_model_name=subject_model_name,
        task_limit=task_limit,
        max_workers=max_workers,
        run_id=run_id,
        task_xlsx_path=task_xlsx_path,
        json_repair_model_name=json_repair_model_name,
    )


def backfill_usefulness_eval_records(
    run_root: Path,
    tasks_with_checklists_dir: Path,
    task_xlsx_path: Path,
    run_id: Optional[str] = None,
) -> None:
    """
    Add task_brief, difficulty, usefulness_pct, timezone; convert legacy UTC timestamps to China time;
    rewrite each subject/judge/summary.json. Does not re-call the judge API.
    """
    _, difficulty_map = load_task_difficulties(task_xlsx_path, limit=None)
    eval_root = run_root / "evaluations" / "usefulness"
    if not eval_root.is_dir():
        return
    for subject_dir in sorted(eval_root.iterdir()):
        if not subject_dir.is_dir():
            continue
        subject_name = subject_dir.name
        for judge_dir in sorted(subject_dir.iterdir()):
            if not judge_dir.is_dir():
                continue
            judge_name = judge_dir.name
            for jf in sorted(judge_dir.glob("*.json")):
                if jf.name == "summary.json":
                    continue
                data = read_json(jf)
                tid = str(data.get("task_id") or jf.stem)
                tpath = tasks_with_checklists_dir / f"{tid}.json"
                if tpath.is_file():
                    task = read_json(tpath)
                    brief = format_usefulness_brief(task).strip()
                    data["task_brief"] = brief
                data["difficulty"] = difficulty_map.get(tid, data.get("difficulty", "unknown"))
                ev = data.get("evaluation") or {}
                data["usefulness_pct"] = _pct_from_evaluation(ev)
                data["timezone"] = "Asia/Shanghai"
                ts = data.get("timestamp")
                if isinstance(ts, str) and ts.endswith("Z"):
                    try:
                        data["timestamp"] = utc_iso_to_cn(ts)
                    except (ValueError, OSError):
                        data["timestamp"] = now_iso_cn()
                elif not ts:
                    data["timestamp"] = now_iso_cn()
                write_json(jf, data)
            _write_evaluation_folder_summary(
                judge_dir,
                "usefulness",
                difficulty_map,
                subject_name,
                judge_name,
                run_id,
                task_xlsx_path,
            )
