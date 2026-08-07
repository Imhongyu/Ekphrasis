#!/usr/bin/env python3
"""LLM normalize/extract/audit completed official raw outputs.

Uses DeepSeek V4 Flash by default. This stage overwrites extracted/<model>/<task>.json
for selected models, preserving raw_outputs and idea_samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clients.llm_gateway import LLMGateway  # noqa: E402
from src.utils.datetime_cn import now_iso_cn  # noqa: E402
from src.utils.io import read_json, write_json  # noqa: E402

DEFAULT_MODELS = [
    "llama-4-maverick-openrouter",
    "phi-4-openrouter",
    "llama-3.1-8b-instruct-openrouter",
    "minimax-m2.7-openrouter",
    "qwen3-8b-openrouter",
]

SYSTEM_PROMPT = """You normalize and audit visual-ideation benchmark outputs.
Return strict JSON only. No markdown fences.

Your job has two parts.
1. Extract the response into two canonical English fields:
   - idea: the core visual concept only. It should be concise and should exclude step-by-step reasoning, task restatement, prose explanation, and scene-description detail.
   - visual_description: concrete visible content for a single static image only. It should exclude metaphor explanation, task restatement, and extra options.
   If the source is Chinese or mixed-language, translate the extracted fields faithfully into English. Do not improve the idea.
   If the model gives multiple candidates, choose the final answer if explicitly marked; otherwise choose the most complete candidate and flag multiple_candidates.

2. Audit quality:
   - format_issues: problems with response structure or parsing.
   - content_issues: problems in the output as a visual plan, not just formatting.
   Content issues include: no concrete visual plan, multiple unrelated concepts, not a single static image, mostly explanation rather than visible content, major task mismatch, missing required operation, prompt/T2I parameters instead of a visual plan, unsafe/prohibited content, non-English source, or severe under/over-specification.
   Do not mark a content issue merely because the idea seems conventional or not very creative.

Return exactly this JSON schema:
{
  "idea": string or null,
  "visual_description": string or null,
  "language": "english" | "mixed" | "non_english" | "unknown",
  "format_ok": boolean,
  "format_issues": [string],
  "content_ok": boolean,
  "content_issues": [string],
  "selected_candidate": string,
  "needs_manual_review": boolean,
  "confidence": number,
  "audit_notes": string
}
"""


_thread_gateway = threading.local()


def _gateway() -> LLMGateway:
    gw = getattr(_thread_gateway, "gateway", None)
    if gw is None:
        gw = LLMGateway()
        _thread_gateway.gateway = gw
    return gw


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_model_config(path: Path, name: str) -> dict[str, Any]:
    data = _read_yaml(path)
    for item in data.get("models", []):
        if item.get("name") == name:
            return item
    raise ValueError(f"Model not found in {path}: {name}")


def _split_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no_json_object")
    return json.loads(text[start : end + 1])


def _normalize_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    text = str(value).strip()
    return [text] if text else []


def _normalize_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "ok"}
    return default


def _normalize_parsed(obj: dict[str, Any]) -> dict[str, Any]:
    idea = obj.get("idea")
    visual = obj.get("visual_description")
    idea = str(idea).strip() if idea is not None and str(idea).strip() else None
    visual = str(visual).strip() if visual is not None and str(visual).strip() else None
    format_issues = _normalize_list(obj.get("format_issues"))
    content_issues = _normalize_list(obj.get("content_issues"))
    format_ok = _normalize_bool(obj.get("format_ok"), not format_issues)
    content_ok = _normalize_bool(obj.get("content_ok"), not content_issues)
    if not idea:
        format_ok = False
        if "missing_idea" not in format_issues:
            format_issues.append("missing_idea")
    if not visual:
        format_ok = False
        if "missing_visual_description" not in format_issues:
            format_issues.append("missing_visual_description")
    confidence = obj.get("confidence")
    try:
        confidence = float(confidence)
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    needs_review = _normalize_bool(
        obj.get("needs_manual_review"),
        bool(format_issues or content_issues or confidence < 0.65),
    )
    language = str(obj.get("language") or "unknown").strip().lower()
    if language not in {"english", "mixed", "non_english", "unknown"}:
        language = "unknown"
    return {
        "idea": idea,
        "visual_description": visual,
        "language": language,
        "format_ok": format_ok,
        "format_issues": format_issues,
        "content_ok": content_ok,
        "content_issues": content_issues,
        "selected_candidate": str(obj.get("selected_candidate") or "").strip(),
        "needs_manual_review": needs_review,
        "confidence": confidence,
        "audit_notes": str(obj.get("audit_notes") or "").strip(),
    }


def _chat_extract(raw_record: dict[str, Any], model_cfg: dict[str, Any], max_retries: int) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = json.loads(json.dumps(model_cfg))
    params = dict(cfg.get("params") or {})
    params["temperature"] = 0
    params["max_tokens"] = max(4096, int(params.get("max_tokens") or 4096))
    params["reasoning"] = {"enabled": False}
    cfg["params"] = params

    task_prompt = ((raw_record.get("prompt") or {}).get("user") or raw_record.get("task_input") or "")
    raw_output = str(raw_record.get("raw_output") or "")
    user_body = (
        "## Original task prompt\n"
        f"{task_prompt}\n\n"
        "## Raw model output to normalize and audit\n"
        f"{raw_output}\n\n"
        "Return the JSON schema specified in the system prompt."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_body},
    ]
    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            resp = _gateway().chat(cfg, messages)
            text = _gateway().extract_text(cfg, resp)
            parsed = _normalize_parsed(_extract_json(text))
            meta = {
                "extract_attempts": attempt,
                "extract_last_error": None,
                "extract_model": cfg.get("name", ""),
                "extract_response_usage": resp.get("usage") or {},
            }
            return parsed, meta
        except Exception as exc:  # noqa: BLE001 - retry with repair hint
            last_error = f"{type(exc).__name__}: {str(exc)[:500]}"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        user_body
                        + "\n\nPrevious reply failed to parse or validate: "
                        + last_error
                        + "\nReturn ONLY one valid JSON object with the required schema."
                    ),
                },
            ]
    return (
        {
            "idea": None,
            "visual_description": None,
            "language": "unknown",
            "format_ok": False,
            "format_issues": ["extract_failed"],
            "content_ok": False,
            "content_issues": [],
            "selected_candidate": "",
            "needs_manual_review": True,
            "confidence": 0.0,
            "audit_notes": "",
        },
        {
            "extract_attempts": max_retries,
            "extract_last_error": last_error,
            "extract_model": cfg.get("name", ""),
            "extract_response_usage": {},
        },
    )


def _job_key(run_id: str, model: str, task_id: str) -> str:
    return f"{run_id}/{model}/{task_id}"


def _should_skip(out_path: Path, raw_hash: str, force: bool, resume: bool) -> bool:
    if force or not out_path.exists() or not resume:
        return False
    try:
        data = read_json(out_path)
    except Exception:
        return False
    return (
        data.get("raw_output_sha256") == raw_hash
        and data.get("extract_model") == "deepseek-v4-flash-official"
        and data.get("extraction_mode") == "llm_extract_audit_v1"
        and data.get("idea")
        and data.get("visual_description")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM extract and audit selected completed official outputs.")
    parser.add_argument("--manifest", default="config/full400_shards_v2_singlepass/manifest.yaml")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--extract-model", default="deepseek-v4-flash-official")
    parser.add_argument("--models-yaml", default="config/models.yaml")
    parser.add_argument("--workers", type=int, default=2000)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--progress-file", default="final_full_experiment_english/llm_extract_audit_progress.json")
    args = parser.parse_args()

    manifest = _read_yaml(ROOT / args.manifest)
    selected_models = _split_csv(args.models)
    extract_cfg = _load_model_config(ROOT / args.models_yaml, args.extract_model)

    jobs: list[tuple[str, str, str, Path, Path, str]] = []
    skipped = 0
    for shard in manifest.get("shards", []):
        run_id = str(shard.get("run_id"))
        for task_id in [str(x) for x in shard.get("task_ids", [])]:
            for model in selected_models:
                raw_path = ROOT / "data" / "runs" / run_id / "raw_outputs" / model / f"{task_id}.json"
                out_path = ROOT / "data" / "runs" / run_id / "extracted" / model / f"{task_id}.json"
                if not raw_path.exists():
                    jobs.append((run_id, model, task_id, raw_path, out_path, ""))
                    continue
                raw_output = str(read_json(raw_path).get("raw_output") or "")
                raw_hash = hashlib.sha256(raw_output.encode("utf-8")).hexdigest()
                if _should_skip(out_path, raw_hash, args.force, args.resume):
                    skipped += 1
                    continue
                jobs.append((run_id, model, task_id, raw_path, out_path, raw_hash))

    progress_path = ROOT / args.progress_file
    started = time.time()
    lock = threading.Lock()
    done = 0
    by_model_done: Counter[str] = Counter()
    by_model_errors: Counter[str] = Counter()
    by_model_review: Counter[str] = Counter()
    by_model_format: Counter[str] = Counter()
    by_model_content: Counter[str] = Counter()
    recent_errors: list[dict[str, Any]] = []

    def write_progress() -> None:
        elapsed = max(0.001, time.time() - started)
        state = {
            "started_at_epoch": started,
            "elapsed_s": round(elapsed, 2),
            "models": selected_models,
            "extract_model": args.extract_model,
            "total_jobs": len(jobs) + skipped,
            "skipped": skipped,
            "done_jobs": done + skipped,
            "active_jobs": len(jobs),
            "percent": round(100.0 * (done + skipped) / max(1, len(jobs) + skipped), 2),
            "rate_per_s": round(done / elapsed, 3),
            "by_model": {
                model: {
                    "done": by_model_done.get(model, 0),
                    "errors": by_model_errors.get(model, 0),
                    "needs_manual_review": by_model_review.get(model, 0),
                    "format_issue": by_model_format.get(model, 0),
                    "content_issue": by_model_content.get(model, 0),
                }
                for model in selected_models
            },
            "recent_errors": recent_errors[-30:],
        }
        write_json(progress_path, state)

    def run_one(job: tuple[str, str, str, Path, Path, str]) -> dict[str, Any]:
        run_id, model, task_id, raw_path, out_path, raw_hash = job
        if not raw_path.exists():
            return {
                "ok": False,
                "run_id": run_id,
                "model": model,
                "task_id": task_id,
                "error": "missing_raw_output",
                "needs_manual_review": True,
                "format_issue": True,
                "content_issue": False,
            }
        raw_record = read_json(raw_path)
        raw_output = str(raw_record.get("raw_output") or "")
        raw_hash = raw_hash or hashlib.sha256(raw_output.encode("utf-8")).hexdigest()
        parsed, meta = _chat_extract(raw_record, extract_cfg, args.max_retries)
        extracted_record = {
            "run_id": run_id,
            "task_id": raw_record.get("task_id", task_id),
            "task_type": raw_record.get("task_type"),
            "task_subtype": raw_record.get("task_subtype", ""),
            "model_id": raw_record.get("model_id", model),
            "task_input": ((raw_record.get("prompt") or {}).get("user") or raw_record.get("task_input")),
            "raw_output": raw_output,
            "idea": parsed["idea"],
            "core_idea": parsed["idea"],
            "visual_description": parsed["visual_description"],
            "sample_index": raw_record.get("sample_index"),
            "primary_fallback": raw_record.get("primary_fallback", False),
            "generation_missing": raw_record.get("generation_missing", False),
            "token_usage": raw_record.get("token_usage") or {},
            "raw_output_sha256": raw_hash,
            "extraction_mode": "llm_extract_audit_v1",
            "extract_model": meta["extract_model"],
            "extracted_at": now_iso_cn(),
            "extract_attempts": meta["extract_attempts"],
            "extract_last_error": meta["extract_last_error"],
            "extract_response_usage": meta["extract_response_usage"],
            "language": parsed["language"],
            "format_ok": parsed["format_ok"],
            "format_issues": parsed["format_issues"],
            "content_ok": parsed["content_ok"],
            "content_issues": parsed["content_issues"],
            "selected_candidate": parsed["selected_candidate"],
            "needs_manual_review": parsed["needs_manual_review"],
            "extraction_confidence": parsed["confidence"],
            "audit_notes": parsed["audit_notes"],
        }
        write_json(out_path, extracted_record)
        return {
            "ok": meta["extract_last_error"] is None and bool(parsed["idea"]) and bool(parsed["visual_description"]),
            "run_id": run_id,
            "model": model,
            "task_id": task_id,
            "error": meta["extract_last_error"],
            "needs_manual_review": bool(parsed["needs_manual_review"]),
            "format_issue": bool(parsed["format_issues"]) or not parsed["format_ok"],
            "content_issue": bool(parsed["content_issues"]) or not parsed["content_ok"],
        }

    print(
        f"[llm-extract-audit] models={len(selected_models)} jobs={len(jobs)} skipped={skipped} "
        f"workers={args.workers} extract_model={args.extract_model}",
        flush=True,
    )
    print("[llm-extract-audit] selected models:", ",".join(selected_models), flush=True)
    write_progress()
    workers = max(1, min(int(args.workers), max(1, len(jobs))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        with tqdm(total=len(jobs) + skipped, initial=skipped, desc="llm extract+audit", unit="file") as pbar:
            for fut in as_completed(futures):
                row = fut.result()
                with lock:
                    done += 1
                    model = str(row.get("model"))
                    by_model_done[model] += 1
                    if not row.get("ok"):
                        by_model_errors[model] += 1
                        if row.get("error"):
                            recent_errors.append(row)
                    if row.get("needs_manual_review"):
                        by_model_review[model] += 1
                    if row.get("format_issue"):
                        by_model_format[model] += 1
                    if row.get("content_issue"):
                        by_model_content[model] += 1
                    write_progress()
                    error_count = sum(by_model_errors.values())
                    review_count = sum(by_model_review.values())
                pbar.update(1)
                pbar.set_postfix(errors=error_count, review=review_count, refresh=False)

    write_progress()
    print("[llm-extract-audit] done")
    for model in selected_models:
        print(
            f"  {model:<38} done={by_model_done.get(model, 0):>4} "
            f"errors={by_model_errors.get(model, 0):>3} "
            f"review={by_model_review.get(model, 0):>3} "
            f"format={by_model_format.get(model, 0):>3} "
            f"content={by_model_content.get(model, 0):>3}"
        )
    print(f"[llm-extract-audit] progress file: {progress_path}")
    if recent_errors:
        print("[llm-extract-audit] recent errors:")
        for row in recent_errors[-20:]:
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
