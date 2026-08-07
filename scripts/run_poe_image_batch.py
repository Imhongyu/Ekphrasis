#!/usr/bin/env python3
"""Render a small image batch through Poe Responses API."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any

import requests


DEFAULT_ENDPOINT = "https://api.poe.com/v1/responses"
DEFAULT_MANIFEST = "outputs/cross_modal_grounding_20260525/render_manifest.json"
DEFAULT_OUTPUT_DIR = "outputs/poe_image_batch_20260525"

RISKY_PROMPT_TERMS = (
    "barbed",
    "blood",
    "crimson liquid",
    "corpse",
    "death",
    "gun",
    "knife",
    "wound",
    "hateful",
    "violence",
    "violent",
    "crushing",
    "puncturing",
)


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def pick_entries(
    manifest: dict[str, Any],
    limit: int,
    safe_filter: bool,
    case_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    entries = list(manifest["entries"])
    if case_ids:
        by_case = {str(entry.get("case_id")): entry for entry in entries}
        missing = sorted(case_ids - set(by_case))
        if missing:
            raise SystemExit(f"Unknown case_id(s): {', '.join(missing)}")
        return [by_case[case_id] for case_id in sorted(case_ids)]

    selected: list[dict[str, Any]] = []
    seen_tasks: set[str] = set()

    def is_ok(entry: dict[str, Any]) -> bool:
        if not safe_filter:
            return True
        text = (
            Path(entry["prompt_file"]).read_text(encoding="utf-8", errors="ignore")
            + "\n"
            + str(entry.get("core_idea") or "")
            + "\n"
            + str(entry.get("visual_description") or "")
        ).lower()
        return not any(term in text for term in RISKY_PROMPT_TERMS)

    for entry in entries:
        task_id = str(entry.get("task_id") or "")
        if task_id in seen_tasks or not is_ok(entry):
            continue
        selected.append(entry)
        seen_tasks.add(task_id)
        if len(selected) >= limit:
            return selected
    for entry in entries:
        if entry in selected or not is_ok(entry):
            continue
        selected.append(entry)
        if len(selected) >= limit:
            return selected
    return selected


def image_bytes_from_response(payload: Any) -> bytes | None:
    if not isinstance(payload, dict):
        return None
    for item in payload.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "image_generation_call" and isinstance(item.get("result"), str):
            return base64.b64decode(item["result"])
    return None


def usage_summary(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
        usage = payload["usage"]
        output_details = usage.get("output_tokens_details") or {}
        return {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "image_tokens": output_details.get("image_tokens"),
            "text_tokens": output_details.get("text_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
    return {}


def render_one(
    entry: dict[str, Any],
    api_key: str,
    output_dir: Path,
    endpoint: str,
    poe_model: str,
    force: bool,
) -> dict[str, Any]:
    case_id = entry["case_id"]
    prompt = Path(entry["prompt_file"]).read_text(encoding="utf-8")
    case_dir = output_dir / entry["task_type"] / entry["task_id"]
    image_path = case_dir / f"{entry['model_id']}.png"
    response_path = case_dir / f"{entry['model_id']}.json"
    if image_path.exists() and response_path.exists() and not force:
        payload = json.loads(response_path.read_text(encoding="utf-8"))
        return {
            "case_id": case_id,
            "status": "skipped",
            "image_path": str(image_path),
            "response_path": str(response_path),
            **usage_summary(payload),
        }

    case_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    response = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": poe_model,
            "input": prompt,
        },
        timeout=300,
    )
    elapsed = time.time() - started
    try:
        payload: Any = response.json()
    except Exception:
        payload = {"raw_text": response.text}
    response_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    image_bytes = image_bytes_from_response(payload)
    if image_bytes:
        image_path.write_bytes(image_bytes)
    return {
        "case_id": case_id,
        "status": "ok" if response.ok and image_bytes else "error",
        "http_status": response.status_code,
        "elapsed_seconds": round(elapsed, 2),
        "poe_model": poe_model,
        "resolved_model": payload.get("model") if isinstance(payload, dict) else None,
        "task_type": entry.get("task_type"),
        "task_id": entry.get("task_id"),
        "subject_model": entry.get("model_id"),
        "image_path": str(image_path) if image_bytes else None,
        "response_path": str(response_path),
        **usage_summary(payload),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--poe-model", default="nano-banana")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case-id", action="append", default=[], help="Render only this case_id; repeatable.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-safe-filter", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    env = load_env(Path(args.env_file))
    api_key = env.get("POE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(f"POE_API_KEY is missing in {args.env_file}")

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = pick_entries(
        manifest,
        args.limit,
        safe_filter=not args.no_safe_filter,
        case_ids=set(args.case_id) if args.case_id else None,
    )
    log_path = output_dir / "poe_batch_summary.jsonl"

    print(
        json.dumps(
            {
                "manifest": args.manifest,
                "selected": len(entries),
                "poe_model": args.poe_model,
                "workers": args.workers,
                "output_dir": str(output_dir),
                "safe_filter": not args.no_safe_filter,
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(render_one, entry, api_key, output_dir, args.endpoint, args.poe_model, args.force)
            for entry in entries
        ]
        with log_path.open("a", encoding="utf-8") as log:
            for idx, future in enumerate(concurrent.futures.as_completed(futures), 1):
                result = future.result()
                results.append(result)
                log.write(json.dumps(result, ensure_ascii=False) + "\n")
                log.flush()
                print(f"[{idx}/{len(entries)}] {result['status']} {result['case_id']}", flush=True)

    summary_path = output_dir / "poe_batch_summary.json"
    summary = {
        "results": sorted(results, key=lambda x: x["case_id"]),
        "total_tokens": sum(int(r.get("total_tokens") or 0) for r in results),
        "image_tokens": sum(int(r.get("image_tokens") or 0) for r in results),
        "ok_count": sum(1 for r in results if r.get("status") in {"ok", "skipped"}),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if summary["ok_count"] == len(entries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
