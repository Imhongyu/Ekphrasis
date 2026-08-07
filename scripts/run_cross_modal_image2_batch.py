#!/usr/bin/env python3
"""Render the cross-modal grounding image subset through OpenRouter image2."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST = "outputs/cross_modal_grounding_20260525/render_manifest.json"


def command_for_entry(manifest: dict[str, Any], entry: dict[str, Any], dry_run: bool) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/openrouter_image2_generate.py",
        "--model",
        manifest.get("image_model", "openai/gpt-5.4-image-2"),
        "--image-size",
        entry.get("image_size") or manifest.get("image_size", "1K"),
        "--aspect-ratio",
        entry["aspect_ratio"],
        "--prompt-file",
        entry["prompt_file"],
        "--out",
        entry["out"],
        "--response-json",
        entry["response_json"],
    ]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def run_one(manifest: dict[str, Any], entry: dict[str, Any], dry_run: bool, force: bool) -> dict[str, Any]:
    out = Path(entry["out"])
    response = Path(entry["response_json"])
    if out.exists() and response.exists() and not force:
        return {"case_id": entry["case_id"], "status": "skipped", "returncode": 0}
    out.parent.mkdir(parents=True, exist_ok=True)
    response.parent.mkdir(parents=True, exist_ok=True)
    cmd = command_for_entry(manifest, entry, dry_run)
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    return {
        "case_id": entry["case_id"],
        "status": "ok" if proc.returncode == 0 else "error",
        "returncode": proc.returncode,
        "output": proc.stdout[-4000:],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--limit", type=int, help="Only render the first N pending entries.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    if args.limit is not None:
        entries = entries[: args.limit]

    log_path = manifest_path.parent / ("image2_batch_dryrun_log.jsonl" if args.dry_run else "image2_batch_log.jsonl")
    pending = [entry for entry in entries if args.force or not Path(entry["out"]).exists()]
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "entries_selected": len(entries),
                "pending": len(pending),
                "workers": args.workers,
                "dry_run": args.dry_run,
                "log": str(log_path),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not pending:
        return 0

    failures: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(run_one, manifest, entry, args.dry_run, args.force): entry
            for entry in pending
        }
        with log_path.open("a", encoding="utf-8") as log:
            for idx, future in enumerate(concurrent.futures.as_completed(future_map), 1):
                result = future.result()
                log.write(json.dumps(result, ensure_ascii=False) + "\n")
                log.flush()
                print(f"[{idx}/{len(pending)}] {result['status']} {result['case_id']}", flush=True)
                if result["returncode"] != 0:
                    failures.append(result)
                    if not args.continue_on_error:
                        break
    if failures:
        print(f"{len(failures)} failures; see {log_path}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
