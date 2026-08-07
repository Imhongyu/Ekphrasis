import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml
from tqdm import tqdm

from prompts.checklist.expressiveness import (
    build_expressiveness_checklist_format_prompt,
    build_expressiveness_checklist_generation_prompt,
)
from prompts.checklist.novelty import (
    build_novelty_checklist_format_prompt,
    build_novelty_checklist_generation_prompt,
)
from prompts.checklist.usefulness import (
    build_usefulness_checklist_format_prompt,
    build_usefulness_checklist_generation_prompt,
)
from src.clients.llm_gateway import LLMGateway
from src.utils.io import list_task_files, read_json, write_json


PromptBuilder = Callable[[Dict[str, Any]], Dict[str, str]]
FormatPromptBuilder = Callable[[Dict[str, Any], str], Dict[str, str]]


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


def _merge_task_with_checklist(
    *,
    source_task: Dict[str, Any],
    dimension: str,
    checklist_payload: Dict[str, Any],
    existing_merged: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if existing_merged:
        merged = dict(existing_merged)
    else:
        merged = dict(source_task)
    for key, value in source_task.items():
        if key != "checklists":
            merged[key] = value

    checklists = dict(merged.get("checklists") or {})
    if dimension == "usefulness":
        checklists[dimension] = {
            "usefulness_checklist": checklist_payload.get("usefulness_checklist", []),
        }
    elif dimension == "expressiveness":
        checklists[dimension] = {
            "expressiveness_checklist": checklist_payload.get("expressiveness_checklist", []),
        }
    elif dimension == "novelty":
        checklists[dimension] = {
            "novelty_checklist": checklist_payload.get("novelty_checklist", []),
        }
    else:
        checklists[dimension] = checklist_payload
    merged["checklists"] = checklists
    return merged


def _validate_checklist_payload(dimension: str, payload: Dict[str, Any]) -> None:
    if dimension == "usefulness":
        if "usefulness_checklist" not in payload:
            raise ValueError("Missing usefulness_checklist in JSON")
        return
    if dimension == "expressiveness":
        if "expressiveness_checklist" not in payload:
            raise ValueError("Missing expressiveness_checklist in JSON")
        return
    if dimension == "novelty":
        if "novelty_checklist" not in payload:
            raise ValueError("Missing novelty_checklist in JSON")
        return
    raise ValueError(f"Unknown checklist dimension: {dimension}")


_checklist_gateway_local = threading.local()


def _checklist_thread_gateway() -> LLMGateway:
    gw = getattr(_checklist_gateway_local, "gw", None)
    if gw is None:
        gw = LLMGateway()
        _checklist_gateway_local.gw = gw
    return gw


def _chat_text(gateway: LLMGateway, model_cfg: Dict[str, Any], prompt: Dict[str, str]) -> str:
    messages = [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"]},
    ]
    resp = gateway.chat(model_config=model_cfg, messages=messages)
    return gateway.extract_text(model_config=model_cfg, response=resp)


def _run_one_checklist_task(
    *,
    task: Dict[str, Any],
    dimension: str,
    model_cfg: Dict[str, Any],
    out_root: Path,
    gateway: LLMGateway,
    generation_prompt_builder: PromptBuilder,
    format_prompt_builder: FormatPromptBuilder,
) -> None:
    task_id = task.get("task_id", "")
    if not task_id:
        return

    out_path = out_root / f"{task_id}.json"
    existing = read_json(out_path) if out_path.exists() else None

    generation_prompt = generation_prompt_builder(task)
    draft_text = _chat_text(gateway, model_cfg, generation_prompt)

    format_prompt = format_prompt_builder(task, draft_text)
    formatted_text = _chat_text(gateway, model_cfg, format_prompt)
    payload = _parse_json_from_llm(formatted_text)
    _validate_checklist_payload(dimension, payload)

    merged = _merge_task_with_checklist(
        source_task=task,
        dimension=dimension,
        checklist_payload=payload,
        existing_merged=existing,
    )
    write_json(out_path, merged)


def _load_tasks(
    *,
    task_type: str,
    tasks_root: str,
    task_xlsx_path: Optional[str],
    task_limit: Optional[int],
) -> List[Dict[str, Any]]:
    if task_xlsx_path:
        from src.runner.generate import _load_tasks_from_xlsx

        tasks = _load_tasks_from_xlsx(Path(task_xlsx_path), task_type)
    else:
        paths = list_task_files(Path(tasks_root), task_type)
        if not paths:
            print(f"No tasks under {tasks_root}/{task_type}")
            return []
        tasks = [read_json(p) for p in paths]

    if task_limit is not None and task_limit > 0:
        tasks = tasks[:task_limit]
    return tasks


def _run_checklist_dimension(
    *,
    dimension: str,
    generation_prompt_builder: PromptBuilder,
    format_prompt_builder: FormatPromptBuilder,
    task_type: str = "abstraction",
    models_config_path: str = "config/models.yaml",
    tasks_root: str = "tasks",
    task_xlsx_path: Optional[str] = None,
    output_tasks_root: str = "tasks_with_checklists",
    model_name: str = "gpt-5-mini-openrouter",
    task_limit: Optional[int] = None,
    max_workers: int = 1,
) -> None:
    tasks = _load_tasks(
        task_type=task_type,
        tasks_root=tasks_root,
        task_xlsx_path=task_xlsx_path,
        task_limit=task_limit,
    )
    if not tasks:
        return

    models = _load_models_config(Path(models_config_path))
    model_cfg = next((m for m in models if (m.get("name") or m.get("model_id")) == model_name), None)
    if not model_cfg:
        raise ValueError(f"Model not found in config: {model_name}")

    gateway = LLMGateway()
    if not gateway.supports_model(model_cfg):
        raise ValueError(f"No runtime for model: {model_name}")

    out_root = Path(output_tasks_root) / task_type
    workers = max(1, int(max_workers))

    def _run(task: Dict[str, Any]) -> None:
        task_id = task.get("task_id", "")
        if not task_id:
            return
        gw = _checklist_thread_gateway() if workers > 1 else gateway
        try:
            _run_one_checklist_task(
                task=task,
                dimension=dimension,
                model_cfg=model_cfg,
                out_root=out_root,
                gateway=gw,
                generation_prompt_builder=generation_prompt_builder,
                format_prompt_builder=format_prompt_builder,
            )
        except Exception as e:
            tqdm.write(f"[checklist:{dimension}] failed task_id={task_id}: {e}")

    if workers <= 1:
        for task in tqdm(
            tasks,
            desc=f"checklist {dimension} [{model_name}]",
            unit="task",
            leave=True,
        ):
            _run(task)
        return

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run, t) for t in tasks]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"checklist {dimension} [{model_name}] ({workers} workers)",
            unit="task",
            leave=True,
        ):
            fut.result()


def run_checklist_usefulness(
    task_type: str = "abstraction",
    models_config_path: str = "config/models.yaml",
    tasks_root: str = "tasks",
    task_xlsx_path: Optional[str] = None,
    output_tasks_root: str = "tasks_with_checklists",
    model_name: str = "gpt-5-mini-openrouter",
    task_limit: Optional[int] = None,
    max_workers: int = 1,
) -> None:
    _run_checklist_dimension(
        dimension="usefulness",
        generation_prompt_builder=build_usefulness_checklist_generation_prompt,
        format_prompt_builder=build_usefulness_checklist_format_prompt,
        task_type=task_type,
        models_config_path=models_config_path,
        tasks_root=tasks_root,
        task_xlsx_path=task_xlsx_path,
        output_tasks_root=output_tasks_root,
        model_name=model_name,
        task_limit=task_limit,
        max_workers=max_workers,
    )


def run_checklist_expressiveness(
    task_type: str = "abstraction",
    models_config_path: str = "config/models.yaml",
    tasks_root: str = "tasks",
    task_xlsx_path: Optional[str] = None,
    output_tasks_root: str = "tasks_with_checklists",
    model_name: str = "gpt-5-mini-openrouter",
    task_limit: Optional[int] = None,
    max_workers: int = 1,
) -> None:
    _run_checklist_dimension(
        dimension="expressiveness",
        generation_prompt_builder=build_expressiveness_checklist_generation_prompt,
        format_prompt_builder=build_expressiveness_checklist_format_prompt,
        task_type=task_type,
        models_config_path=models_config_path,
        tasks_root=tasks_root,
        task_xlsx_path=task_xlsx_path,
        output_tasks_root=output_tasks_root,
        model_name=model_name,
        task_limit=task_limit,
        max_workers=max_workers,
    )


def run_checklist_novelty(
    task_type: str = "abstraction",
    models_config_path: str = "config/models.yaml",
    tasks_root: str = "tasks",
    task_xlsx_path: Optional[str] = None,
    output_tasks_root: str = "tasks_with_checklists",
    model_name: str = "gpt-5-mini-openrouter",
    task_limit: Optional[int] = None,
    max_workers: int = 1,
) -> None:
    _run_checklist_dimension(
        dimension="novelty",
        generation_prompt_builder=build_novelty_checklist_generation_prompt,
        format_prompt_builder=build_novelty_checklist_format_prompt,
        task_type=task_type,
        models_config_path=models_config_path,
        tasks_root=tasks_root,
        task_xlsx_path=task_xlsx_path,
        output_tasks_root=output_tasks_root,
        model_name=model_name,
        task_limit=task_limit,
        max_workers=max_workers,
    )
