from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from openpyxl import load_workbook
from tqdm import tqdm

from prompts.generation.abstraction import build_abstraction_prompt
from prompts.generation.adaption import build_adaption_prompt
from prompts.generation.combination import build_combination_prompt
from prompts.generation.transformation import build_transformation_prompt
from src.clients.llm_gateway import LLMGateway
from src.utils.datetime_cn import now_iso_cn
from src.utils.io import list_task_files, read_json, write_json


def _load_models_config(config_path: Path) -> List[Dict[str, Any]]:
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("models", [])


def _get_prompt_for_task(task: Dict[str, Any]) -> Dict[str, str]:
    task_type = task.get("task_type", "")
    if task_type == "abstraction":
        return build_abstraction_prompt(task)
    if task_type == "combination":
        return build_combination_prompt(task)
    if task_type == "transformation":
        return build_transformation_prompt(task)
    if task_type == "adaption":
        return build_adaption_prompt(task)
    raise ValueError(f"Unsupported task_type for now: {task_type}")


_gateway_local = threading.local()


def _thread_gateway() -> LLMGateway:
    gw = getattr(_gateway_local, "gw", None)
    if gw is None:
        gw = LLMGateway()
        _gateway_local.gw = gw
    return gw


def _generate_single_task(
    model: Dict[str, Any],
    task: Dict[str, Any],
    output_root: Path,
    gateway: LLMGateway,
    run_id: Optional[str] = None,
) -> None:
    model_name = model.get("name") or model.get("model_id")
    task_id = task.get("task_id", "")
    prompt = _get_prompt_for_task(task)
    messages = [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"]},
    ]
    resp = gateway.chat(model_config=model, messages=messages)
    raw_output = gateway.extract_text(model_config=model, response=resp)
    token_count = gateway.extract_token_count(model_config=model, response=resp, text=raw_output)
    timestamp = now_iso_cn()
    raw_record: Dict[str, Any] = {
        "task_id": task_id,
        "model_id": model_name,
        "task_input": task,
        "raw_output": raw_output,
        "token_count": token_count,
        "token_usage": resp.get("usage") or {},
        "timestamp": timestamp,
    }
    if run_id:
        raw_record["run_id"] = run_id
    out_path = output_root / model_name / f"{task_id}.json"
    write_json(out_path, raw_record)


def _load_tasks_from_xlsx(xlsx_path: Path, default_task_type: str) -> List[Dict[str, Any]]:
    wb = load_workbook(xlsx_path, data_only=True)
    ws = wb["abstraction_tasks"] if "abstraction_tasks" in wb.sheetnames else wb.active
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    header_idx = {name: i for i, name in enumerate(headers)}
    tasks: List[Dict[str, Any]] = []

    for row in ws.iter_rows(min_row=2, values_only=True):
        task_id = row[header_idx["task_id"]] if "task_id" in header_idx else None
        task_type = row[header_idx["task_type"]] if "task_type" in header_idx else default_task_type
        task_subtype = row[header_idx["task_subtype"]] if "task_subtype" in header_idx else ""
        if not task_id:
            continue
        # difficulty / notes columns are for offline analysis only — omit from task payload
        task_properties: Dict[str, Any] = {}
        for name in headers:
            if not name or name in {"task_id", "task_type", "task_subtype", "difficulty", "notes"}:
                continue
            value = row[header_idx[name]]
            if value is None or value == "":
                continue
            task_properties[name] = str(value)
        constraints = task_properties.get("constraints", "")
        tasks.append(
            {
                "task_id": str(task_id),
                "task_type": str(task_type or default_task_type),
                "task_subtype": str(task_subtype or ""),
                "task_properties": task_properties,
                "constraints": constraints,
            }
        )
    return tasks


def run_generate(
    task_type: str = "abstraction",
    models_config_path: str = "config/models.yaml",
    tasks_root: str = "tasks",
    output_root: str = "data/raw_outputs",
    task_xlsx_path: Optional[str] = None,
    selected_model_names: Optional[List[str]] = None,
    selected_task_ids: Optional[List[str]] = None,
    task_limit: Optional[int] = None,
    max_workers: int = 1,
    run_id: Optional[str] = None,
) -> None:
    models = _load_models_config(Path(models_config_path))
    tasks: List[Dict[str, Any]] = []
    if task_xlsx_path:
        tasks = _load_tasks_from_xlsx(Path(task_xlsx_path), task_type)
    else:
        task_files = list_task_files(Path(tasks_root), task_type)
        if not task_files:
            print(f"No tasks found under {tasks_root}/{task_type}")
            return
        tasks = [read_json(task_path) for task_path in task_files]

    if selected_task_ids:
        selected = set(selected_task_ids)
        tasks = [t for t in tasks if t.get("task_id") in selected]
    if task_limit is not None and task_limit > 0:
        tasks = tasks[:task_limit]

    if not tasks:
        print("No tasks to run after filtering.")
        return

    out_root = Path(output_root)
    jobs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    gateway = LLMGateway()
    for model in models:
        model_name = model.get("name") or model.get("model_id")
        if model.get("run_generation") is False:
            continue
        if selected_model_names and model_name not in selected_model_names:
            continue
        if not gateway.supports_model(model):
            print(f"[generate] skip unsupported model runtime: {model_name}")
            continue
        for task in tasks:
            jobs.append((model, task))

    if not jobs:
        return

    workers = max(1, int(max_workers))

    def _run_job(item: Tuple[Dict[str, Any], Dict[str, Any]]) -> None:
        model, task = item
        model_name = model.get("name") or model.get("model_id")
        task_id = task.get("task_id", "")
        gw = _thread_gateway() if workers > 1 else gateway
        try:
            _generate_single_task(model, task, out_root, gw, run_id=run_id)
        except Exception as e:
            tqdm.write(f"[generate] failed model={model_name} task_id={task_id}: {e}")

    if workers <= 1:
        for model, task in tqdm(
            jobs,
            desc="generate",
            unit="task",
            leave=True,
        ):
            _run_job((model, task))
        return

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run_job, j) for j in jobs]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"generate ({workers} workers)",
            unit="task",
            leave=True,
        ):
            fut.result()
