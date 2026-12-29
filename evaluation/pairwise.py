"""Inspect a checklist, a judging prompt or the graph behind a comparison."""

import argparse
import gzip
import json
import re
from pathlib import Path

from .prompts import build_pairwise_evaluation_prompt, default_checklist_items
from .tig import derive_pair_clusters, summary_prompt


DATA = Path(__file__).resolve().parents[1] / "data"


def task_rows(filename, task_id):
    path = DATA / filename
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["task_id"] == task_id:
                yield row


def _task_brief(task: dict) -> str:
    parts = []
    if task.get("task_type"):
        family = str(task.get("task_type") or "")
        subtype = str(task.get("task_subtype") or "").strip()
        parts.append(f"Task family: {family}" + (f" / subtype: {subtype}" if subtype else ""))
    if task.get("task_brief"):
        parts.append(str(task["task_brief"]))
    props = task.get("task_properties") or {}
    if props:
        parts.append("Task properties: " + json.dumps(props, ensure_ascii=False))
    if task.get("constraints"):
        parts.append("Constraints: " + str(task["constraints"]))
    return "\n".join(parts).strip()


def novelty_items(profile):
    items = []
    for item in profile["ranked_cliches"][:5]:
        criteria = "; ".join(x.strip() for x in item["detection_criteria"][:2] if x.strip())
        detail = ". ".join(part for part in [item["description"], criteria] if part)
        items.append(
            "Which response more substantially avoids or transforms the task-specific population cliché "
            f"'{item['cliche_name']}'? {detail}".strip()
        )
    items.extend(default_checklist_items("novelty"))
    return items


def inspect_pair(task_id, model_a, model_b, dimension, show):
    responses = {r["model_id"]: r for r in task_rows("responses.jsonl", task_id)}
    if model_a == model_b or not {model_a, model_b} <= responses.keys():
        raise ValueError("Choose one task ID and two distinct models from results/judgments.csv.")
    if dimension == "novelty":
        excluded = sorted([model_a, model_b])
        profile = next(p for p in task_rows("tig/novelty.jsonl.gz", task_id)
                       if p["excluded_models"] == excluded)
        if show in ("clusters", "summary-prompt"):
            graph = next(task_rows("tig/graphs.jsonl.gz", task_id))
            clusters, refs, _, count = derive_pair_clusters(cache=graph, left=model_a, right=model_b)
            # One independently clustered profile carries its original clusters.
            if "clusters" in profile:
                clusters = profile["clusters"]
            if show == "summary-prompt":
                return summary_prompt(graph["task_brief"], clusters)
            return dict(task_id=task_id, excluded_models=excluded, reference_models=refs,
                        reference_responses=count, clusters=clusters, method=profile["method"])
        items = novelty_items(profile)
    else:
        if show in ("clusters", "summary-prompt"):
            raise ValueError("Only novelty uses a Typed Idea Graph.")
        items = next(task_rows("checklists.jsonl", task_id))[dimension]
    if show == "checklist":
        return items

    field = "visual_description" if dimension == "expressiveness" else "core_idea"
    texts = [re.sub(r"[\u4e00-\u9fff]+", "[Chinese text omitted]", responses[m][field].strip())
             for m in (model_a, model_b)]
    return build_pairwise_evaluation_prompt(
        question=_task_brief(next(task_rows("tasks.jsonl", task_id))),
        dimension=dimension, checklist_items=items, response_a=texts[0], response_b=texts[1],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id")
    parser.add_argument("model_a")
    parser.add_argument("model_b")
    parser.add_argument("--dimension", choices=("usefulness", "expressiveness", "novelty"), default="novelty")
    parser.add_argument("--show", choices=("checklist", "prompt", "clusters", "summary-prompt"), default="checklist")
    try:
        result = inspect_pair(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))

