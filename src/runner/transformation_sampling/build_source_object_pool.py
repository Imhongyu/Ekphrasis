from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set


@dataclass(frozen=True)
class ThingRow:
    word: str
    unique_id: str
    wordnet_id: str
    categories: List[str]


ABSTRACT_OR_HARD_WORDS: Set[str] = {
    "atom",
    "gene",
    "dna",
    "rna",
    "molecule",
    "electron",
    "proton",
    "neutron",
    "quark",
    "genome",
    "chromosome",
}


SENSITIVE_KEYWORDS: Set[str] = {
    "gun",
    "pistol",
    "rifle",
    "shotgun",
    "sniper",
    "revolver",
    "grenade",
    "missile",
    "bomb",
    "nuke",
    "nuclear",
    "landmine",
    "bazooka",
    "molotov",
}


def _split_categories(raw: str) -> List[str]:
    return [c.strip().lower() for c in str(raw or "").split(",") if c.strip()]


def _is_filtered_word(word: str) -> bool:
    w = word.strip().lower()
    if not w:
        return True
    if w in ABSTRACT_OR_HARD_WORDS:
        return True
    for tok in SENSITIVE_KEYWORDS:
        if tok in w:
            return True
    return False


def _read_things_rows(tsv_path: Path) -> List[ThingRow]:
    out: List[ThingRow] = []
    with tsv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            word = str(r.get("Word") or "").strip()
            cats = _split_categories(r.get("Top-down Category (manual selection)") or "")
            if not word or not cats:
                continue
            if _is_filtered_word(word):
                continue
            out.append(
                ThingRow(
                    word=word,
                    unique_id=str(r.get("uniqueID") or "").strip(),
                    wordnet_id=str(r.get("WordNet ID") or "").strip(),
                    categories=cats,
                )
            )
    return out


def run_build_transformation_source_object_pool(
    *,
    input_tsv_path: Path,
    output_tsv_path: Path,
    report_json_path: Path,
    seed: int = 42,
    min_per_category: int = 5,
    max_per_category: int = 6,
    target_total: int = 150,
) -> None:
    if max_per_category < min_per_category:
        raise ValueError("max_per_category must be >= min_per_category")

    rows = _read_things_rows(input_tsv_path)
    if not rows:
        raise ValueError(f"No usable rows in {input_tsv_path}")

    by_category: Dict[str, List[ThingRow]] = {}
    for row in rows:
        for c in row.categories:
            by_category.setdefault(c, []).append(row)

    categories = sorted(by_category.keys())
    rng = random.Random(seed)
    for c in categories:
        rng.shuffle(by_category[c])

    baseline_total = len(categories) * min_per_category
    extra_slots = max(0, target_total - baseline_total)
    extra_capable = [c for c in categories if len(by_category[c]) >= max_per_category]
    rng.shuffle(extra_capable)
    extra_set = set(extra_capable[:extra_slots])
    target_by_cat = {c: min_per_category + (1 if c in extra_set else 0) for c in categories}

    chosen_rows: List[Dict[str, Any]] = []
    used_words: Set[str] = set()
    coverage: Dict[str, Dict[str, int]] = {}

    for c in categories:
        need = target_by_cat[c]
        got = 0
        for row in by_category[c]:
            w = row.word.lower()
            if w in used_words:
                continue
            chosen_rows.append(
                {
                    "word": row.word,
                    "category": c,
                }
            )
            used_words.add(w)
            got += 1
            if got >= need:
                break
        coverage[c] = {"target": need, "sampled": got, "available": len(by_category[c]), "shortage": max(0, need - got)}

    output_tsv_path.parent.mkdir(parents=True, exist_ok=True)
    with output_tsv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            delimiter="\t",
            fieldnames=[
                "object_id",
                "word",
                "category",
            ],
        )
        w.writeheader()
        for i, row in enumerate(chosen_rows, start=1):
            w.writerow({"object_id": f"tr_obj_{i:03d}", **row})

    report = {
        "input_tsv": str(input_tsv_path),
        "output_tsv": str(output_tsv_path),
        "seed": seed,
        "category_count": len(categories),
        "target_total": target_total,
        "sampled_total": len(chosen_rows),
        "min_per_category": min_per_category,
        "max_per_category": max_per_category,
        "coverage_by_category": coverage,
        "filters": {
            "abstract_or_hard_words": sorted(ABSTRACT_OR_HARD_WORDS),
            "sensitive_keywords": sorted(SENSITIVE_KEYWORDS),
        },
    }
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

