"""Fit the three confidence-weighted Bradley–Terry models offline."""

import argparse
import csv
import math
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, pstdev


RESULTS = Path(__file__).resolve().parents[1] / "results"
DIMENSIONS = ("usefulness", "expressiveness", "novelty")
COLUMNS = (
    ["overall_rank", "model", "overall_vci"]
    + [f"{d}_{field}" for d in DIMENSIONS for field in ("rank", "score")]
    + [f"{d}_bt_skill" for d in DIMENSIONS]
    + [f"{d}_z" for d in DIMENSIONS]
    + ["overall_z", "overall_z_rank"]
)


def solve(matrix, rhs):
    """Eliminate the positive definite Newton system in place."""
    n = len(rhs)
    for k in range(n):
        for i in range(k + 1, n):
            factor = matrix[i][k] / matrix[k][k]
            for j in range(k + 1, n):
                matrix[i][j] -= factor * matrix[k][j]
            rhs[i] -= factor * rhs[k]
    for i in reversed(range(n)):
        rhs[i] -= sum(matrix[i][j] * rhs[j] for j in range(i + 1, n))
        rhs[i] /= matrix[i][i]
    return rhs


def fit(models, wins):
    """Newton iterations with a zero-mean Gaussian prior of variance 10."""
    n = len(models)
    theta = [0.0] * n
    for _ in range(40):
        gradient = [0.1 * t for t in theta]
        hessian = [[0.0] * n for _ in models]
        for i in range(n):
            hessian[i][i] = 0.1
        for i, j in combinations(range(n), 2):
            left = wins[models[i], models[j]]
            total = left + wins[models[j], models[i]]
            p = 1 / (1 + math.exp(theta[j] - theta[i]))
            gradient[i] += total * p - left
            gradient[j] -= total * p - left
            curvature = total * p * (1 - p)
            hessian[i][i] += curvature
            hessian[j][j] += curvature
            hessian[i][j] = hessian[j][i] = -curvature
        step = solve(hessian, gradient)
        theta = [t - s for t, s in zip(theta, step)]
        center = mean(theta)
        theta = [t - center for t in theta]
        if max(map(abs, step)) < 1e-6:
            return theta
    raise ValueError("Bradley–Terry fit did not converge")


def rank(rows, key, dest):
    for position, row in enumerate(sorted(rows, key=lambda r: -r[key]), 1):
        row[dest] = position


def leaderboard(judgments):
    wins = {d: Counter() for d in DIMENSIONS}
    models = set()
    for row in judgments:
        a, b = row["presented_a"], row["presented_b"]
        models.update((a, b))
        if row["winner"] == "tie":
            continue
        pair = {"A": (a, b), "B": (b, a)}[row["winner"]]
        wins[row["dimension"]][pair] += float(row["confidence"])

    models = sorted(models)
    rows = [{"model": model} for model in models]
    for d in DIMENSIONS:
        theta = fit(models, wins[d])
        scores = [100 * mean(1 / (1 + math.exp(t - s)) for j, t in enumerate(theta) if i != j)
                  for i, s in enumerate(theta)]
        avg, spread = mean(scores), pstdev(scores)
        for row, skill, score in zip(rows, theta, scores):
            row[d + "_bt_skill"] = skill
            row[d + "_score"] = score
            row[d + "_z"] = (score - avg) / spread
        rank(rows, d + "_score", d + "_rank")
    for row in rows:
        row["overall_vci"] = mean(row[d + "_score"] for d in DIMENSIONS)
        row["overall_z"] = mean(row[d + "_z"] for d in DIMENSIONS)
    rank(rows, "overall_vci", "overall_rank")
    rank(rows, "overall_z", "overall_z_rank")
    return sorted(rows, key=lambda row: row["overall_rank"])


def check(rows):
    with (RESULTS / "leaderboard.csv").open(encoding="utf-8") as f:
        expected = list(csv.DictReader(f))
    for row, ref in zip(rows, expected, strict=True):
        if row["model"] != ref["model"]:
            raise ValueError(f"Model mismatch at rank {row['overall_rank']}")
        for key, value in row.items():
            if key != "model" and abs(value - float(ref[key])) > 1e-8:
                raise ValueError(f"{row['model']} differs in {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check all scores and ranks against the release")
    args = parser.parse_args()
    with (RESULTS / "judgments.csv").open(encoding="utf-8", newline="") as stream:
        rows = leaderboard(csv.DictReader(stream))
    if args.check:
        check(rows)
        print(f"Verified all scores and ranks for {len(rows)} models.")
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
