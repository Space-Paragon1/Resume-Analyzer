"""Metrics for the evaluation set.

Every job has one resume per tier (strong > partial > weak). A good scorer
ranks them in that order for each job, and keeps the tiers apart across jobs,
so one score threshold means the same thing for every posting.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Dict, Iterable, List

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

TIER_RANK = {"strong": 2, "partial": 1, "weak": 0}


def pairwise_accuracy(rows: Iterable[dict]) -> float:
    """Share of same-job resume pairs ranked in the right order (ties count half).

    Each row needs: job_id, tier, score.
    """
    by_job: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_job[r["job_id"]].append(r)

    correct = 0.0
    total = 0
    for items in by_job.values():
        for a, b in combinations(items, 2):
            if TIER_RANK[a["tier"]] == TIER_RANK[b["tier"]]:
                continue
            hi, lo = (a, b) if TIER_RANK[a["tier"]] > TIER_RANK[b["tier"]] else (b, a)
            total += 1
            if hi["score"] > lo["score"]:
                correct += 1
            elif hi["score"] == lo["score"]:
                correct += 0.5
    return correct / total if total else float("nan")


def tier_auc(rows: Iterable[dict], high: str, low: str) -> float:
    """ROC AUC for telling `high`-tier resumes from `low`-tier ones across all jobs."""
    pairs = [(r["score"], 1 if r["tier"] == high else 0) for r in rows if r["tier"] in (high, low)]
    labels = [y for _, y in pairs]
    if len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, [s for s, _ in pairs]))


def summarize(rows: List[dict]) -> dict:
    """All headline metrics for one run."""
    scores = np.array([r["score"] for r in rows])
    ranks = np.array([TIER_RANK[r["tier"]] for r in rows])
    tier_means = {
        t: float(np.mean([r["score"] for r in rows if r["tier"] == t]))
        for t in TIER_RANK
        if any(r["tier"] == t for r in rows)
    }
    by_field: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_field[r.get("field", "?")].append(r)

    return {
        "n_pairs": len(rows),
        "n_jobs": len({r["job_id"] for r in rows}),
        "pairwise_accuracy": pairwise_accuracy(rows),
        "auc_strong_vs_weak": tier_auc(rows, "strong", "weak"),
        "auc_strong_vs_partial": tier_auc(rows, "strong", "partial"),
        "auc_partial_vs_weak": tier_auc(rows, "partial", "weak"),
        "spearman": float(spearmanr(scores, ranks).statistic) if len(rows) > 2 else float("nan"),
        "tier_mean_score": tier_means,
        "pairwise_accuracy_by_field": {
            f: pairwise_accuracy(items) for f, items in sorted(by_field.items())
        },
    }
