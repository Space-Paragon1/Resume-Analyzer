"""Choose how semantic, coverage and years combine into the overall score.

Reads the per-pair signals that run_eval.py saved, tries a grid of weights on
half the jobs (even-numbered) and reports the best weights on the other half,
so the reported numbers are not fitted to the jobs they are measured on.

Usage:
    python evaluation/tune_weights.py evaluation/results/<tag>.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import summarize  # noqa: E402

SIGNALS = ("semantic", "coverage", "years_fit")


def blend(rows: list[dict], w: dict[str, float]) -> list[dict]:
    total = sum(w.values()) or 1.0
    return [{**r, "score": sum(w[k] * r[k] for k in SIGNALS) / total} for r in rows]


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    dev = [r for r in rows if int(r["job_id"].split("-")[1]) % 2 == 0]
    test = [r for r in rows if int(r["job_id"].split("-")[1]) % 2 == 1]
    return dev, test


def objective(summary: dict) -> float:
    # Within-job ranking matters most: it's what a user comparing resumes for
    # one job sees. The weakest of the three cross-job AUCs breaks ties, so a
    # blend can't win by separating one pair of tiers at the others' expense.
    worst_auc = min(summary["auc_strong_vs_weak"], summary["auc_strong_vs_partial"], summary["auc_partial_vs_weak"])
    return summary["pairwise_accuracy"] + 0.25 * worst_auc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.results.read_text())["rows"]
    dev, test = split(rows)

    grid = [x / 20 for x in range(21)]
    candidates = [
        {"semantic": a, "coverage": b, "years_fit": c}
        for a, b, c in itertools.product(grid, grid, grid)
        if abs(a + b + c - 1.0) < 1e-9
    ]
    best = max(candidates, key=lambda w: objective(summarize(blend(dev, w))))

    def show(name: str, w: dict) -> None:
        for label, part in (("dev", dev), ("test", test)):
            s = summarize(blend(part, w))
            print(
                f"{name:22} {label:4}  pairwise {s['pairwise_accuracy']:.3f}  "
                f"S>W {s['auc_strong_vs_weak']:.3f}  S>P {s['auc_strong_vs_partial']:.3f}  "
                f"P>W {s['auc_partial_vs_weak']:.3f}  rho {s['spearman']:.3f}"
            )

    show("semantic only", {"semantic": 1, "coverage": 0, "years_fit": 0})
    show("coverage only", {"semantic": 0, "coverage": 1, "years_fit": 0})
    show("years only", {"semantic": 0, "coverage": 0, "years_fit": 1})
    show(f"best {best}", best)
    return 0


if __name__ == "__main__":
    sys.exit(main())
