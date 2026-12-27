"""Measure the JD line classifier against the labeled sections in the eval set.

Each generated posting stores its sections with their true kind, so every
line of jd_text has a known label. Reports per-line accuracy, the confusion
between kinds, and the two numbers that matter for scoring:

- boilerplate dropped: share of about/benefits/EEO lines left out of the score
- requirements kept: share of required/preferred/responsibility lines scored

Usage:
    python evaluation/eval_jd_classifier.py [--data evaluation/data/pairs.jsonl] [--show-errors 20]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.jd_classify import KINDS, SCORE_WEIGHTS, classify_jd  # noqa: E402

DEFAULT_DATA = Path(__file__).parent / "data" / "pairs.jsonl"
BOILERPLATE = {"about", "benefits", "eeo"}
SUBSTANCE = {"required", "preferred", "responsibilities"}


def truth_lines(record: dict) -> list[tuple[str, str, bool]]:
    out = []
    for sec in record["jd_sections"]:
        if sec["heading"].strip():
            out.append((sec["heading"].strip(), sec["kind"], True))
        for line in sec["lines"]:
            if line.strip():
                out.append((line.strip(), sec["kind"], False))
    return out


def evaluate(records: list[dict]) -> dict:
    confusion: Counter = Counter()
    errors = []
    skipped = 0
    for rec in records:
        truth = truth_lines(rec)
        pred = classify_jd(rec["jd_text"])
        if len(truth) != len(pred):
            skipped += 1
            continue
        for (text, true_kind, is_heading), p in zip(truth, pred):
            if is_heading:
                continue
            confusion[(true_kind, p.kind)] += 1
            if true_kind != p.kind:
                errors.append((rec["id"], true_kind, p.kind, text))

    total = sum(confusion.values())
    correct = sum(n for (t, p), n in confusion.items() if t == p)
    boiler = sum(n for (t, _), n in confusion.items() if t in BOILERPLATE)
    boiler_dropped = sum(n for (t, p), n in confusion.items() if t in BOILERPLATE and SCORE_WEIGHTS[p] == 0)
    subst = sum(n for (t, _), n in confusion.items() if t in SUBSTANCE)
    subst_kept = sum(n for (t, p), n in confusion.items() if t in SUBSTANCE and SCORE_WEIGHTS[p] > 0)
    return {
        "postings": len(records) - skipped,
        "skipped_misaligned": skipped,
        "lines": total,
        "accuracy": correct / total if total else 0.0,
        "boilerplate_dropped": boiler_dropped / boiler if boiler else 0.0,
        "requirements_kept": subst_kept / subst if subst else 0.0,
        "confusion": confusion,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--show-errors", type=int, default=15)
    args = parser.parse_args()

    records = [json.loads(line) for line in args.data.open() if line.strip()]
    r = evaluate(records)
    print(f"Postings: {r['postings']} (skipped {r['skipped_misaligned']} misaligned), lines: {r['lines']}")
    print(f"Line accuracy:        {r['accuracy']:.1%}")
    print(f"Boilerplate dropped:  {r['boilerplate_dropped']:.1%}")
    print(f"Requirements kept:    {r['requirements_kept']:.1%}")

    kinds = [k for k in KINDS if any(k in pair for pair in r["confusion"])]
    print("\nConfusion (rows = true, columns = predicted):")
    print(" " * 18 + "".join(f"{k[:8]:>9}" for k in kinds))
    for t in kinds:
        print(f"{t:>18}" + "".join(f"{r['confusion'][(t, p)]:>9}" for p in kinds))

    if args.show_errors and r["errors"]:
        print(f"\nFirst {min(args.show_errors, len(r['errors']))} of {len(r['errors'])} errors:")
        for rid, t, p, text in r["errors"][: args.show_errors]:
            print(f"  {rid} {t} -> {p}: {text[:100]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
