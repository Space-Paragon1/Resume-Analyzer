"""Score every pair in the evaluation set and report how well the scorer ranks them.

Usage:
    python evaluation/run_eval.py                          # current default pipeline
    python evaluation/run_eval.py --embedding-model BAAI/bge-base-en-v1.5 --tag bge-base
    python evaluation/run_eval.py --limit 10               # quick check
    python evaluation/run_eval.py --no-jd-classify --tag baseline   # score every JD line equally

Writes per-pair scores and the summary to evaluation/results/<tag>.json, so runs
can be compared and later used to fit score calibration.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import summarize  # noqa: E402
from src.embeddings import DEFAULT_MODEL_NAME, Embedder  # noqa: E402
from src.pipeline import score_match  # noqa: E402

DEFAULT_DATA = ROOT / "evaluation" / "data" / "pairs.jsonl"
RESULTS_DIR = ROOT / "evaluation" / "results"

# The date the resumes' "Present" refers to. The first Haiku set was written as
# if it were early 2024 (its year labels fit that date best), and records from
# later runs carry their own "as_of".
DEFAULT_AS_OF = "2024-01-01"


def job_date(job: dict) -> date:
    return date.fromisoformat(job.get("as_of", DEFAULT_AS_OF))


def load_jobs(path: Path, limit: int | None = None) -> list[dict]:
    with path.open() as f:
        jobs = [json.loads(line) for line in f if line.strip()]
    jobs.sort(key=lambda j: j["id"])
    return jobs[:limit] if limit else jobs


def score_all(jobs: list[dict], embedder, classify_jd: bool = True) -> list[dict]:
    rows = []
    for job in jobs:
        for resume in job["resumes"]:
            analysis = score_match(
                resume["text"], job["jd_text"], embedder, classify_jd=classify_jd, today=job_date(job)
            )
            rows.append({
                "job_id": job["id"],
                "field": job["field"],
                "tier": resume["tier"],
                "score": analysis.overall,
                "semantic": analysis.semantic,
                "coverage": analysis.coverage.score,
                "years_fit": analysis.years_fit,
                "years_required": analysis.years_required,
                "years_found": analysis.years_found,
                "years_true": resume["years_experience"],
                "section_scores": analysis.section_scores,
            })
    return rows


def print_summary(summary: dict, tag: str) -> None:
    print(f"\n== {tag}: {summary['n_jobs']} jobs, {summary['n_pairs']} resume/JD pairs")
    print(f"  pairwise ranking accuracy  {summary['pairwise_accuracy']:.3f}   (same job: strong > partial > weak)")
    print(f"  AUC strong vs weak         {summary['auc_strong_vs_weak']:.3f}   (across all jobs)")
    print(f"  AUC strong vs partial      {summary['auc_strong_vs_partial']:.3f}")
    print(f"  AUC partial vs weak        {summary['auc_partial_vs_weak']:.3f}")
    print(f"  Spearman (score vs tier)   {summary['spearman']:.3f}")
    means = ", ".join(f"{t} {v * 100:.1f}" for t, v in summary["tier_mean_score"].items())
    print(f"  mean score by tier         {means}")
    print("  pairwise accuracy by field:")
    for field, acc in summary["pairwise_accuracy_by_field"].items():
        print(f"    {field:<16} {acc:.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tag", default=None, help="name for the results file")
    parser.add_argument("--limit", type=int, default=None, help="only the first N jobs")
    parser.add_argument("--no-jd-classify", action="store_true", help="score every JD line equally (old behaviour)")
    args = parser.parse_args()

    tag = args.tag or args.embedding_model.split("/")[-1]
    jobs = load_jobs(args.data, args.limit)
    start = time.time()
    rows = score_all(jobs, Embedder(args.embedding_model), classify_jd=not args.no_jd_classify)
    summary = summarize(rows)
    summary["embedding_model"] = args.embedding_model
    summary["jd_classify"] = not args.no_jd_classify
    summary["seconds"] = round(time.time() - start, 1)

    print_summary(summary, tag)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{tag}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)} ({summary['seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
