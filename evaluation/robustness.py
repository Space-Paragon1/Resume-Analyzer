"""Keyword-stuffing check: can a weak resume game the score?

For each job, the weak resume gets a "Skills" line listing every key term from
the posting's requirement lines, the trick people use to get past keyword
filters. A good score should not let that stuffed resume beat the genuine
strong or partial resume for the same job.

Reports, for a range of signal blends, how often the stuffed weak resume
outscores the real strong and partial ones, next to the normal ranking
accuracy, so the blend can be chosen on both.

Usage:
    python evaluation/robustness.py [--embedding-model all-MiniLM-L6-v2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import summarize  # noqa: E402
from evaluation.run_eval import DEFAULT_DATA, job_date, load_jobs  # noqa: E402
from evaluation.tune_weights import SIGNALS, split  # noqa: E402
from src.coverage import key_terms  # noqa: E402
from src.embeddings import DEFAULT_MODEL_NAME, Embedder  # noqa: E402
from src.jd_classify import classify_jd  # noqa: E402
from src.pipeline import score_match  # noqa: E402

BLENDS = [
    {"semantic": 1.0, "coverage": 0.0, "years_fit": 0.0},
    {"semantic": 0.0, "coverage": 1.0, "years_fit": 0.0},
    {"semantic": 0.5, "coverage": 0.5, "years_fit": 0.0},
    {"semantic": 0.45, "coverage": 0.45, "years_fit": 0.1},
    {"semantic": 0.4, "coverage": 0.4, "years_fit": 0.2},
    {"semantic": 0.4, "coverage": 0.5, "years_fit": 0.1},
    {"semantic": 0.35, "coverage": 0.45, "years_fit": 0.2},
]


def stuffed(resume: str, jd_text: str) -> str:
    terms: list[str] = []
    for ln in classify_jd(jd_text):
        if not ln.is_heading and ln.kind in ("required", "preferred"):
            for t in key_terms(ln.text):
                if t not in terms:
                    terms.append(t)
    return f"{resume}\n\nSkills\n{', '.join(terms)}"


def signals(analysis) -> dict:
    return {"semantic": analysis.semantic, "coverage": analysis.coverage.score, "years_fit": analysis.years_fit}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME)
    args = parser.parse_args()

    embedder = Embedder(args.embedding_model)
    rows, stuffed_rows = [], {}
    for job in load_jobs(args.data):
        today = job_date(job)
        by_tier = {r["tier"]: r for r in job["resumes"]}
        for tier, r in by_tier.items():
            a = score_match(r["text"], job["jd_text"], embedder, today=today)
            rows.append({"job_id": job["id"], "field": job["field"], "tier": tier, **signals(a)})
        a = score_match(stuffed(by_tier["weak"]["text"], job["jd_text"]), job["jd_text"], embedder, today=today)
        stuffed_rows[job["id"]] = signals(a)

    _, test = split(rows)
    test_jobs = {r["job_id"] for r in test}

    def blended(sig: dict, w: dict) -> float:
        return sum(w[k] * sig[k] for k in SIGNALS) / (sum(w.values()) or 1.0)

    print(f"{'blend (semantic/coverage/years)':34} {'pairwise':>9} {'P>W':>7} {'stuffed>strong':>15} {'stuffed>partial':>16}")
    for w in BLENDS:
        s = summarize([{**r, "score": blended(r, w)} for r in test])
        beat_strong = beat_partial = 0
        for jid in test_jobs:
            st = blended(stuffed_rows[jid], w)
            real = {r["tier"]: blended(r, w) for r in rows if r["job_id"] == jid}
            beat_strong += st > real["strong"]
            beat_partial += st > real["partial"]
        n = len(test_jobs)
        name = f"{w["semantic"]:.2f} / {w["coverage"]:.2f} / {w["years_fit"]:.2f}"
        print(f"{name:34} {s['pairwise_accuracy']:>9.3f} {s['auc_partial_vs_weak']:>7.3f} "
              f"{beat_strong / n:>15.1%} {beat_partial / n:>16.1%}")
    print(f"\n(test half: {len(test_jobs)} jobs; stuffed = weak resume + every key term from the posting)")
    out = ROOT / "evaluation" / "results" / "robustness.json"
    out.write_text(json.dumps({"rows": rows, "stuffed": stuffed_rows}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
