import numpy as np

from src.pipeline import score_match


class BagOfWordsEmbedder:
    """Deterministic stand-in for a sentence-transformer."""

    def embed(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w.strip(".,")) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


JD = """Requirements:
- 3+ years building backend services in Python and PostgreSQL
- Experience deploying services with Docker and Kubernetes
"""

RESUME = """EXPERIENCE
- Built backend services in Python and PostgreSQL for four years
- Deployed services with Docker and Kubernetes on AWS
SKILLS
Python, PostgreSQL, Docker, Kubernetes
"""


def test_score_match_scores_only_present_sections():
    a = score_match(RESUME, JD, BagOfWordsEmbedder())
    assert set(a.section_scores) == {"experience", "skills"}
    assert 0.0 < a.overall <= 1.0
    assert a.jd_to_best and a.jd_to_best[0][2] <= a.jd_to_best[-1][2]


def test_score_match_without_headers_scores_whole_resume():
    flat = RESUME.replace("EXPERIENCE\n", "").replace("SKILLS\n", "")
    a = score_match(flat, JD, BagOfWordsEmbedder())
    assert set(a.section_scores) == {"resume"}


def test_unrelated_resume_scores_lower():
    other = """EXPERIENCE
- Managed a bakery team of six and handled daily inventory orders
SKILLS
Pastry, scheduling, customer service
"""
    e = BagOfWordsEmbedder()
    assert score_match(RESUME, JD, e).overall > score_match(other, JD, e).overall


def test_jd_boilerplate_is_not_scored():
    from src.pipeline import score_match

    jd = (
        "About us\n"
        "We are a friendly company founded in 2010 that loves coffee and great people.\n"
        "Requirements\n"
        "- 3+ years of experience building Python web services\n"
        "- Experience with PostgreSQL and Docker in production\n"
        "Benefits\n"
        "- Competitive salary and generous paid time off\n"
        "We are an equal opportunity employer and value diversity.\n"
    )
    analysis = score_match(RESUME, jd, BagOfWordsEmbedder())
    assert set(analysis.jd_kinds) == {"required"}
    assert not any("coffee" in c or "salary" in c or "equal opportunity" in c for c in analysis.jd_chunks)

    old = score_match("Python developer", jd, BagOfWordsEmbedder(), classify_jd=False)
    assert any("salary" in c for c in old.jd_chunks)


def test_score_match_reports_coverage_and_years():
    from datetime import date

    from src.pipeline import score_match

    jd = """Requirements
- 3+ years of Python and PostgreSQL experience
- Docker and AWS in production"""
    resume = """EXPERIENCE
Backend Engineer, Acme | Jan 2020 - Dec 2023
- Built Python services on PostgreSQL, shipped with Docker to AWS in production"""
    a = score_match(resume, jd, BagOfWordsEmbedder(), today=date(2024, 1, 1))
    assert a.years_required == 3
    assert a.years_found == 4.0
    assert a.years_fit == 1.0
    assert a.coverage.score > 0.8
    assert 0.0 <= a.overall <= 1.0
