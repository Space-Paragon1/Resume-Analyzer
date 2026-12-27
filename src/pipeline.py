# src/pipeline.py
"""The scoring pipeline, independent of any UI.

The Streamlit app and the evaluation scripts both call `score_match`, so a
change to scoring is measured exactly as users will see it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np

from src.chunking import bulletize, chunk_job_description, split_into_sections
from src.jd_classify import requirement_chunks
from src.scoring import compute_section_score, match_jd_to_resume, weighted_overall

# Resume sections that are scored, in display order.
SCORED_SECTIONS: Dict[str, str] = {
    "skills": "Skills",
    "experience": "Experience",
    "projects": "Projects",
}


class TextEmbedder(Protocol):
    def embed(self, texts: List[str]) -> np.ndarray: ...


@dataclass
class MatchAnalysis:
    overall: float  # 0–1
    section_scores: Dict[str, float]  # 0–1; key "resume" when no sections were found
    jd_chunks: List[str]
    jd_kinds: List[str]  # kind of each JD chunk (required, preferred, ...)
    resume_sections: Dict[str, str]
    full_chunks: List[str]
    # (jd_chunk, closest_resume_chunk, similarity), weakest first
    jd_to_best: List[Tuple[str, str, float]] = field(default_factory=list)

    @property
    def overall_100(self) -> float:
        return round(self.overall * 100, 1)


def score_match(
    resume_text: str,
    jd_text: str,
    embedder: TextEmbedder,
    weights: Optional[Dict[str, float]] = None,
    classify_jd: bool = True,
) -> MatchAnalysis:
    """Score how well a resume matches a job description.

    With classify_jd, posting boilerplate (about us, benefits, EEO text) is
    left out and required lines count more than nice-to-haves. Without it,
    every posting line counts equally (the original behaviour).
    """
    sections = split_into_sections(resume_text)
    classified = requirement_chunks(jd_text) if classify_jd else []
    if classified:
        jd_chunks = [c for c, _, _ in classified]
        jd_kinds = [k for _, k, _ in classified]
        jd_weights: Optional[np.ndarray] = np.array([w for _, _, w in classified])
    else:
        jd_chunks = chunk_job_description(jd_text)
        jd_kinds = ["unclassified"] * len(jd_chunks)
        jd_weights = None
    full_chunks = bulletize(sections.get("full", resume_text))

    # Score only the sections the resume actually has. A missing section is
    # left out of the overall score rather than scored with the whole resume.
    # With no recognizable headers at all, the resume is scored as one block.
    section_chunks: Dict[str, List[str]] = {}
    for name in SCORED_SECTIONS:
        text = sections.get(name, "")
        chunks = bulletize(text) if text else []
        if chunks:
            section_chunks[name] = chunks
    if not section_chunks:
        section_chunks = {"resume": full_chunks}

    jd_emb = embedder.embed(jd_chunks)
    section_scores = {
        name: compute_section_score(jd_emb, embedder.embed(chunks), jd_weights)
        for name, chunks in section_chunks.items()
    }
    overall = weighted_overall(section_scores, weights=weights)

    jd_to_best = match_jd_to_resume(jd_chunks, jd_emb, full_chunks, embedder.embed(full_chunks))

    return MatchAnalysis(
        overall=overall,
        section_scores=section_scores,
        jd_chunks=jd_chunks,
        jd_kinds=jd_kinds,
        resume_sections=sections,
        full_chunks=full_chunks,
        jd_to_best=jd_to_best,
    )
