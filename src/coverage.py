# src/coverage.py
"""Requirement coverage: which of the posting's key terms the resume contains.

Works for any field, with no fixed skills list: each required or preferred
line is reduced to its key terms ("Active RN licence and BLS certification"
-> rn, license, bls, certification) and each term is looked up in the
resume. This is the check an applicant tracking system's keyword filter does,
and it complements the embedding score, which knows two texts are about the
same topic but not whether the specific skill or licence is there.

Spelling is normalised (licence/license, organisation/organization) so
British and American resumes match the same postings.

A term that only appears in a list (a Skills section, or a comma-separated
line of keywords) earns partial credit; full credit needs the term in a
sentence describing work, where real experience shows up. Without this,
pasting the posting's keywords into a resume would max out the score.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from src.chunking import split_into_sections

# Words that appear in requirement lines but are not skills.
_GENERIC = set("""
a an the and or of in on at to for with without by from as is are be been being have has had will would can could
should must may might shall do does did done this that these those it its their there here we our you your they them
he she his her who whom which what when where why how than then so such also too very more most less least other
others any all both each either neither every some much many few one two three four five six seven eight nine ten
plus etc e.g eg i.e ie per via within across into onto over under about above below up down out off again further
experience experienced years year yrs yr minimum least ability able strong solid excellent good great proven
demonstrated demonstrable working knowledge understanding familiarity familiar proficiency proficient skill skills
including include includes related relevant similar equivalent comparable preferred required requirement requirements
ideally ideal nice bonus desirable essential desired plus advantage advantageous beneficial highly well level high
new role roles team teams work works working environment environments using use used will you'll we're comfortable
confident capable effective effectively professional quality detail details oriented attention attentive keen
willing willingness eager track record record hands-on hands handson practical background exposure basic advanced
deep broad wide range variety various different multiple fast-paced paced communication communicator communicate
written verbal interpersonal motivated self-motivated self starter starter must-have nice-to-have prior previous
previously current currently least year's job jobs position positions candidate candidates ideally someone person
people things way ways area areas field fields industry industries similar
""".split())

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#./&'-]*")


def normalize_token(tok: str) -> str:
    t = tok.lower().strip(".,;:'\"()-/&")
    t = re.sub(r"'s$", "", t)
    if not t:
        return t
    # British -> American spelling, so either side matches the other.
    t = t.replace("licence", "license").replace("centre", "center").replace("programme", "program")
    t = re.sub(r"isation(s?)$", r"ization\1", t)
    t = re.sub(r"is(e|ed|es|ing)$", r"iz\1", t) if len(t) > 5 else t
    t = re.sub(r"our$", "or", t) if len(t) > 5 else t
    # Plurals: skills -> skill, policies -> policy. Leave short words, "ss" and
    # tech terms ending in "s" that are not plurals (aws, js, kubernetes).
    if len(t) > 4 and t not in ("kubernetes", "analysis", "diagnosis", "basis", "status", "business", "process", "access"):
        if t.endswith("ies"):
            t = t[:-3] + "y"
        elif t.endswith("s") and not t.endswith(("ss", "us", "is")):
            t = t[:-1]
    return t


def tokens(text: str) -> List[str]:
    return [normalize_token(t) for t in _TOKEN.findall(text.lower())]


def key_terms(line: str) -> List[str]:
    """Distinct key terms of one requirement line, in order."""
    out: List[str] = []
    for t in tokens(line):
        if not t or t in _GENERIC or len(t) < 2 or re.fullmatch(r"[\d+.,%$£€]+", t):
            continue
        if t not in out:
            out.append(t)
    return out


# Credit for a term found only in a list rather than in a sentence about work.
# Zero: on the evaluation set any list credit let a weak resume with the
# posting's keywords pasted in outrank genuine partial matches, while scoring
# list-only terms as missing cost almost no ranking accuracy. The app shows
# these terms separately ("listed but not shown in your experience").
LIST_CREDIT = 0.0

_LIST_SEP = re.compile(r"[,;|•·/]")


def _is_list_line(line: str) -> bool:
    """A line of keywords ("Python, SQL, Docker | AWS") rather than a sentence."""
    parts = [p for p in _LIST_SEP.split(line) if p.strip()]
    if len(parts) < 3:
        return False
    avg_words = sum(len(p.split()) for p in parts) / len(parts)
    return avg_words <= 4


def resume_term_sets(resume_text: str) -> Tuple[Set[str], Set[str]]:
    """(terms used in sentences about work, terms that appear only in lists)."""
    sections = split_into_sections(resume_text)
    in_context: Set[str] = set()
    listed: Set[str] = set()
    for name, body in sections.items():
        for line in body.splitlines():
            toks = tokens(line)
            if name == "skills" or _is_list_line(line):
                listed.update(toks)
            else:
                in_context.update(toks)
    return in_context, listed - in_context


@dataclass
class LineCoverage:
    text: str
    kind: str
    found: List[str] = field(default_factory=list)  # used in a sentence about work
    listed: List[str] = field(default_factory=list)  # only in a skills list
    missing: List[str] = field(default_factory=list)
    list_credit: float = LIST_CREDIT

    @property
    def coverage(self) -> float:
        total = len(self.found) + len(self.listed) + len(self.missing)
        if not total:
            return 1.0
        return (len(self.found) + self.list_credit * len(self.listed)) / total


@dataclass
class CoverageResult:
    score: float  # 0-1, weighted share of key terms found
    lines: List[LineCoverage]

    def missing_terms(self, kinds: Tuple[str, ...] = ("required",)) -> List[str]:
        seen: List[str] = []
        for ln in self.lines:
            if ln.kind in kinds:
                for t in ln.missing:
                    if t not in seen:
                        seen.append(t)
        return seen


# How much each kind of posting line counts toward coverage.
COVERAGE_WEIGHTS: Dict[str, float] = {"required": 1.0, "preferred": 0.5, "other": 0.5}


def requirement_coverage(
    resume_text: str,
    jd_lines: List[Tuple[str, str]],
    weights: Dict[str, float] = COVERAGE_WEIGHTS,
    list_credit: float = LIST_CREDIT,
) -> CoverageResult:
    """jd_lines: (text, kind) for each posting line, e.g. from classify_jd."""
    in_context, listed = resume_term_sets(resume_text)
    results: List[LineCoverage] = []
    num = den = 0.0
    for text, kind in jd_lines:
        w = weights.get(kind, 0.0)
        if w <= 0:
            continue
        terms = key_terms(text)
        if not terms:
            continue
        lc = LineCoverage(text, kind, list_credit=list_credit)
        for t in terms:
            if t in in_context:
                lc.found.append(t)
            elif t in listed:
                lc.listed.append(t)
            else:
                lc.missing.append(t)
        results.append(lc)
        num += w * lc.coverage
        den += w
    return CoverageResult(score=num / den if den else 0.0, lines=results)
