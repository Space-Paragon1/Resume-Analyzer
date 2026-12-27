# src/jd_classify.py
"""Label each line of a job description by what it is.

Real postings mix requirements with boilerplate: an "About us" blurb,
benefits, salary, how to apply, equal-opportunity text. Scored as if they were
requirements, those lines drag every resume's score down and show up as
"gaps". This module tags each line so scoring can weight the real
requirements and skip the rest.

Kinds: about, responsibilities, required, preferred, benefits, eeo, other.
The label comes from the section heading the line sits under, and the line's
own wording can override it (an EEO sentence at the bottom of a "Benefits"
section, or "nice to have" inside "Requirements").
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

KINDS = ("about", "responsibilities", "required", "preferred", "benefits", "eeo", "other")

# How much each kind counts in the score. Zero means the line is not scored.
SCORE_WEIGHTS = {
    "required": 1.0,
    "responsibilities": 0.6,
    "preferred": 0.5,
    "other": 0.5,
    "about": 0.0,
    "benefits": 0.0,
    "eeo": 0.0,
}

# Heading patterns, checked in this order (first match wins). "preferred" is
# checked before "required" so "Preferred qualifications" is not read as a
# requirement, and "about" last because "About the role" is responsibilities.
_HEADING_RULES: List[Tuple[str, re.Pattern]] = [
    ("eeo", re.compile(r"equal (employment )?opportunit|\beeo\b|diversity|inclusion|accommodat|legal|disclaimer")),
    ("benefits", re.compile(
        r"benefit|perk|what we offer|we offer|compensation|salary|\bpay\b|pay range|rewards|"
        r"how to apply|to apply|application|why (join|work)|what's in it|in return|package"
    )),
    ("preferred", re.compile(r"prefer|nice[- ]to[- ]have|bonus|\bplus\b|desir|good to have|extra credit|ideal(ly)?")),
    ("required", re.compile(
        r"require|qualificat|must[- ]have|you have|you'll (have|bring)|you will (have|bring)|what you (bring|need|have)|"
        r"who you are|skills|experience|essential|competenc|criteria|about you|looking for|you bring|you are|"
        r"education|licen[cs]|certific"
    )),
    ("responsibilities", re.compile(
        r"responsib|duties|what you('ll| will) do|the role|your role|role overview|day[- ]to[- ]day|"
        r"what you('ll| will) be doing|the job|key tasks|accountabilit|the opportunity|position (summary|overview)|"
        r"job (summary|description|purpose)|in this role|you will"
    )),
    ("about", re.compile(r"about|who we are|our (company|team|mission|story)|the company|company overview|our culture|overview")),
]

# Line-level signals that override the section's kind.
_EEO_LINE = re.compile(
    r"equal (employment )?opportunit|regardless of|without regard to|\bdiscriminat|"
    r"reasonable accommodat|protected (veteran|characteristic|status)|e-verify|affirmative action|"
    r"encourage (applications|applicants) from|underrepresented|we celebrate diversity|"
    r"race, |gender identity|sexual orientation",
    re.I,
)
_BENEFITS_LINE = re.compile(
    r"salary|per (year|annum|hour)|\bpto\b|paid (time off|leave|holiday)|annual leave|health (insurance|plan|cover)|"
    r"dental|vision|401\(?k|pension|retirement plan|stock options|equity|bonus scheme|wellness|"
    r"parental leave|to apply|apply (now|by|via|online|with|through)|send (your|a) (cv|resume)|closing date|"
    r"[$£€₹₦]\s?\d|\b\d{2,3}(,\d{3}|k)\b.*\b(usd|gbp|eur|cad|aud|inr|ngn|kes|sgd)\b",
    re.I,
)
_PREFERRED_LINE = re.compile(r"\b(preferred|nice to have|is a plus|are a plus|a bonus|bonus points|desirable|ideally)\b", re.I)
_REQUIRED_LINE = re.compile(
    r"\b(\d+\+?\s*(years|yrs)|required|must (have|be|hold)|minimum of|proficien|degree in|"
    r"licen[cs]e|certifi|experience (with|in))\b",
    re.I,
)
_RESPONSIBILITY_LINE = re.compile(r"^(you('ll| will)|in this role|as (a|an|our) |the (successful )?candidate will|responsible for)", re.I)
_ABOUT_LINE = re.compile(
    r"^(we('re| are)|our |founded|at [A-Z]|headquartered|join (us|our)|[A-Z][\w&.-]+ (is|was|builds|makes|provides|helps))"
    r"|\bwe (supply|design|build|make|serve|provide|help|employ|operate|run)\b|\bour (mission|customers|clients|team)\b"
)

_BULLET = re.compile(r"^\s*(?:[-*•·▪◦‣–—]|\d+[.)]|[a-z][.)])\s+")


@dataclass
class JDLine:
    text: str  # without bullet characters
    kind: str
    is_heading: bool = False

    @property
    def weight(self) -> float:
        return 0.0 if self.is_heading else SCORE_WEIGHTS[self.kind]


def _heading_kind(text: str) -> Optional[str]:
    t = text.lower().strip().rstrip(":").strip()
    for kind, pattern in _HEADING_RULES:
        if pattern.search(t):
            return kind
    return None


def _looks_like_heading(raw: str, text: str) -> bool:
    if _BULLET.match(raw) or not text:
        return False
    words = text.split()
    if len(words) > 8:
        return False
    if text.endswith(":"):
        return True
    if text.endswith((".", ",", ";")):
        return False
    letters = [c for c in text if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return True
    # Title-case or a short phrase that matches a known heading.
    return _heading_kind(text) is not None and len(words) <= 6


def _line_override(text: str, section_kind: Optional[str]) -> Optional[str]:
    if _EEO_LINE.search(text):
        return "eeo"
    if _BENEFITS_LINE.search(text) and not _REQUIRED_LINE.search(text):
        return "benefits"
    if section_kind in ("required", "responsibilities", "other", None) and _PREFERRED_LINE.search(text):
        return "preferred"
    return None


def _line_kind_without_section(text: str, at_top: bool) -> str:
    """Kind for a line with no recognised heading above it.

    at_top: no recognised section has started yet. Postings open with the
    company intro, often under a heading that is just the company's name.
    """
    if _REQUIRED_LINE.search(text):
        return "required"
    if _RESPONSIBILITY_LINE.search(text):
        return "responsibilities"
    if at_top or _ABOUT_LINE.search(text):
        return "about"
    return "other"


def classify_jd(jd_text: str) -> List[JDLine]:
    """Return one JDLine per non-empty line of the posting, in order."""
    out: List[JDLine] = []
    section_kind: Optional[str] = None
    seen_known_section = False
    for raw in jd_text.splitlines():
        if not raw.strip():
            continue
        text = _BULLET.sub("", raw).strip()

        # "Requirements: 5+ years of ..." -> heading and content on one line.
        inline = re.match(r"^([A-Z][^:]{1,40}):\s+(.{20,})$", text)
        if inline and not _BULLET.match(raw):
            kind = _heading_kind(inline.group(1))
            if kind:
                section_kind = kind
                seen_known_section = True
                body = inline.group(2)
                out.append(JDLine(text, _line_override(body, kind) or kind))
                continue

        if _looks_like_heading(raw, text):
            kind = _heading_kind(text)
            # An unrecognised heading (e.g. the job title) starts a section
            # whose lines are classified on their own.
            section_kind = kind
            seen_known_section = seen_known_section or kind is not None
            out.append(JDLine(text, kind or "other", is_heading=True))
            continue

        kind = _line_override(text, section_kind)
        if kind is None:
            if section_kind is None or section_kind == "other":
                kind = _line_kind_without_section(text, at_top=not seen_known_section)
            elif section_kind == "about" and (_REQUIRED_LINE.search(text) or _RESPONSIBILITY_LINE.search(text)):
                # "About the role" paragraphs often describe the work itself.
                kind = "required" if _REQUIRED_LINE.search(text) else "responsibilities"
            else:
                kind = section_kind
        out.append(JDLine(text, kind))
    return out


def requirement_chunks(jd_text: str, min_chars: int = 25) -> List[Tuple[str, str, float]]:
    """(chunk, kind, weight) for every scorable piece of the posting.

    Lines with zero weight (about, benefits, EEO) and headings are dropped, as
    are fragments shorter than min_chars outside required/preferred sections.
    Consecutive short lines of the same kind (a bare skills list: "SQL",
    "Docker", ...) are joined so they are not lost as too-short chunks.
    Long prose lines are split into sentences.
    """
    lines = [ln for ln in classify_jd(jd_text) if ln.weight > 0]

    grouped: List[Tuple[str, str]] = []
    for ln in lines:
        if grouped and len(ln.text) < 35 and grouped[-1][1] == ln.kind and len(grouped[-1][0]) < 120:
            grouped[-1] = (f"{grouped[-1][0]}; {ln.text}", ln.kind)
        else:
            grouped.append((ln.text, ln.kind))

    chunks: List[Tuple[str, str, float]] = []
    for text, kind in grouped:
        pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if len(text) > 220 else [text]
        for piece in pieces:
            piece = piece.strip()
            # Under a requirements heading even "SQL" is a real requirement.
            if len(piece) >= min_chars or (kind in ("required", "preferred") and len(piece) >= 2):
                chunks.append((piece, kind, SCORE_WEIGHTS[kind]))
    return chunks
