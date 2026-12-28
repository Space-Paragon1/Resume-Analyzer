# src/experience.py
"""Years of experience: what the posting asks for, and what the resume shows.

The resume side adds up the date ranges of its roles ("Jan 2020 – Present",
"2016 - 2019", "03/2018 to 06/2021"), merging overlaps so two jobs held at
once are not counted twice. The Education section is left out.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Iterable, List, Optional, Set, Tuple

from src.chunking import split_into_sections

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15,
}

_MONTH_RE = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE_RE = rf"(?:{_MONTH_RE}\s+(?:19|20)\d{{2}}|\d{{1,2}}/(?:19|20)\d{{2}}|(?:19|20)\d{{2}})"
_END_RE = rf"(?:{_DATE_RE}|present|current|now|today|ongoing|date)"
_RANGE = re.compile(rf"({_DATE_RE})\s*(?:-|–|—|to|until)\s*({_END_RE})", re.I)

_YEARS_ASKED = re.compile(
    r"\b(\d{1,2}|" + "|".join(_NUMBER_WORDS) + r")\s*(?:\+|plus|or more)?\s*"
    r"(?:(?:-|–|to)\s*\d{1,2}\s*)?\+?\s*(?:years?|yrs?)\b",
    re.I,
)
_EDUCATION_LINE = re.compile(r"\b(university|college|school|bachelor|master|b\.?sc|m\.?sc|ph\.?d|diploma|degree|gcse|a-levels?)\b", re.I)


def _parse_date(text: str, is_end: bool, today: date) -> Optional[Tuple[int, int]]:
    t = text.strip().lower().rstrip(".")
    if t in ("present", "current", "now", "today", "ongoing", "date"):
        return today.year, today.month
    m = re.match(rf"({_MONTH_RE})\s+((?:19|20)\d{{2}})", t)
    if m:
        return int(m.group(2)), _MONTHS[m.group(1).rstrip(".")[:3]]
    m = re.match(r"(\d{1,2})/((?:19|20)\d{2})", t)
    if m and 1 <= int(m.group(1)) <= 12:
        return int(m.group(2)), int(m.group(1))
    m = re.match(r"((?:19|20)\d{2})", t)
    if m:
        # A bare year: count from January to December so "2018 - 2020" is 3 years.
        return int(m.group(1)), 12 if is_end else 1
    return None


def date_ranges(text: str, today: Optional[date] = None) -> List[Tuple[int, int]]:
    """Each role's (start, end) as month indexes (year * 12 + month)."""
    today = today or date.today()
    out = []
    for m in _RANGE.finditer(text):
        start = _parse_date(m.group(1), False, today)
        end = _parse_date(m.group(2), True, today)
        if not start or not end:
            continue
        s = start[0] * 12 + start[1]
        e = end[0] * 12 + end[1]
        if e >= s and e - s < 50 * 12:
            out.append((s, e))
    return out


def _work_text(resume_text: str) -> str:
    sections = split_into_sections(resume_text)
    if "full" in sections:
        return "\n".join(ln for ln in resume_text.splitlines() if not _EDUCATION_LINE.search(ln))
    return "\n".join(body for name, body in sections.items() if name != "education")


def _merged_years(ranges: Iterable[Tuple[int, int]]) -> float:
    ranges = sorted(ranges)
    months = 0
    cur_start, cur_end = None, None
    for s, e in ranges:
        if cur_end is None or s > cur_end + 1:
            if cur_end is not None:
                months += cur_end - cur_start + 1
            cur_start, cur_end = s, e
        else:
            cur_end = max(cur_end, e)
    if cur_end is not None:
        months += cur_end - cur_start + 1
    return round(months / 12, 1)


def resume_years(resume_text: str, today: Optional[date] = None) -> float:
    """Total years covered by the resume's roles, overlaps merged."""
    return _merged_years(date_ranges(_work_text(resume_text), today))


def role_blocks(resume_text: str, today: Optional[date] = None) -> List[Tuple[Tuple[int, int], str]]:
    """Each role's date range and its text: from its dates up to the next role's."""
    lines = _work_text(resume_text).splitlines()
    starts = []
    for i, line in enumerate(lines):
        r = date_ranges(line, today)
        if r:
            starts.append((i, r[0]))
    blocks = []
    for k, (i, rng) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        # Include the line above the dates when it looks like a job title on its
        # own line (short, not a bullet), not the previous role's last bullet.
        above = lines[i - 1].strip() if i > 0 else ""
        is_title = above and len(above.split()) <= 8 and not re.match(r"^[-*•·]", above)
        begin = i - 1 if is_title and (k == 0 or starts[k - 1][0] < i - 1) else i
        blocks.append((rng, "\n".join(lines[begin:end])))
    return blocks


def relevant_years(
    resume_text: str,
    posting_terms: Set[str],
    today: Optional[date] = None,
    min_terms: int = 5,
) -> float:
    """Years in roles that use at least min_terms of the posting's key terms.

    A nurse applying for a data analyst job may have ten years of work, but
    not ten years of relevant experience.
    """
    from src.coverage import tokens  # local import: coverage imports chunking too

    relevant = [
        rng for rng, text in role_blocks(resume_text, today)
        if len(posting_terms & set(tokens(text))) >= min_terms
    ]
    return _merged_years(relevant)


def required_years(lines: List[str]) -> Optional[int]:
    """The minimum years of experience asked for in these requirement lines.

    When several lines ask for years ("5+ years of nursing", "2 years in ICU"),
    the largest is the headline requirement.
    """
    found = []
    for line in lines:
        for m in _YEARS_ASKED.finditer(line):
            raw = m.group(1).lower()
            n = _NUMBER_WORDS.get(raw) or int(raw)
            if 0 < n <= 30:
                found.append(n)
    return max(found) if found else None


def years_fit(found: float, required: Optional[int]) -> float:
    """1.0 when the resume meets the requirement (or there is none), less when short."""
    if not required:
        return 1.0
    return max(0.0, min(1.0, found / required))
