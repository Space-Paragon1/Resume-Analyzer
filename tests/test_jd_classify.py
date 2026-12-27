from src.jd_classify import classify_jd, requirement_chunks


def kinds(jd):
    return [(ln.text, ln.kind) for ln in classify_jd(jd) if not ln.is_heading]


def test_sections_follow_their_headings():
    jd = """About Us
Acme builds payroll software for small businesses.
What You'll Do
- Build and maintain billing APIs
Requirements:
- 3+ years of Python
Nice to have
- Kubernetes experience
What We Offer
- Health insurance and 25 days annual leave
Acme is an equal opportunity employer."""
    got = dict(kinds(jd))
    assert got["Acme builds payroll software for small businesses."] == "about"
    assert got["Build and maintain billing APIs"] == "responsibilities"
    assert got["3+ years of Python"] == "required"
    assert got["Kubernetes experience"] == "preferred"
    assert got["Health insurance and 25 days annual leave"] == "benefits"
    assert got["Acme is an equal opportunity employer."] == "eeo"


def test_line_wording_overrides_section():
    jd = """Requirements
- Experience with React
- GraphQL experience is a plus
Benefits
We do not discriminate on the basis of race, religion or gender identity."""
    got = dict(kinds(jd))
    assert got["Experience with React"] == "required"
    assert got["GraphQL experience is a plus"] == "preferred"
    assert got["We do not discriminate on the basis of race, religion or gender identity."] == "eeo"


def test_inline_heading_and_salary_lines():
    jd = """You have: 5+ years of nursing experience and an active RN licence.
Salary: £38,000 per annum plus pension."""
    got = kinds(jd)
    assert got[0][1] == "required"
    assert got[1][1] == "benefits"


def test_requirement_chunks_join_short_skill_lists_and_drop_boilerplate():
    jd = """Skills
- SQL
- Docker
- AWS
Benefits
- Dental and vision cover for you and your family"""
    chunks = requirement_chunks(jd)
    assert len(chunks) == 1
    text, kind, weight = chunks[0]
    assert "SQL" in text and "Docker" in text and "AWS" in text
    assert kind == "required" and weight == 1.0
