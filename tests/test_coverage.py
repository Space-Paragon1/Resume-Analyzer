from src.coverage import key_terms, normalize_token, requirement_coverage

JD_LINES = [
    ("Active RN licence and BLS certification", "required"),
    ("Experience with Epic electronic health records", "required"),
    ("ICU experience is a plus", "preferred"),
    ("We offer a generous pension", "benefits"),
]


def test_key_terms_drop_generic_words_and_normalise_spelling():
    assert key_terms("3+ years of strong experience with Epic and SQL") == ["epic", "sql"]
    assert normalize_token("licence") == normalize_token("license")
    assert normalize_token("organisations") == "organization"
    assert normalize_token("kubernetes") == "kubernetes"


def test_terms_used_in_experience_count():
    resume = """EXPERIENCE
- Registered nurse (RN license) on a busy ward, charting every shift in Epic health records
- Kept BLS certification current; covered ICU shifts"""
    result = requirement_coverage(resume, JD_LINES)
    assert result.score > 0.6
    assert "electronic" in result.missing_terms()


def test_terms_only_in_a_skills_list_earn_no_credit():
    resume = """EXPERIENCE
- Managed front desk scheduling for a dental practice
SKILLS
RN, license, BLS, certification, Epic, electronic, health, records, ICU"""
    result = requirement_coverage(resume, JD_LINES)
    assert result.score == 0.0
    listed = {t for ln in result.lines for t in ln.listed}
    assert {"rn", "bls", "epic"} <= listed


def test_benefits_lines_are_ignored():
    result = requirement_coverage("pension", JD_LINES)
    assert all(ln.kind != "benefits" for ln in result.lines)
