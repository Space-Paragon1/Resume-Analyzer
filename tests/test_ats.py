from src.ats import ats_checks

def test_ats_detects_missing_email_and_phone():
    resume = "John Doe\nSoftware Engineer\n"
    out = ats_checks(resume)
    assert any("email" in w.lower() for w in out["warnings"])
    assert any("phone" in w.lower() for w in out["warnings"])

def test_ats_detects_pipes_as_tables():
    resume = "Name | Email | Phone\nJohn | john@email.com | 123-456-7890\n"
    out = ats_checks(resume)
    assert any("tables" in w.lower() or "columns" in w.lower() for w in out["warnings"])

def test_ats_ignores_straight_apostrophes_and_quotes():
    resume = "I'm a developer. Led the company's \"Platform\" team.\n"
    out = ats_checks(resume)
    assert not any("curly" in w.lower() for w in out["warnings"])

def test_ats_flags_real_curly_quotes():
    resume = "Led the \u201cPlatform\u201d team and the company\u2019s migration.\n"
    out = ats_checks(resume)
    assert any("3 curly" in w.lower() for w in out["warnings"])
