from datetime import date

from src.experience import date_ranges, relevant_years, required_years, resume_years, years_fit

TODAY = date(2026, 1, 1)


def test_date_range_formats():
    text = """Nurse, City Hospital | March 2020 – Present
Assistant, Clinic (06/2017 to 02/2020)
Volunteer 2015 - 2016"""
    assert len(date_ranges(text, TODAY)) == 3


def test_resume_years_merges_overlaps_and_skips_education():
    resume = """EXPERIENCE
Senior Analyst, Acme | Jan 2020 - Dec 2023
Part-time Tutor | Jan 2021 - Dec 2021
Analyst, Beta | Jan 2018 - Dec 2019
EDUCATION
BSc Economics, University of Leeds, 2014 - 2018"""
    # 2018-2023 inclusive, the tutoring overlap counted once, university left out
    assert resume_years(resume, TODAY) == 6.0


def test_required_years_reads_numbers_and_words():
    assert required_years(["5+ years of nursing experience"]) == 5
    assert required_years(["At least three years in retail management"]) == 3
    assert required_years(["2-4 years with SQL", "1 year of Tableau"]) == 2
    assert required_years(["A degree in finance"]) is None


def test_relevant_years_ignores_unrelated_roles():
    resume = """EXPERIENCE
Data Analyst, Acme | Jan 2022 - Dec 2023
- Built SQL dashboards in Tableau and Python forecasting models for sales reporting
Chef, Bistro | Jan 2012 - Dec 2021
- Ran a busy kitchen and managed food costs"""
    terms = {"sql", "tableau", "python", "dashboard", "forecasting", "reporting"}
    assert resume_years(resume, TODAY) == 12.0
    assert relevant_years(resume, terms, TODAY) == 2.0


def test_years_fit():
    assert years_fit(6, 5) == 1.0
    assert years_fit(2.5, 5) == 0.5
    assert years_fit(0, None) == 1.0
