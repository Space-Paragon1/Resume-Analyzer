from src.skills import (
    categorize_missing,
    extract_skills,
    extract_skills_dynamic,
    split_present_missing,
)

def test_extract_skills_basic():
    text = "Experienced with Python, Docker, Kubernetes, and AWS. Built CI/CD pipelines."
    skills = extract_skills(text)
    assert "python" in skills
    assert "docker" in skills

def test_extract_skills_case_insensitive():
    text = "PYTHON and pYtOrCh"
    skills = extract_skills(text)
    assert "python" in skills

def test_categorize_missing_groups():
    missing = {"python", "docker", "kubernetes", "leadership", "communication"}
    grouped = categorize_missing(missing)
    assert "core" in grouped and "tools" in grouped and "nice_to_have" in grouped
    # At least one bucket should have content
    assert any(len(v) > 0 for v in grouped.values())


def test_common_english_words_are_not_skills():
    text = (
        "Go-to person for the rest of the team. Go above and beyond to spark interest "
        "and express ideas clearly; at the helm of a swift rollout. Kept a ruby ring in jest."
    )
    found = extract_skills(text)
    for word in ("go", "rest", "spark", "express", "helm", "swift", "ruby", "jest"):
        assert word not in found, word

def test_ambiguous_skills_detected_in_technical_form():
    text = "Built services in Go and Golang, RESTful APIs, AWS Lambda, Apache Spark, Node/Express."
    found = extract_skills(text)
    assert {"go", "rest", "api", "lambda", "spark", "express", "aws", "node.js"} <= found

def test_symbol_skills_match_before_spaces_and_punctuation():
    found = extract_skills("Wrote C++ and C# services, plus some C++.")
    assert {"c++", "c#"} <= found

def test_synonyms_map_to_canonical_skill():
    found = extract_skills("Deployed to K8s with Postgres, JS frontends, sklearn models, ML.")
    assert {"kubernetes", "postgresql", "javascript", "scikit-learn", "machine learning"} <= found

def test_js_inside_node_js_is_not_javascript():
    found = extract_skills("Backend in Node.js")
    assert "node.js" in found
    assert "javascript" not in found

def test_dynamic_skills_skip_known_aliases_and_stopwords():
    dyn = extract_skills_dynamic("We use ML, GCP and LangGraph. EEO employer in the US.")
    assert "LangGraph" in dyn
    assert not {"ML", "GCP", "EEO", "US"} & dyn

def test_split_present_missing_ignores_case_and_punctuation():
    present, missing = split_present_missing(
        {"LangChain", "gRPC", "Terraform"}, "Built agents with langchain, (gRPC) services."
    )
    assert present == ["gRPC", "LangChain"]
    assert missing == ["Terraform"]
