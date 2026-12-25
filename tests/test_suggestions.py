from types import SimpleNamespace

import anthropic

from src.suggestions import generate_ai_suggestions, generate_suggestions, propose_bullet


def test_generate_suggestions_returns_items():
    jd_to_best = [
        ("Need Python", "Built tools in Python for data pipelines", 0.2),
        ("Need Docker", "Containerized apps using Docker", 0.4),
        ("Need Kubernetes", "", 0.1),
    ]
    out = generate_suggestions(jd_to_best, n=2)
    assert len(out) == 2
    assert "suggestion" in out[0]
    assert "jd_req" in out[0]
    assert "score" in out[0]


def test_verb_led_bullet_is_kept_and_extended():
    out = propose_bullet(
        "Experience scaling services on Kubernetes and PostgreSQL",
        "- Built a billing service in Python.",
    )
    s = out["suggestion"]
    assert s.startswith("Built a billing service in Python using Kubernetes and PostgreSQL")
    assert "cutting latency by [X ms]" in s
    assert s.endswith(".") and not s.endswith("..")
    assert "align with" not in s


def test_quantified_bullet_gets_no_metric_placeholder():
    out = propose_bullet("Strong Python skills", "Reduced costs by 30% with Python scripts")
    assert out["suggestion"] == "Reduced costs by 30% with Python scripts."
    assert "Already quantified" in out["evidence_tip"]


def test_bullet_without_verb_gets_a_template_shape():
    out = propose_bullet("Design and lead the data platform in Spark", "Python, SQL, Docker")
    assert out["suggestion"] == "Led [what you built or did] using Spark, improving [metric] by [X%]."
    assert "action verb" in out["evidence_tip"]


def test_no_bullet_suggests_adding_one():
    out = propose_bullet("Automate manual workflows with Airflow", "")
    assert out["suggestion"] == "Automated [what you built or did] using Airflow, saving [X] hours/week."
    assert "No bullet" in out["evidence_tip"]


class _FakeMessages:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.behaviour(kwargs)


def _install_fake_client(monkeypatch, behaviour):
    messages = _FakeMessages(behaviour)

    class FakeClient:
        def __init__(self, api_key):
            self.messages = messages

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    return messages


JD_TO_BEST = [("Build REST APIs in Go", "Wrote backend code", 0.1), ("Own CI/CD", "", 0.2)]


def test_ai_suggestions_read_text_after_thinking_block(monkeypatch):
    def reply(_):
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text="Built Go REST APIs serving [X] users"),
            ],
        )

    messages = _install_fake_client(monkeypatch, reply)
    out = generate_ai_suggestions(JD_TO_BEST, api_key="k", n=2)

    assert [o["source"] for o in out] == ["ai", "ai"]
    assert out[0]["suggestion"] == "Built Go REST APIs serving [X] users"
    assert messages.calls[0]["model"] == "claude-haiku-5-5"
    assert messages.calls[0]["max_tokens"] >= 1024


def test_ai_suggestions_fall_back_when_output_is_cut_off(monkeypatch):
    def reply(_):
        return SimpleNamespace(stop_reason="max_tokens", content=[SimpleNamespace(type="thinking", thinking="")])

    _install_fake_client(monkeypatch, reply)
    out = generate_ai_suggestions(JD_TO_BEST, api_key="k", n=1)
    assert out[0]["source"] == "template"


def test_ai_suggestions_stop_calling_after_rejected_key(monkeypatch):
    def reply(_):
        raise anthropic.AuthenticationError.__new__(anthropic.AuthenticationError)

    messages = _install_fake_client(monkeypatch, reply)
    out = generate_ai_suggestions(JD_TO_BEST, api_key="bad", n=2)

    assert len(messages.calls) == 1
    assert [o["source"] for o in out] == ["template", "template"]
    assert all(o["jd_req"] and o["score"] for o in out)
