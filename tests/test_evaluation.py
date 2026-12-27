from evaluation.generate_dataset import JOBS, assemble_jd, build_prompt
from evaluation.metrics import pairwise_accuracy, summarize, tier_auc


def _rows(scores_by_job):
    rows = []
    for job, scores in scores_by_job.items():
        for tier, score in scores.items():
            rows.append({"job_id": job, "tier": tier, "score": score, "field": "x"})
    return rows


def test_pairwise_accuracy_perfect_and_reversed():
    good = _rows({"a": {"strong": 0.9, "partial": 0.5, "weak": 0.1}})
    bad = _rows({"a": {"strong": 0.1, "partial": 0.5, "weak": 0.9}})
    assert pairwise_accuracy(good) == 1.0
    assert pairwise_accuracy(bad) == 0.0


def test_pairwise_accuracy_counts_ties_as_half():
    rows = _rows({"a": {"strong": 0.5, "weak": 0.5}})
    assert pairwise_accuracy(rows) == 0.5


def test_pairwise_accuracy_only_compares_within_a_job():
    # Job b's weak resume outscores job a's strong one: fine, different jobs.
    rows = _rows({"a": {"strong": 0.4, "weak": 0.2}, "b": {"strong": 0.9, "weak": 0.6}})
    assert pairwise_accuracy(rows) == 1.0
    assert tier_auc(rows, "strong", "weak") == 0.75


def test_summarize_reports_all_metrics():
    s = summarize(_rows({"a": {"strong": 0.9, "partial": 0.5, "weak": 0.1},
                         "b": {"strong": 0.8, "partial": 0.6, "weak": 0.2}}))
    assert s["n_jobs"] == 2 and s["n_pairs"] == 6
    assert s["pairwise_accuracy"] == 1.0
    assert s["auc_strong_vs_weak"] == 1.0
    assert s["spearman"] > 0.95  # below 1.0: tier labels contain ties


def test_build_prompt_is_deterministic_and_varies_layouts():
    p1, f1 = build_prompt(0)
    p2, _ = build_prompt(0)
    assert p1 == p2
    assert JOBS[0][0] in p1
    assert len(set(f1)) == 3


def test_assemble_jd_renders_headings_and_bullets():
    sections = [
        {"kind": "about", "heading": "About us", "lines": ["We build things."]},
        {"kind": "required", "heading": "Requirements:", "lines": ["3+ years of Python", "SQL"]},
        {"kind": "eeo", "heading": "", "lines": ["We are an equal opportunity employer."]},
    ]
    text = assemble_jd(sections, index=0)
    assert text.splitlines()[:4] == ["About us", "We build things.", "", "Requirements:"]
    assert "- 3+ years of Python" in text
    assert "- We are an equal" not in text  # boilerplate stays prose


class _FakeResponse:
    def __init__(self, text, model):
        from types import SimpleNamespace

        self.model = model
        self.content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
        self.stop_reason = "end_turn"
        self.stop_details = None
        self.usage = SimpleNamespace(input_tokens=100, output_tokens=200)


class _FakeClient:
    def __init__(self, text):
        from types import SimpleNamespace

        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))
        self._text = text

    def _stream(self, **kwargs):
        from contextlib import nullcontext
        from types import SimpleNamespace

        response = self.beta.messages.create(**kwargs) if hasattr(self.beta.messages, "create") else self._create(**kwargs)
        return nullcontext(SimpleNamespace(get_final_message=lambda: response))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(self._text, kwargs["model"])


def _fake_payload():
    import json

    return json.dumps({
        "job_title": "Nurse",
        "jd_sections": [{"kind": "required", "heading": "Requirements", "lines": ["RN license"]}],
        "required_skills": ["RN license"],
        "preferred_skills": [],
        "min_years": 2,
        "resumes": [
            {"tier": t, "years_experience": 3, "text": f"{t} resume"} for t in ("strong", "partial", "weak")
        ],
    })


def test_generate_one_haiku_request_has_effort_and_no_fallbacks():
    from evaluation.generate_dataset import DEFAULT_MODEL, generate_one

    client = _FakeClient(_fake_payload())
    record, usage = generate_one(client, 0, DEFAULT_MODEL)
    assert DEFAULT_MODEL == "claude-haiku-5-5"
    call = client.calls[0]
    assert call["output_config"]["effort"] == "high"
    assert "fallbacks" not in call and "betas" not in call
    assert record["model"] == "claude-haiku-5-5"
    assert len(record["resumes"]) == 3
    assert usage == {"input_tokens": 100, "output_tokens": 200}


def test_generate_one_opus_request_opts_into_fallbacks():
    from evaluation.generate_dataset import generate_one

    client = _FakeClient(_fake_payload())
    generate_one(client, 0, "claude-opus-5-6", effort="medium")
    call = client.calls[0]
    assert call["fallbacks"] == "default"
    assert call["output_config"]["effort"] == "medium"


def test_generate_one_lowers_effort_after_running_out_of_tokens():
    from evaluation.generate_dataset import generate_one

    client = _FakeClient(_fake_payload())
    responses = iter(["max_tokens", "end_turn"])
    original = client._create

    def create(**kwargs):
        r = original(**kwargs)
        r.stop_reason = next(responses)
        return r

    client.beta.messages.create = create
    record, _ = generate_one(client, 0, "claude-haiku-5-5", effort="high")
    assert record is not None
    assert [c["output_config"]["effort"] for c in client.calls] == ["high", "medium"]
