# src/suggestions.py
from __future__ import annotations
import re
from typing import Dict, List, Tuple

from src.skills import extract_skill_mentions

AI_MODEL = "claude-haiku-5-5"

# Verbs a strong resume bullet usually starts with.
_ACTION_VERBS = {
    "built", "developed", "implemented", "designed", "optimized", "automated",
    "deployed", "improved", "accelerated", "reduced", "refactored", "integrated",
    "led", "collaborated", "analyzed", "created", "managed", "delivered",
    "launched", "engineered", "architected", "streamlined", "increased",
    "decreased", "migrated", "scaled", "maintained", "reviewed", "mentored",
    "wrote", "shipped", "owned", "drove", "established", "tested", "trained",
}

# (pattern on the JD requirement, verb to suggest). First match wins.
_VERB_RULES: List[Tuple[str, str]] = [
    (r"\b(?:lead|leading|mentor\w*|manag\w*|own\w*)\b", "Led"),
    (r"\b(?:design\w*|architect\w*)\b", "Designed"),
    (r"\bautomat\w*", "Automated"),
    (r"\b(?:optimi[sz]\w*|performance|latency|scal\w*)\b", "Optimized"),
    (r"\b(?:deploy\w*|infrastructure|devops|ci/cd|kubernetes|cloud)\b", "Deployed"),
    (r"\b(?:test\w*|quality|qa)\b", "Tested"),
    (r"\b(?:analy[sz]\w*|insights?|reporting|dashboards?)\b", "Analyzed"),
]

# (pattern on the JD requirement, measurable-impact phrase). First match wins.
_IMPACT_RULES: List[Tuple[str, str]] = [
    (r"\b(?:performance|latency|fast\w*|speed|throughput|scal\w*)\b", "cutting latency by [X ms]"),
    (r"\b(?:cost\w*|budget|spend\w*)\b", "cutting costs by [$X]"),
    (r"\b(?:reliab\w*|uptime|availability|incidents?|on-call)\b", "raising uptime to [X%]"),
    (r"\b(?:accura\w*|models?|machine learning|ml|precision|recall)\b", "improving accuracy by [X%]"),
    (r"\b(?:users?|customers?|growth|engagement|adoption)\b", "reaching [X] users"),
    (r"\b(?:automat\w*|manual|efficien\w*|process\w*|workflows?)\b", "saving [X] hours/week"),
    (r"\b(?:test\w*|quality|bugs?|defects?)\b", "reducing defects by [X%]"),
]
_DEFAULT_IMPACT = "improving [metric] by [X%]"


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _strip_bullet(s: str) -> str:
    """Drop a leading bullet marker and trailing punctuation."""
    s = re.sub(r"^[\s\-\*•·▪●]+", "", _clean(s))
    return s.rstrip(" .;,")


def _first_rule(text: str, rules: List[Tuple[str, str]], default: str) -> str:
    for pattern, value in rules:
        if re.search(pattern, text, re.IGNORECASE):
            return value
    return default


def _starts_with_action_verb(bullet: str) -> bool:
    words = bullet.split()
    if not words:
        return False
    first = words[0].lower().strip(".,:;")
    return first in _ACTION_VERBS or (len(first) > 4 and first.endswith("ed"))


def _join(items: List[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def detect_skill_terms(text: str) -> List[str]:
    """Lightweight extractor: returns capitalized terms/acronyms and common tech tokens."""
    text = text or ""
    tokens: set[str] = set()

    for m in re.findall(r"\b[A-Z]{2,}(?:/[A-Z]{2,})?\b", text):
        tokens.add(m)

    for m in re.findall(
        r"\b(?:python|java|c\+\+|sql|docker|kubernetes|pytorch|tensorflow|linux|git|"
        r"api|cloud|aws|azure|gcp|openstack|distributed|pipeline|ci/cd|testing|unit tests|"
        r"react|node\.js|fastapi|flask|django|spark|kafka|airflow|langchain|llm)\b",
        text.lower(),
    ):
        tokens.add(m.lower())

    return sorted(tokens)


def propose_bullet(jd_req: str, closest_bullet: str) -> Dict[str, str]:
    """Produce a rewrite template grounded in the closest resume bullet + JD requirement.

    Placeholders in [brackets] are for the user to fill in with real details.
    """
    jd_req = _clean(jd_req)
    base = _strip_bullet(closest_bullet)

    jd_mentions = extract_skill_mentions(jd_req)
    bullet_skills = set(extract_skill_mentions(base)) if base else set()
    # Skills the JD asks for that the bullet doesn't show, spelled as the JD spells them.
    to_add = [jd_mentions[s] for s in sorted(jd_mentions) if s not in bullet_skills][:3]
    using = f" using {_join(to_add)}" if to_add else ""
    impact = _first_rule(jd_req, _IMPACT_RULES, _DEFAULT_IMPACT)

    if base and _starts_with_action_verb(base):
        has_metric = bool(re.search(r"\d", base))
        suggestion = f"{base}{using}" + ("" if has_metric else f", {impact}") + "."
        if has_metric:
            evidence = "Already quantified. Check that the numbers match what the JD cares about."
        else:
            evidence = "Replace the [bracketed] placeholder with a real number from this work."
    else:
        verb = _first_rule(jd_req, _VERB_RULES, "Built")
        suggestion = f"{verb} [what you built or did]{using}, {impact}."
        if base:
            evidence = (
                "Your closest bullet doesn't start with an action verb. Rework it into this "
                "shape and fill in the [brackets] with real details."
            )
        else:
            evidence = (
                "No bullet in your resume covers this. If you've done it, add one in this "
                "shape with real details."
            )

    jd_terms = detect_skill_terms(jd_req)
    rb_terms = detect_skill_terms(base)
    terms = f"JD terms: {', '.join(jd_terms) if jd_terms else 'N/A'} | Resume terms: {', '.join(rb_terms) if rb_terms else 'N/A'}"

    return {
        "suggestion": suggestion,
        "evidence_tip": evidence,
        "terms_debug": terms,
        "source": "template",
    }


def generate_suggestions(jd_to_best: List[Tuple[str, str, float]], n: int = 6) -> List[Dict[str, str]]:
    """Template-based suggestions (fallback when no API key is provided)."""
    out = []
    for jd_req, best_bullet, score in jd_to_best[:n]:
        pkg = propose_bullet(jd_req, best_bullet)
        pkg["score"] = f"{score*100:.1f}/100"
        pkg["jd_req"] = jd_req
        pkg["closest_bullet"] = best_bullet
        out.append(pkg)
    return out


def _response_text(response) -> str:
    """Concatenate the text blocks of a Messages API response.

    Claude Haiku 5.5 thinks by default, so the response can start with thinking
    blocks: read blocks by type, never by position.
    """
    return "".join(b.text for b in response.content if b.type == "text").strip()


def generate_ai_suggestions(
    jd_to_best: List[Tuple[str, str, float]],
    api_key: str,
    n: int = 6,
    model: str = AI_MODEL,
) -> List[Dict[str, str]]:
    """AI-powered suggestions using the Claude API.

    Falls back to template-based suggestions for any item the API can't answer,
    and for every remaining item once the key is rejected.
    Requires the `anthropic` package to be installed.
    """
    try:
        import anthropic
    except ImportError:
        return generate_suggestions(jd_to_best, n=n)

    client = anthropic.Anthropic(api_key=api_key)
    out = []
    key_rejected = False

    for jd_req, best_bullet, score in jd_to_best[:n]:
        jd_req_c = _clean(jd_req)
        best_bullet_c = _clean(best_bullet)
        template = propose_bullet(jd_req_c, best_bullet_c)

        ai_bullet = ""
        if not key_rejected:
            prompt = (
                "You are an expert resume coach. Rewrite the resume bullet below so it "
                "directly addresses the job requirement. The rewrite must:\n"
                "- Start with a strong action verb\n"
                "- Keep any real numbers from the current bullet; otherwise include a "
                "quantifiable metric placeholder like [X%], [$X], or [X users]\n"
                "- Be one sentence, under 120 characters\n"
                "- Incorporate relevant keywords from the job requirement\n"
                "- Not invent tools, employers, or achievements the bullet doesn't support\n\n"
                f"Job requirement: {jd_req_c}\n\n"
                f"Current resume bullet: {best_bullet_c if best_bullet_c else '(none — write a new bullet)'}\n\n"
                "Respond with ONLY the rewritten bullet. No explanation, no quotes."
            )
            try:
                response = client.messages.create(
                    model=model,
                    # Room for adaptive thinking plus the one-sentence answer.
                    max_tokens=1024,
                    output_config={"effort": "low"},
                    messages=[{"role": "user", "content": prompt}],
                )
                if response.stop_reason == "end_turn":
                    ai_bullet = _response_text(response)
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
                key_rejected = True
            except anthropic.APIError:
                pass  # this item falls back to the template

        if ai_bullet:
            item = {
                "suggestion": ai_bullet,
                "evidence_tip": "Fill in the metric placeholder with a real number from your experience.",
                "terms_debug": template["terms_debug"],
                "source": "ai",
            }
        else:
            item = template

        item.update({
            "score": f"{score*100:.1f}/100",
            "jd_req": jd_req_c,
            "closest_bullet": best_bullet_c,
        })
        out.append(item)

    return out
