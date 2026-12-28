"""Generate the synthetic evaluation set with Claude.

Each request writes one job description plus three resumes for it at known
match levels (strong, partial, weak), so every pair is labeled by design.
JD lines are tagged by type (required, benefits, ...) to test JD
classification too. Resume layouts rotate to exercise the parser.

The output file is appended to one job at a time, so an interrupted run picks
up where it stopped.

Usage:
    python evaluation/generate_dataset.py --dry-run           # print one prompt, no API call
    python evaluation/generate_dataset.py --limit 2           # small trial
    python evaluation/generate_dataset.py                     # full set
    python evaluation/generate_dataset.py --model claude-opus-5-6 \
        --out evaluation/data/pairs-opus.jsonl                # richer set, ~$6-12

The default model is Claude Haiku 5.5 (under $0.50 for the full set). Claude
Opus 5.6 writes more varied, realistic text; it needs 30-day data retention on
the account. Every record stores the model that wrote it.

Credentials: the zero-arg client reads ANTHROPIC_API_KEY or an `ant auth login` profile.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_EFFORT = "high"

# USD per million tokens (input, output), for the end-of-run cost estimate.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
}
DEFAULT_OUT = Path(__file__).parent / "data" / "pairs.jsonl"

# (job title, field, seniority). Deliberately broad: the analyzer must work
# beyond software jobs.
JOBS = [
    ("Backend Software Engineer", "software", "mid"),
    ("Senior Frontend Engineer", "software", "senior"),
    ("Junior Full-Stack Developer", "software", "junior"),
    ("Site Reliability Engineer", "software", "senior"),
    ("Mobile Developer (iOS)", "software", "mid"),
    ("Machine Learning Engineer", "data", "mid"),
    ("Data Analyst", "data", "junior"),
    ("Senior Data Engineer", "data", "senior"),
    ("Data Scientist", "data", "mid"),
    ("Cloud Security Engineer", "security", "senior"),
    ("SOC Analyst", "security", "junior"),
    ("IT Support Specialist", "it", "junior"),
    ("Network Administrator", "it", "mid"),
    ("Product Manager", "product", "mid"),
    ("Senior UX Designer", "design", "senior"),
    ("Graphic Designer", "design", "junior"),
    ("QA Automation Engineer", "software", "mid"),
    ("Embedded Firmware Engineer", "engineering", "mid"),
    ("Mechanical Design Engineer", "engineering", "mid"),
    ("Civil Engineer", "engineering", "senior"),
    ("Electrical Engineer", "engineering", "junior"),
    ("Registered Nurse (ICU)", "healthcare", "mid"),
    ("Nurse Practitioner", "healthcare", "senior"),
    ("Medical Assistant", "healthcare", "junior"),
    ("Physical Therapist", "healthcare", "mid"),
    ("Pharmacist", "healthcare", "senior"),
    ("Clinical Research Coordinator", "healthcare", "junior"),
    ("Staff Accountant", "finance", "junior"),
    ("Senior Financial Analyst", "finance", "senior"),
    ("Financial Advisor", "finance", "mid"),
    ("Internal Auditor", "finance", "mid"),
    ("Payroll Specialist", "finance", "junior"),
    ("Investment Banking Analyst", "finance", "junior"),
    ("Digital Marketing Manager", "marketing", "mid"),
    ("SEO Specialist", "marketing", "junior"),
    ("Content Writer", "marketing", "junior"),
    ("Brand Manager", "marketing", "senior"),
    ("Account Executive (B2B SaaS)", "sales", "mid"),
    ("Sales Development Representative", "sales", "junior"),
    ("Customer Success Manager", "sales", "mid"),
    ("Retail Store Manager", "retail", "mid"),
    ("Restaurant General Manager", "hospitality", "senior"),
    ("Hotel Front Desk Agent", "hospitality", "junior"),
    ("Executive Chef", "hospitality", "senior"),
    ("High School Math Teacher", "education", "mid"),
    ("Elementary School Teacher", "education", "junior"),
    ("Instructional Designer", "education", "mid"),
    ("University Admissions Counselor", "education", "junior"),
    ("HR Generalist", "people", "mid"),
    ("Technical Recruiter", "people", "junior"),
    ("HR Business Partner", "people", "senior"),
    ("Paralegal", "legal", "junior"),
    ("Corporate Attorney", "legal", "senior"),
    ("Compliance Officer", "legal", "mid"),
    ("Electrician (Journeyman)", "trades", "mid"),
    ("HVAC Technician", "trades", "junior"),
    ("Welder", "trades", "mid"),
    ("Construction Project Manager", "trades", "senior"),
    ("Logistics Coordinator", "operations", "junior"),
    ("Supply Chain Manager", "operations", "senior"),
    ("Warehouse Operations Supervisor", "operations", "mid"),
    ("Operations Analyst", "operations", "mid"),
    ("Administrative Assistant", "admin", "junior"),
    ("Executive Assistant", "admin", "senior"),
    ("Social Worker", "public service", "mid"),
    ("Policy Analyst", "public service", "mid"),
    ("Grant Writer", "nonprofit", "mid"),
    ("Real Estate Agent", "real estate", "mid"),
    ("Insurance Claims Adjuster", "insurance", "junior"),
    ("Biomedical Lab Technician", "science", "junior"),
]

JD_STYLES = [
    "Headings 'About us', 'What you'll do', 'What you'll bring', 'Nice to have', 'Benefits', "
    "then an equal-opportunity statement; bulleted lists.",
    "Headings 'Responsibilities:', 'Requirements:', 'Preferred Qualifications:', 'Compensation & "
    "Benefits:'; a short intro paragraph about the company first.",
    "Mostly prose: a paragraph about the company, a paragraph about the role, then 'You have:' and "
    "'Bonus points:' bullet lists, then salary range and an EEO line.",
    "ALL-CAPS headings (THE ROLE, KEY RESPONSIBILITIES, QUALIFICATIONS, PREFERRED, WHY JOIN US); "
    "bullets; a 'How to apply' line at the end.",
]

RESUME_FORMATS = [
    "Title Case headers Summary, Experience, Skills, Education; '-' bullets.",
    "ALL-CAPS headers (PROFESSIONAL EXPERIENCE, CORE SKILLS, PROJECTS, EDUCATION); '•' bullets.",
    "Headers Experience, Skills, Education only (no projects section); '*' bullets.",
    "Experience written as a short paragraph per role, no bullet markers; skills as one comma-separated "
    "line under a 'Skills' header; an Education header.",
    "Headers Profile, Work History, Projects & Portfolio, Certifications, Skills, Education; '-' bullets.",
    "No section headers at all: name, contact line, then roles with bullets, then a line of skills, "
    "then education, separated by blank lines.",
]

SECTION_KINDS = ["about", "responsibilities", "required", "preferred", "benefits", "eeo", "other"]
TIERS = ["strong", "partial", "weak"]

SCHEMA = {
    "type": "object",
    "properties": {
        "job_title": {"type": "string"},
        "jd_sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": SECTION_KINDS},
                    "heading": {"type": "string"},
                    "lines": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["kind", "heading", "lines"],
                "additionalProperties": False,
            },
        },
        "required_skills": {"type": "array", "items": {"type": "string"}},
        "preferred_skills": {"type": "array", "items": {"type": "string"}},
        "min_years": {"type": "integer"},
        "resumes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "enum": TIERS},
                    "years_experience": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["tier", "years_experience", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["job_title", "jd_sections", "required_skills", "preferred_skills", "min_years", "resumes"],
    "additionalProperties": False,
}

# Employer type and location rotate independently of the job, so postings do
# not all come from similar companies, and locations reach beyond the US.
EMPLOYER_TYPES = [
    "an early-stage startup (under 50 people)",
    "a mid-size private company",
    "a large enterprise",
    "a government agency or public-sector body",
    "a nonprofit or charity",
    "a family-owned local business",
    "a hospital, university or school system",
]
LOCATIONS = [
    "Chicago, USA", "London, UK", "Toronto, Canada", "Bangalore, India", "Sydney, Australia",
    "Lagos, Nigeria", "Berlin, Germany (posting in English)", "Austin, USA", "Dublin, Ireland",
    "Singapore", "Manchester, UK", "Nairobi, Kenya", "Atlanta, USA", "Remote (worldwide)",
]

# Models that support the server-side refusal fallback.
_FALLBACK_MODELS = ("claude-opus-5", "claude-sonnet-5", "claude-fable-5")


def build_prompt(index: int) -> tuple[str, list[str]]:
    title, field, seniority = JOBS[index]
    jd_style = JD_STYLES[index % len(JD_STYLES)]
    formats = [RESUME_FORMATS[(index * 3 + k) % len(RESUME_FORMATS)] for k in range(3)]
    employer = EMPLOYER_TYPES[index % len(EMPLOYER_TYPES)]
    location = LOCATIONS[(index * 5) % len(LOCATIONS)]
    today = datetime.now(timezone.utc).date().isoformat()
    prompt = f"""Today is {today}. You are building a test set for a tool that scores how well a resume matches a job description.
Write one realistic job posting and three resumes for it. All people, companies, emails and phone
numbers must be fictional (use example.com emails and obviously fake phone numbers).

Job: {title} ({seniority} level, {field} field).
Employer: {employer}, in an industry that fits this job; invent its name and sector.
Location: {location}. Use local conventions (currency, spelling, phone format with fake numbers);
the candidates mostly live in or near the same country.

The job posting:
- Style: {jd_style}
- 250-450 words. Include realistic company boilerplate (about the company, benefits or salary,
  equal-opportunity statement) alongside the real requirements, as real postings do.
- Return it as jd_sections in reading order. Each section has a kind, its heading exactly as it
  appears in the posting ("" if the section has no heading), and its lines (one bullet or one
  sentence per line, without bullet characters). kind is: about (the company/team), responsibilities,
  required (must-have qualifications), preferred (nice-to-have), benefits (pay, perks, how to apply),
  eeo (equal-opportunity or legal text), other.
- required_skills / preferred_skills: the concrete skills, tools, licenses or certifications the
  posting asks for. min_years: minimum years of experience it asks for (0 if none).

The three resumes, one per tier, each 300-500 words, in this order:
1. strong: same field, meets nearly every requirement and most nice-to-haves, enough years.
   Layout: {formats[0]}
2. partial: same field, but lacks about half the required skills or clearly fewer years than asked.
   Layout: {formats[1]}
3. weak: a believable candidate from an adjacent or different field with a few transferable skills,
   who would not be shortlisted. Layout: {formats[2]}

Make the tiers differ in substance, not in wording: candidates describe their own work in their own
words, so do not copy phrases from the posting, even in the strong resume. Include dates for roles; "Present" means today.
years_experience is the candidate's total relevant experience in years as of today."""
    return prompt, formats


def assemble_jd(sections: list[dict], index: int) -> str:
    """Render the sections as posting text, varying bullet style by JD style."""
    bullet = ["- ", "• ", "", "- "][index % len(JD_STYLES)]
    out: list[str] = []
    for sec in sections:
        if sec["heading"]:
            out.append(sec["heading"])
        prose = sec["kind"] in ("about", "eeo") or not bullet
        for line in sec["lines"]:
            out.append(line if prose else f"{bullet}{line}")
        out.append("")
    return "\n".join(out).strip()


def generate_one(client, index: int, model: str, effort: str = DEFAULT_EFFORT, max_attempts: int = 3) -> tuple[dict | None, dict]:
    prompt, formats = build_prompt(index)
    usage = {"input_tokens": 0, "output_tokens": 0}
    extra = {}
    if model.startswith(_FALLBACK_MODELS):
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    efforts = ["low", "medium", "high", "xhigh", "max"]
    for attempt in range(1, max_attempts + 1):
        # Streamed: a long reply can take more than the SDK's 10-minute limit
        # for a plain request.
        with client.beta.messages.stream(
            model=model,
            max_tokens=32000,
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": prompt}],
            **extra,
        ) as stream:
            response = stream.get_final_message()
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens

        if response.stop_reason == "refusal":
            print(f"  job {index}: declined ({getattr(response.stop_details, 'category', None)}), skipping")
            return None, usage
        if response.stop_reason != "end_turn":
            # schema_enforcement_failed or max_tokens: discard and retry. Running
            # out of tokens means the model thought too long, so think less.
            if response.stop_reason == "max_tokens" and effort in efforts[1:]:
                effort = efforts[efforts.index(effort) - 1]
            print(f"  job {index}: attempt {attempt} stopped with {response.stop_reason}, retrying (effort {effort})")
            continue

        text = next(b.text for b in reversed(response.content) if b.type == "text")
        data = json.loads(text)
        tiers = [r["tier"] for r in data["resumes"]]
        if sorted(tiers) != sorted(TIERS):
            print(f"  job {index}: attempt {attempt} returned tiers {tiers}, retrying")
            continue

        title, field, seniority = JOBS[index]
        record = {
            "id": f"jd-{index:03d}",
            "occupation": title,
            "field": field,
            "seniority": seniority,
            "jd_style": index % len(JD_STYLES),
            "jd_text": assemble_jd(data["jd_sections"], index),
            "jd_sections": data["jd_sections"],
            "required_skills": data["required_skills"],
            "preferred_skills": data["preferred_skills"],
            "min_years": data["min_years"],
            "resumes": [
                {**r, "format": formats[TIERS.index(r["tier"])]}
                for r in sorted(data["resumes"], key=lambda r: TIERS.index(r["tier"]))
            ],
            "model": response.model,
            "as_of": datetime.now(timezone.utc).date().isoformat(),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        return record, usage

    print(f"  job {index}: no usable output after {max_attempts} attempts, skipping")
    return None, usage


def existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--effort", default=DEFAULT_EFFORT, choices=["low", "medium", "high", "xhigh", "max"],
        help="how much the model thinks; higher costs more and usually writes better data",
    )
    parser.add_argument("--limit", type=int, default=len(JOBS), help="number of jobs to generate")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true", help="print the first prompt and exit")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up live in a log file

    if args.dry_run:
        print(build_prompt(0)[0])
        return 0

    import anthropic

    client = anthropic.Anthropic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = existing_ids(args.out)
    todo = [i for i in range(min(args.limit, len(JOBS))) if f"jd-{i:03d}" not in done]
    print(f"{len(done)} jobs already generated, {len(todo)} to go, model {args.model}, effort {args.effort}")

    lock = threading.Lock()
    totals = {"input_tokens": 0, "output_tokens": 0, "written": 0}
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(generate_one, client, i, args.model, args.effort): i for i in todo}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                record, usage = fut.result()
            except anthropic.APIError as e:
                print(f"  job {i}: API error {type(e).__name__}: {e}")
                continue
            with lock:
                totals["input_tokens"] += usage["input_tokens"]
                totals["output_tokens"] += usage["output_tokens"]
                if record:
                    with args.out.open("a") as f:
                        f.write(json.dumps(record) + "\n")
                    totals["written"] += 1
                    print(f"  job {i}: {record['occupation']} ✓ ({totals['written']}/{len(todo)})")

    print(
        f"Done in {time.time() - start:.0f}s: {totals['written']} jobs written, "
        f"{totals['input_tokens']:,} input / {totals['output_tokens']:,} output tokens"
    )
    if args.model in PRICES:
        in_price, out_price = PRICES[args.model]
        cost = (totals["input_tokens"] * in_price + totals["output_tokens"] * out_price) / 1e6
        print(f"Estimated cost: ${cost:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
