# src/skills.py
from __future__ import annotations
import re
from typing import Dict, Iterable, List, Pattern, Set, Tuple

DEFAULT_SKILLS = [
    # Core CS / SWE
    "python", "java", "c++", "c#", "go", "rust", "ruby", "scala", "kotlin", "swift",
    "javascript", "typescript", "html", "css", "bash", "shell scripting",
    "sql", "linux", "git", "rest", "api", "graphql", "grpc",
    "microservices", "distributed systems", "systems design", "object-oriented programming",
    "data structures", "algorithms", "concurrency", "multithreading",
    # Web / Backend Frameworks
    "react", "vue", "angular", "next.js", "node.js", "express",
    "fastapi", "flask", "django", "spring boot", "rails",
    # DevOps / Cloud
    "docker", "podman", "kubernetes", "helm", "terraform", "ansible",
    "ci/cd", "github actions", "jenkins", "gitlab ci", "argocd",
    "aws", "gcp", "azure", "openstack",
    "s3", "ec2", "lambda", "cloud functions", "cloud run",
    # Databases
    "postgresql", "mysql", "sqlite", "mongodb", "redis",
    "elasticsearch", "cassandra", "dynamodb", "snowflake", "bigquery",
    # Data / ML / AI
    "pytorch", "tensorflow", "scikit-learn", "numpy", "pandas", "scipy",
    "machine learning", "deep learning", "nlp", "computer vision",
    "transformers", "hugging face", "fine-tuning", "llm", "langchain",
    "llamaindex", "openai", "cuda", "spark", "kafka", "airflow", "dbt",
    "databricks", "mlflow", "feature engineering", "data pipelines",
    # Testing
    "pytest", "jest", "unit testing", "integration testing", "tdd", "selenium",
    # Other
    "agile", "scrum", "jira", "open source",
]

# Sets for categorization
_CORE_SKILLS = {
    "python", "java", "c++", "c#", "go", "javascript", "typescript", "sql",
    "linux", "git", "data structures", "algorithms", "systems design",
    "object-oriented programming", "rest", "api",
}
_TOOLS_SKILLS = {
    "docker", "kubernetes", "helm", "terraform", "ansible", "ci/cd",
    "github actions", "jenkins", "gitlab ci", "aws", "azure", "gcp",
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "snowflake", "bigquery", "dynamodb", "kafka", "spark", "airflow",
    "fastapi", "flask", "django", "spring boot", "react", "node.js",
}

_CI = re.IGNORECASE
_CS = 0  # case-sensitive

# Other common spellings of a skill. Matched case-insensitively, in addition
# to the skill's own name.
_ALIASES: Dict[str, List[str]] = {
    "javascript": ["js", "ecmascript"],
    "c++": ["cpp"],
    "c#": ["csharp", "c sharp"],
    "kubernetes": ["k8s"],
    "postgresql": ["postgres"],
    "node.js": ["nodejs", "node js"],
    "react": ["react.js", "reactjs"],
    "next.js": ["nextjs"],
    "vue": ["vue.js", "vuejs"],
    "scikit-learn": ["sklearn", "scikit learn"],
    "hugging face": ["huggingface"],
    "gcp": ["google cloud", "google cloud platform"],
    "aws": ["amazon web services"],
    "mongodb": ["mongo"],
    "elasticsearch": ["elastic search"],
    "llm": ["llms", "large language model", "large language models"],
    "api": ["apis"],
    "microservices": ["microservice"],
    "data pipelines": ["data pipeline"],
    "ci/cd": ["ci / cd", "ci-cd", "continuous integration"],
    "object-oriented programming": ["object oriented programming", "oop"],
    "systems design": ["system design"],
    "unit testing": ["unit tests", "unit test"],
    "integration testing": ["integration tests", "integration test"],
    "nlp": ["natural language processing"],
    "gitlab ci": ["gitlab ci/cd"],
    "fine-tuning": ["fine tuning", "finetuning"],
    "shell scripting": ["shell scripts", "bash scripting"],
}

# Skills whose names are also ordinary English words ("go", "rest", "spark").
# Their plain name is NOT matched case-insensitively; only these more specific
# patterns are. Each entry is (regex, flags).
_STRICT: Dict[str, List[Tuple[str, int]]] = {
    "go": [
        # "Go" as a proper noun, but not "Go-to", "Go above and beyond", ...
        (r"(?<![\w.])Go(?![\w-])(?!\s+(?:to|above|beyond|ahead|live|back|over|through|out|for|the|a|an)\b)", _CS),
        (r"(?<![\w.])golang(?!\w)", _CI),
    ],
    "rest": [
        (r"(?<![\w.])REST(?:ful)?(?!\w)", _CS),
        (r"(?<![\w.])restful(?!\w)", _CI),
        (r"(?<![\w.])rest\s+apis?(?!\w)", _CI),
    ],
    "lambda": [
        (r"(?<![\w.])Lambda(?!\w)", _CS),
        (r"(?<![\w.])aws\s+lambda(?!\w)", _CI),
    ],
    "spark": [
        (r"(?<![\w.])Spark(?!\w)", _CS),
        (r"(?<![\w.])(?:apache\s+spark|pyspark)(?!\w)", _CI),
    ],
    "swift": [
        (r"(?<![\w.])Swift(?!\w)", _CS),
        (r"(?<![\w.])swiftui(?!\w)", _CI),
    ],
    "rust": [(r"(?<![\w.])Rust(?!\w)", _CS)],
    "ruby": [(r"(?<![\w.])Ruby(?!\w)", _CS)],
    "rails": [
        (r"(?<![\w.])Rails(?!\w)", _CS),
        (r"(?<![\w.])ruby\s+on\s+rails(?!\w)", _CI),
    ],
    "express": [
        (r"(?<![\w.])express(?:\.js|js)(?!\w)", _CI),
        (r"(?<![\w.])Express(?=\s*(?:/|,|\)|;))", _CS),
        (r"Node(?:\.?js)?\s*(?:/|,|&|and)\s*Express(?!\w)", _CS),
    ],
    "jest": [(r"(?<![\w.])Jest(?!\w)", _CS)],
    "angular": [
        (r"(?<![\w.])Angular(?!\w)", _CS),
        (r"(?<![\w.])angularjs(?!\w)", _CI),
    ],
    "helm": [(r"(?<![\w.])Helm(?!\w)", _CS)],
    "snowflake": [(r"(?<![\w.])Snowflake(?!\w)", _CS)],
}

# Extra case-sensitive spellings that would be too ambiguous in lowercase.
_CASE_SENSITIVE_ALIASES: Dict[str, List[str]] = {
    "machine learning": ["ML"],
    "node.js": ["Node"],
}


def _term_pattern(term: str) -> str:
    """Regex for a literal term with word-ish boundaries.

    Uses lookarounds instead of \\b so terms ending in symbols (c++, c#) still
    match, and refuses a leading '.' so "js" doesn't match inside "node.js".
    Whitespace inside a term matches any run of whitespace.
    """
    body = r"\s+".join(re.escape(part) for part in term.split())
    return r"(?<![\w.])" + body + r"(?!\w)"


def _build_patterns(skill: str) -> List[Pattern[str]]:
    key = skill.lower()
    pats: List[Pattern[str]] = []
    if key in _STRICT:
        pats.extend(re.compile(p, f) for p, f in _STRICT[key])
    else:
        pats.append(re.compile(_term_pattern(skill), _CI))
    for alias in _ALIASES.get(key, []):
        pats.append(re.compile(_term_pattern(alias), _CI))
    for alias in _CASE_SENSITIVE_ALIASES.get(key, []):
        pats.append(re.compile(_term_pattern(alias), _CS))
    return pats


_PATTERN_CACHE: Dict[str, List[Pattern[str]]] = {}


def _patterns_for(skill: str) -> List[Pattern[str]]:
    if skill not in _PATTERN_CACHE:
        _PATTERN_CACHE[skill] = _build_patterns(skill)
    return _PATTERN_CACHE[skill]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def extract_skill_mentions(text: str, skills_list: List[str] = DEFAULT_SKILLS) -> Dict[str, str]:
    """Return {skill: text_as_written} for every skill found in `text`.

    The value is the first matching span, so callers can show the skill the way
    the source wrote it (e.g. "PostgreSQL" rather than "postgresql").
    """
    text = text or ""
    found: Dict[str, str] = {}
    for skill in skills_list:
        for pat in _patterns_for(skill):
            m = pat.search(text)
            if m:
                found[skill] = m.group(0)
                break
    return found


def extract_skills(text: str, skills_list: List[str] = DEFAULT_SKILLS) -> Set[str]:
    return set(extract_skill_mentions(text, skills_list))


_DYNAMIC_STOPWORDS = {
    "THE", "AND", "OR", "FOR", "WITH", "YOU", "WE", "ARE", "WILL", "CAN", "NOT",
    "ALL", "HAS", "IN", "IS", "IT", "TO", "BE", "OF", "AT", "AN",
    # Common non-skill acronyms in job postings
    "US", "USA", "UK", "EU", "EEO", "PTO", "HR", "CEO", "CTO", "VP", "FAQ",
    "AM", "PM", "ET", "PT", "PST", "EST", "OK", "ID", "ETC",
}


def extract_skills_dynamic(jd_text: str, known_skills: Set[str] | None = None) -> Set[str]:
    """Extract skill-like tokens from JD text that aren't in the default list.

    Pulls out capitalized acronyms (AWS, CI/CD) and CamelCase words (FastAPI,
    LangChain) that look like tech skills. Tokens that are just another
    spelling of a known skill (ML, JS, K8s) are left out.
    """
    if known_skills is None:
        known_skills = set(s.lower() for s in DEFAULT_SKILLS)

    candidates: Set[str] = set()

    # Acronyms: 2–6 uppercase letters optionally joined by /
    for m in re.findall(r"\b[A-Z]{2,6}(?:/[A-Z]{2,6})?\b", jd_text):
        if m not in _DYNAMIC_STOPWORDS:
            candidates.add(m)

    # CamelCase / PascalCase (e.g. LangChain, FastAPI, TensorFlow, GitHub)
    for m in re.findall(r"\b[A-Z][a-z]+(?:[A-Z][a-z]*)+\b", jd_text):
        candidates.add(m)

    return {
        c for c in candidates
        if c.lower() not in known_skills and not extract_skills(c)
    }


def split_present_missing(terms: Iterable[str], text: str) -> Tuple[List[str], List[str]]:
    """Split `terms` into (present, missing) by whether each appears in `text`.

    Case-insensitive, and tolerant of surrounding punctuation, so "LangChain,"
    or "(gRPC)" in the text count as present.
    """
    text = text or ""
    present: List[str] = []
    missing: List[str] = []
    for term in sorted(set(terms), key=str.lower):
        if re.search(_term_pattern(term), text, _CI):
            present.append(term)
        else:
            missing.append(term)
    return present, missing


def categorize_missing(missing: Set[str]) -> Dict[str, List[str]]:
    core: List[str] = []
    tools: List[str] = []
    nice: List[str] = []
    for s in sorted(missing):
        if s in _CORE_SKILLS:
            core.append(s)
        elif s in _TOOLS_SKILLS:
            tools.append(s)
        else:
            nice.append(s)
    return {"core": core, "tools": tools, "nice_to_have": nice}
