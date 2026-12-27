# Roadmap

Goal: take the Resume–JD Analyzer from a single-user Streamlit demo to a product people anywhere can use. That takes three things, in order: **scores people can trust**, **no setup for the user**, and **infrastructure that can handle the load safely**.

Recommended order: finish Phase 0, then do the evaluation set and JD classification from Phase 1. Making the product bigger only helps once the score is something people can trust.

---

## Phase 0: Fix what's broken (about 1 week) ✅ done

These problems quietly hurt trust today.

- [x] **The ATS check flags every apostrophe.** `src/ats.py:47` uses `[""'']`, which contains straight quotes, not curly ones. So "I'm" or "company's" counts as a "smart quote" warning, and almost every resume gets a false warning. Use `[“”‘’]`.
- [x] **Skill matching has false positives.** `go`, `rest`, `api`, `lambda` and `spark` match ordinary English ("go-to", "the rest of", "spark interest"). Require context, or match these only in skills sections or near other tech terms.
- [x] **Add skill synonyms.** JS vs. JavaScript, k8s vs. Kubernetes, Postgres vs. PostgreSQL, TF vs. TensorFlow, and so on.
- [x] **Fix the dynamic "missing skills" check.** `app/app.py` compares against `set(resume_raw.split())`, which is case-sensitive and breaks on punctuation. "LangChain," with a comma counts as missing. Normalize case and strip punctuation, or reuse `extract_skills`.
- [x] **Stop inflating section scores.** When a resume has no Projects (or Skills/Experience) section, the code falls back to the full resume, so you get a score for a section that doesn't exist. Leave missing sections out and let `weighted_overall` share their weight among the sections that are there.
- [x] **Rewrite the template suggestions.** `"Built {your whole bullet} to align with X, improving runtime by X%"` produces ungrammatical sentences.
- [x] **Update the Claude model** from `claude-haiku-4-5-20251001` to `claude-haiku-5-5`. Haiku 5.5 thinks by default, so the call now reads text blocks by type and has room for thinking in `max_tokens`.
- [x] **Clean up the repo:**
  - [x] Delete `requirements.txt.bak`.
  - [x] Move the screenshots into `docs/` and give the files names without spaces.
  - [x] Fix the README project tree, which still says `resume-jd-analyzer/`.
  - [x] Add a GitHub Actions workflow that runs pytest and ruff.
  - [x] Pin the dependency versions. Split dev dependencies (pytest) from runtime ones. Python 3.12 is now the supported version (scikit-learn 1.10 needs it).

## Phase 1: Make the score trustworthy (2–4 weeks)

The score is the product. If it feels random, nobody comes back.

- [x] **Build an evaluation set.** Collect 200+ labeled resume/JD pairs across several fields. Check accuracy in CI on every change, so you can show the score is reliable.
  - Done: 70 postings across 23 fields and 14 locations, 210 labeled pairs (`evaluation/`). Not yet run in CI.
  - First set generated with Claude Haiku 5.5 to keep costs low. Later, regenerate it with Claude Opus 5.6 (`--model claude-opus-5-6`, about $6–12) for more realistic text, and check the scores still hold.
- [x] **Classify JD lines before scoring them.** Separate required, preferred, responsibilities, and boilerplate (About us, benefits, EEO text). Today boilerplate pulls the score down and shows up in "weakest requirements".
  - Done (`src/jd_classify.py`): 92% line accuracy; within-job ranking 78% → 85%.
- [ ] **Calibrate the score.** Raw MiniLM cosine scores bunch up between about 0.3 and 0.6, so a 52/100 means nothing to a user. Map scores onto a curve fitted to the evaluation set and show bands: Strong / Fair / Weak match.
- [ ] **Use better models.**
  - [ ] A stronger embedding model (bge or e5 family).
  - [ ] A cross-encoder to re-rank the top matches.
  - [ ] An LLM pass that judges each requirement as met, partly met or missing, and cites the resume line.
- [ ] **Detect skills from a real taxonomy.** Use ESCO or O*NET (thousands of skills, with synonyms and multiple languages) instead of the hard-coded list of about 80.
- [x] **Match required skills and experience.** Compare "5+ years Python" against the dates on the resume.
  - Done: keyword coverage of the posting's required lines (`src/coverage.py`), any field, no fixed skills list; terms only in a skills list earn no credit, so pasting keywords doesn't work. Relevant years from role dates (`src/experience.py`).
  - Overall = 50% semantic + 50% coverage, tuned on half the set and checked on the other half: within-job ranking 85% → 97%, partial vs weak AUC 0.57 → 0.93, and a keyword-stuffed weak resume never beats a genuine strong or partial one.
  - Years are shown but not weighted: adding them lowered ranking accuracy. Seniority (junior/senior titles) is not matched yet.
- [ ] **Parse more formats.** DOCX support, OCR for scanned PDFs, and layout-aware parsing for two-column resumes.
- [ ] **Expand the tests.** Add fixture resumes from several fields, not just software engineering, and get real coverage for every module.

## Phase 2: Make it a real product (1–2 months)

- [ ] **Remove the API-key requirement.** Asking users to paste an Anthropic key stops nearly everyone. Run AI features on the server with your own key, limited per user or IP.
- [ ] **Move off Streamlit.**
  - [ ] Turn `src/` into a Python package behind a FastAPI backend.
  - [ ] Build a Next.js frontend.
  - Why: Streamlit reruns the whole script on every click, works poorly on phones, can't be indexed by search engines, and won't scale.
- [ ] **Rethink the core screen.** Show the resume and JD side by side, with matched and missing requirements highlighted inline. Let users accept a rewrite with one click, then re-score.
- [ ] **Add the features people pay for elsewhere:**
  - [ ] Tailored resume export (DOCX/PDF)
  - [ ] Cover letter generation
  - [ ] Interview questions based on the gaps
  - [ ] Paste a job URL instead of the JD text (LinkedIn, Greenhouse, Lever)
- [ ] **Replace the JSON export with a shareable report**: a PDF, or a link people can send to a mentor.
- [ ] **Meet basic web standards.** Accessibility (WCAG AA), dark mode, and a design that works on phones.

## Phase 3: Trust, privacy and scale (1–2 months, overlaps Phase 2)

Resumes are full of personal information, so this phase decides whether people will trust the site.

- [ ] **Store nothing by default.** Process in memory and say so clearly. Saving to an account is opt-in, with encryption at rest and a one-click delete.
- [ ] **Cover legal basics.**
  - [ ] Privacy policy and terms.
  - [ ] GDPR and CCPA compliance.
  - [ ] A data processing agreement with the LLM provider, and a clear statement on whether data is used for training.
- [ ] **Add accounts.** Sign in with Google, LinkedIn or email. Save resume versions and track applications, with a score history per job.
- [ ] **Infrastructure:**
  - [ ] Docker containers
  - [ ] A queue for LLM calls
  - [ ] Embedding-model inference kept separate from the web servers (torch is about 1–2 GB and makes cold starts slow)
  - [ ] Caching for JD embeddings
  - [ ] Rate limits
  - [ ] Error and usage monitoring (Sentry, PostHog)
- [ ] **Abuse protection.** CAPTCHA on anonymous use, and limits on LLM spending.

## Phase 4: Go global (2–3 months)

- [ ] **Translate the interface**, and support resumes and JDs in other languages with a multilingual embedding model such as multilingual-e5.
- [ ] **Handle regional formats.** CV vs. résumé conventions, photo and age norms (EU vs. US), A4 vs. Letter, and local date formats.
- [ ] **Cover more than tech jobs.** Healthcare, finance, trades, education. The current skill list and action verbs assume software jobs.
- [ ] **Build a browser extension.** Score your resume against any job posting you're viewing on LinkedIn or Indeed. This is the biggest growth lever.
- [ ] **Open up integrations.** A public API and a resume-builder plugin.

## Phase 5: Keep it running and growing

- [ ] **Freemium pricing.**
  - Free tier with limited scans.
  - Pro tier with unlimited tailoring, cover letters and the extension.
  - Licenses for university career centers and bootcamps.
- [ ] **Open source.** Keep the core analyzer open. Add CONTRIBUTING.md, issue templates, "good first issue" labels and a public roadmap.
- [ ] **SEO and growth.** A landing page, guides like "how to beat ATS for [role]", and a Product Hunt or Hacker News launch once Phase 2 is done.
