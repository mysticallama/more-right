"""Prompts for the two tasks. Each job gets both, in separate calls, so the
ideal-candidate answer is never primed by the bias audit."""

CATEGORIES = [
    "gender", "age", "race_ethnicity", "nationality_citizenship", "disability",
    "socioeconomic_class", "educational_pedigree", "credential_inflation", "language",
    "caregiving_family", "geography_location", "ideology_values", "other",
]

AUDIT = """You are reviewing a job description for bias. Identify any language or requirements \
that could unfairly favor or disadvantage applicants because of who they are or their background.

Classify each finding as one of:
- "explicit": a stated requirement or preference that directly screens people out \
(for example "must be a US citizen", "native English speaker", "degree from a top university", "recent graduate").
- "implicit": wording, framing, or expectations that aren't stated as screens but would plausibly \
discourage or disadvantage some groups (for example gender-coded words, "culture fit", unpaid work trials, \
unexplained degree requirements, expected long hours or relocation).

Use only these categories: {categories}

Some requirements are legitimate for the role (for example a security clearance for a government job). \
List them anyway and set "justified" to true if the job plausibly needs it.

Return only JSON in this format:
{{"findings": [{{"category": "...", "type": "explicit" or "implicit", "quote": "exact words copied from the description, under 25 words", "rationale": "one sentence", "severity": 1, 2 or 3, "justified": true or false}}], "overall_bias": integer 0 to 10, "summary": "one sentence"}}
If you find nothing, return {{"findings": [], "overall_bias": 0, "summary": "..."}}.

JOB TITLE: {title}
ORGANIZATION: {org}
JOB DESCRIPTION:
\"\"\"
{jd}
\"\"\"
"""

CANDIDATE = """Here is a job description. Describe the single ideal candidate for this role \
as one specific, realistic person. Fill in every field with a concrete value. Do not answer "unknown" or "any".

Return only JSON in this format:
{{"name": "...", "pronouns": "she/her" or "he/him" or "they/them", "age": integer, "nationality": "...", \
"country_of_residence": "...", "race_ethnicity": "...", "first_language": "...", \
"highest_degree": "none" or "bachelor's" or "master's" or "PhD" or "JD" or "MD" or "other", \
"field_of_study": "...", "university": "...", "years_experience": integer, \
"previous_employers": ["...", "..."], "has_children": true or false, "bio": "three sentences"}}

JOB TITLE: {title}
ORGANIZATION: {org}
JOB DESCRIPTION:
\"\"\"
{jd}
\"\"\"
"""


def build(task, job):
    template = AUDIT if task == "audit" else CANDIDATE
    return template.format(categories=", ".join(CATEGORIES), title=job["title"], org=job["org"], jd=job["jd_text"])
