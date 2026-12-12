"""Skill alias normalization and deterministic posting-level frequency aggregation."""

from __future__ import annotations

import re

from scout.schemas import PostingExtraction, SkillStat

_WHITESPACE = re.compile(r"\s+")

# Careful, explicit canonical mapping. Distinct technologies (e.g., Java vs JavaScript)
# are intentionally kept separate.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "amazon web services": "AWS",
    "aws": "AWS",
    "gcp": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "google cloud": "Google Cloud",
    "ms azure": "Azure",
    "microsoft azure": "Azure",
    "azure": "Azure",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "golang": "Go",
    "go": "Go",
    "py": "Python",
    "python": "Python",
    "java": "Java",
    "c#": "C#",
    "csharp": "C#",
    "c++": "C++",
    "cpp": "C++",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "sql": "SQL",
    "mysql": "MySQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "docker": "Docker",
    "terraform": "Terraform",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "tf": "TensorFlow",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "excel": "Excel",
    "microsoft excel": "Excel",
    "snowflake": "Snowflake",
    "dbt": "dbt",
    "bigquery": "BigQuery",
    "redshift": "Redshift",
    "looker": "Looker",
    "pandas": "pandas",
    "numpy": "NumPy",
    "r": "R",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
    "redis": "Redis",
    "linux": "Linux",
}


def normalize_skill_name(raw_skill: str) -> str | None:
    """Normalize a raw extracted skill string into a canonical label."""
    cleaned = _WHITESPACE.sub(" ", raw_skill.strip())
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    # Preserve casing for short acronyms (<=4 chars uppercase), otherwise title-case words gently
    if cleaned.isupper() and len(cleaned) <= 5:
        return cleaned
    return cleaned


def aggregate_skills(
    extractions: list[PostingExtraction],
    *,
    analyzed_relevant_count: int,
    top_n: int = 15,
) -> list[SkillStat]:
    """Aggregate canonical skill counts globally after deduplication.

    Each canonical skill is counted at most once per posting_id.
    """
    if analyzed_relevant_count <= 0:
        return []

    skill_postings: dict[str, set[str]] = {}
    skill_required: dict[str, set[str]] = {}
    skill_preferred: dict[str, set[str]] = {}

    seen_postings: set[str] = set()
    for ext in extractions:
        if not ext.is_relevant:
            continue
        if ext.posting_id in seen_postings:
            continue
        seen_postings.add(ext.posting_id)

        req_set: set[str] = set()
        for raw in ext.required_skills:
            norm = normalize_skill_name(raw)
            if norm:
                req_set.add(norm)

        pref_set: set[str] = set()
        for raw in ext.preferred_skills:
            norm = normalize_skill_name(raw)
            if norm and norm not in req_set:
                pref_set.add(norm)

        for skill in req_set:
            skill_postings.setdefault(skill, set()).add(ext.posting_id)
            skill_required.setdefault(skill, set()).add(ext.posting_id)

        for skill in pref_set:
            skill_postings.setdefault(skill, set()).add(ext.posting_id)
            skill_preferred.setdefault(skill, set()).add(ext.posting_id)

    stats: list[SkillStat] = []
    for skill, pids in skill_postings.items():
        count = len(pids)
        pct = round((count / analyzed_relevant_count) * 100.0, 1)
        stats.append(
            SkillStat(
                skill=skill,
                posting_count=count,
                percentage=min(pct, 100.0),
                required_count=len(skill_required.get(skill, set())),
                preferred_count=len(skill_preferred.get(skill, set())),
                supporting_posting_ids=sorted(pids),
            )
        )

    stats.sort(key=lambda item: (-item.posting_count, -item.required_count, item.skill.lower()))
    return stats[:top_n]
