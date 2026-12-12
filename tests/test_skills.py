"""Tests for skill alias normalization and deduplicated global frequency counts."""

from __future__ import annotations

from scout.analysis.skills import aggregate_skills, normalize_skill_name
from scout.schemas import PostingExtraction


def test_skill_aliases_and_distinct_languages() -> None:
    assert normalize_skill_name("Postgres") == "PostgreSQL"
    assert normalize_skill_name("JS") == "JavaScript"
    assert normalize_skill_name("TS") == "TypeScript"
    assert normalize_skill_name("K8s") == "Kubernetes"
    assert normalize_skill_name("Amazon Web Services") == "AWS"
    assert normalize_skill_name("NodeJS") == "Node.js"
    assert normalize_skill_name("Java") == "Java"
    assert normalize_skill_name("JavaScript") == "JavaScript"
    assert normalize_skill_name("Java") != normalize_skill_name("JavaScript")


def test_repeated_skill_and_duplicate_posting_do_not_inflate_counts() -> None:
    ext1 = PostingExtraction(
        posting_id="p1",
        is_relevant=True,
        relevance_reason="Match",
        normalized_title_family="Backend Engineer",
        employer_name="Co",
        required_skills=["Postgres", "PostgreSQL", "JS", "Java"],
        preferred_skills=["PostgreSQL", "JavaScript"],
    )
    # Duplicate extraction for same posting_id should be ignored
    ext1_dup = ext1.model_copy()
    ext2 = PostingExtraction(
        posting_id="p2",
        is_relevant=True,
        relevance_reason="Match",
        normalized_title_family="Backend Engineer",
        employer_name="Co2",
        required_skills=["K8s", "Java"],
    )

    stats = aggregate_skills([ext1, ext1_dup, ext2], analyzed_relevant_count=2)
    by_name = {s.skill: s for s in stats}

    assert by_name["PostgreSQL"].posting_count == 1
    assert by_name["PostgreSQL"].required_count == 1
    assert by_name["PostgreSQL"].preferred_count == 0
    assert by_name["Java"].posting_count == 2
    assert by_name["JavaScript"].posting_count == 1
    assert by_name["Kubernetes"].posting_count == 1
