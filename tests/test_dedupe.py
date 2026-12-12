"""Tests for posting deduplication and baseline relevance filtering."""

from __future__ import annotations

from scout.analysis.dedupe import deduplicate_and_filter_postings
from scout.schemas import JobPosting


def _posting(
    pid: str,
    title: str = "Data Analyst",
    employer: str = "Acme Corp",
    location: str = "Bangalore",
    description: str = "Analyze business metrics with SQL and Python.",
) -> JobPosting:
    return JobPosting(
        posting_id=pid,
        title=title,
        employer=employer,
        location=location,
        country="in",
        description=description,
        collected_at="2026-12-12T00:00:00Z",
    )


def test_dedupe_removes_same_provider_id_and_identical_repost() -> None:
    p1 = _posting("adzuna:in:1")
    p1_dup_id = _posting("adzuna:in:1")
    p1_repost = _posting("adzuna:in:2", employer="Acme Corp Inc.")
    # Distinct vacancy with different description must NOT be merged
    p_distinct = _posting(
        "adzuna:in:3",
        description="Lead healthcare clinical claims reporting and hospital KPI dashboards using Tableau and SAS.",
    )

    res = deduplicate_and_filter_postings(
        [p1, p1_dup_id, p1_repost, p_distinct],
        target_role="Data Analyst",
    )
    assert res.raw_count == 4
    assert res.duplicate_count == 2
    assert res.relevant_count == 2
    assert {p.posting_id for p in res.relevant_postings} == {"adzuna:in:1", "adzuna:in:3"}


def test_unrelated_postings_excluded_from_relevant_count() -> None:
    relevant = _posting("adzuna:in:1", title="Senior Data Analyst")
    unrelated = _posting(
        "adzuna:in:2",
        title="Warehouse Forklift Operator",
        description="Operate forklifts and load pallets in distribution warehouse.",
    )
    res = deduplicate_and_filter_postings(
        [relevant, unrelated],
        target_role="Data Analyst",
    )
    assert res.relevant_count == 1
    assert res.excluded_count == 1
