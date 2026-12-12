"""Tests for deterministic compensation normalization and pooled quartiles."""

from __future__ import annotations

from scout.analysis.compensation import compute_compensation_stats
from scout.schemas import JobPosting


def _sal_posting(
    pid: str,
    smin: float | None,
    smax: float | None,
    *,
    currency: str = "USD",
    period: str = "annual",
    predicted: bool = False,
    emp_type: str | None = "full_time",
) -> JobPosting:
    return JobPosting(
        posting_id=pid,
        title="Backend Engineer",
        employer="TechCo",
        location="Austin, TX",
        country="us",
        description="Build APIs.",
        salary_min=smin,
        salary_max=smax,
        salary_currency=currency,
        salary_period=period,  # type: ignore[arg-type]
        salary_is_predicted=predicted,
        employment_type=emp_type,
        collected_at="2026-12-12T00:00:00Z",
    )


def test_compensation_normalization_excludes_predicted_invalid_and_unconverted_currencies() -> None:
    postings = [
        _sal_posting("1", 100000, 120000, period="annual"),  # midpoint 110,000
        _sal_posting("2", 10000, 10000, period="monthly"),  # 120,000
        _sal_posting("3", 50, 50, period="hourly"),  # 50 * 2080 = 104,000
        _sal_posting("4", 50, 50, period="hourly", emp_type="part_time"),  # excluded
        _sal_posting("5", 150000, 100000, period="annual"),  # invalid max < min
        _sal_posting("6", None, None),  # missing
        _sal_posting("7", 130000, 130000, predicted=True),  # predicted excluded
        _sal_posting("8", 80000, 80000, currency="GBP", period="annual"),  # incompatible currency
    ]
    stats = compute_compensation_stats(postings, target_currency="USD")

    # Usable disclosed values: [104000, 110000, 120000]
    assert stats.usable_disclosed_count == 3
    assert stats.disclosed_count == 6  # postings 1,2,3,4,5,8
    assert stats.predicted_excluded_count == 1
    assert stats.predicted_median == 130000.0
    assert stats.excluded_incompatible_count == 3  # postings 4, 5, 8
    assert stats.median == 110000.0
    assert stats.p25 == 107000.0
    assert stats.p75 == 115000.0


def test_explicit_fx_rate_converts_currency_with_provenance() -> None:
    postings = [
        _sal_posting("1", 100000, 100000, currency="USD", period="annual"),
        _sal_posting("2", 100000, 100000, currency="GBP", period="annual"),
    ]
    stats = compute_compensation_stats(
        postings,
        target_currency="USD",
        fx_rates={"GBP_USD": 1.25},
        fx_rates_as_of="2026-12-12",
    )
    assert stats.usable_disclosed_count == 2
    assert stats.median == 112500.0
    assert stats.fx_provenance is not None
    assert "2026-12-12" in stats.fx_provenance
