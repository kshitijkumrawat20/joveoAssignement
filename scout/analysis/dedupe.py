"""Conservative deduplication and baseline relevance filtering for job postings."""

from __future__ import annotations

import re
from dataclasses import dataclass

from scout.schemas import JobPosting

_LEGAL_SUFFIXES = re.compile(
    r"\b(inc|incorporated|llc|ltd|limited|corp|corporation|pvt|private|plc|gmbh|co)\b\.?",
    re.IGNORECASE,
)
_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE = re.compile(r"\s+")

_ROLE_STOPWORDS = frozenset(
    {
        "senior",
        "sr",
        "junior",
        "jr",
        "mid",
        "level",
        "lead",
        "principal",
        "staff",
        "associate",
        "intern",
        "i",
        "ii",
        "iii",
        "remote",
        "hybrid",
        "onsite",
        "the",
        "and",
        "for",
        "with",
        "in",
    }
)


def _normalize_text(value: str) -> str:
    lowered = _NON_ALNUM.sub(" ", value.lower())
    return _WHITESPACE.sub(" ", lowered).strip()


def _normalize_employer(employer: str) -> str:
    cleaned = _LEGAL_SUFFIXES.sub("", employer.lower())
    return _normalize_text(cleaned)


def _token_set(text: str) -> set[str]:
    return {tok for tok in _normalize_text(text).split() if len(tok) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_posting_relevant_heuristic(
    posting: JobPosting,
    target_role: str,
    title_variants: list[str] | None = None,
) -> tuple[bool, str | None]:
    """Conservative deterministic relevance check to catch clearly unrelated postings.

    Note: Distinct vacancies with generic titles may still be refined by LLM batch
    classification; this check blocks obvious false positives before counting toward
    minimum relevant thresholds.
    """
    candidates = [target_role, *(title_variants or [])]
    core_tokens: set[str] = set()
    for cand in candidates:
        for tok in _normalize_text(cand).split():
            if tok not in _ROLE_STOPWORDS and len(tok) > 1:
                core_tokens.add(tok)

    if not core_tokens:
        return True, None

    title_norm = _normalize_text(posting.title)
    desc_norm = _normalize_text(posting.description[:600])
    combined = f"{title_norm} {desc_norm}"
    combined_tokens = set(combined.split())

    overlap = core_tokens & combined_tokens
    if not overlap:
        return False, f"No overlap with target role keywords ({sorted(core_tokens)})"

    # Guard against common cross-discipline false positives when searching 'engineer' or 'analyst'
    if "software" in core_tokens and "software" not in combined_tokens:
        software_signals = {
            "python",
            "java",
            "javascript",
            "typescript",
            "golang",
            "backend",
            "frontend",
            "fullstack",
            "api",
            "microservices",
            "cloud",
            "developer",
        }
        if not (software_signals & combined_tokens):
            return False, "Missing software engineering signals in title or description"

    if (
        ("data" in core_tokens and "analyst" in core_tokens)
        and "data" not in title_norm
        and "analyst" not in title_norm
        and "analytics" not in title_norm
        and "bi" not in title_norm.split()
    ):
        return False, "Posting title does not indicate an analytics/data role"

    return True, None


@dataclass(frozen=True)
class DedupeResult:
    """Outcome of deduplicating and filtering raw retrieved postings."""

    relevant_postings: list[JobPosting]
    raw_count: int
    duplicate_count: int
    excluded_count: int
    relevant_count: int
    exclusion_reasons: list[str]


def deduplicate_and_filter_postings(
    postings: list[JobPosting],
    *,
    target_role: str,
    title_variants: list[str] | None = None,
) -> DedupeResult:
    """Deduplicate by provider ID first, then conservative content fingerprint, then filter."""
    seen_ids: set[str] = set()
    # Map (normalized_employer, normalized_title, normalized_location) -> list of kept postings
    fingerprint_buckets: dict[tuple[str, str, str], list[tuple[JobPosting, set[str]]]] = {}

    unique_postings: list[JobPosting] = []
    duplicate_count = 0

    for posting in postings:
        if posting.posting_id in seen_ids:
            duplicate_count += 1
            continue
        seen_ids.add(posting.posting_id)

        fp_key = (
            _normalize_employer(posting.employer),
            _normalize_text(posting.title),
            _normalize_text(posting.location),
        )
        desc_tokens = _token_set(posting.description)

        is_dup = False
        for existing_posting, existing_tokens in fingerprint_buckets.get(fp_key, []):
            # Require high description overlap (or identical empty description) so distinct
            # openings with the same employer/title/location are not blindly merged.
            if (
                (not desc_tokens and not existing_tokens)
                or (
                    desc_tokens
                    and existing_tokens
                    and _jaccard(desc_tokens, existing_tokens) >= 0.78
                )
            ) and (
                posting.salary_min == existing_posting.salary_min
                and posting.salary_max == existing_posting.salary_max
            ):
                is_dup = True
                break

        if is_dup:
            duplicate_count += 1
            continue

        fingerprint_buckets.setdefault(fp_key, []).append((posting, desc_tokens))
        unique_postings.append(posting)

    relevant: list[JobPosting] = []
    excluded_count = 0
    exclusion_reasons: list[str] = []

    for posting in unique_postings:
        ok, reason = is_posting_relevant_heuristic(posting, target_role, title_variants)
        if ok:
            relevant.append(posting)
        else:
            excluded_count += 1
            if reason and len(exclusion_reasons) < 15:
                exclusion_reasons.append(f"{posting.posting_id} ({posting.title}): {reason}")

    return DedupeResult(
        relevant_postings=relevant,
        raw_count=len(postings),
        duplicate_count=duplicate_count,
        excluded_count=excluded_count,
        relevant_count=len(relevant),
        exclusion_reasons=exclusion_reasons,
    )
