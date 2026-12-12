"""Pydantic v2 domain models for TalentScout AI."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from scout.config import SUPPORTED_ADZUNA_COUNTRIES

WorkArrangement = Literal["onsite", "hybrid", "remote", "flexible", "unspecified"]
ConfidenceTag = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
SalaryPeriod = Literal["annual", "monthly", "weekly", "hourly", "unknown"]
RunStatus = Literal[
    "running",
    "awaiting_clarification",
    "awaiting_plan_approval",
    "completed",
    "completed_with_warnings",
    "needs_input",
    "failed",
    "cancelled",
]


def _normalize_country_code(value: str | None) -> str:
    code = (value or "us").strip().lower()
    aliases = {"uk": "gb", "usa": "us", "united states": "us", "india": "in", "germany": "de"}
    code = aliases.get(code, code)
    if code not in SUPPORTED_ADZUNA_COUNTRIES:
        raise ValueError(
            f"Unsupported Adzuna country code '{value}'. "
            f"Supported: {sorted(SUPPORTED_ADZUNA_COUNTRIES)}"
        )
    return code


class HiringRequest(BaseModel):
    """Normalized hiring request extracted from natural-language input."""

    raw_request: str
    normalized_role: str | None = None
    location: str | None = None
    country_code: str = "us"
    seniority: str | None = None
    work_arrangement: WorkArrangement = "unspecified"
    preferred_currency: str | None = None
    is_ambiguous: bool = False
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)

    @field_validator("country_code")
    @classmethod
    def validate_country_code(cls, v: str) -> str:
        return _normalize_country_code(v)

    @field_validator("preferred_currency")
    @classmethod
    def normalize_currency(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        return v.strip().upper()


class IntakeAssessment(BaseModel):
    """Structured LLM output for intake extraction and ambiguity evaluation."""

    normalized_role: str | None = Field(
        default=None,
        description="Specific target job role if unambiguous, else null.",
    )
    location: str | None = Field(
        default=None,
        description="Target city, state, region, or 'remote' if specified.",
    )
    country_code: str = Field(
        default="us",
        description="Two-letter lowercase Adzuna country code (e.g. 'us', 'gb', 'in').",
    )
    seniority: str | None = Field(
        default=None,
        description="Experience level if specified (e.g. Junior, Mid-level, Senior, Staff).",
    )
    work_arrangement: WorkArrangement = "unspecified"
    preferred_currency: str | None = Field(
        default=None,
        description="3-letter ISO currency code if explicitly requested or implied by country.",
    )
    is_ambiguous: bool = Field(
        description="True only if critical fields (specific role or actionable location) are genuinely ambiguous."
    )
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list, max_length=3)

    @field_validator("country_code")
    @classmethod
    def validate_country_code(cls, v: str) -> str:
        return _normalize_country_code(v)


class Clarification(BaseModel):
    """Recorded human-in-the-loop clarification round."""

    round_number: int = Field(ge=1)
    questions: list[str] = Field(default_factory=list)
    answers: list[str] = Field(default_factory=list)
    is_sufficient: bool = True


class SearchPlan(BaseModel):
    """Structured search specification and retry constraints."""

    primary_title: str = Field(min_length=2)
    title_variants: list[str] = Field(default_factory=list)
    location: str = Field(min_length=1)
    country_code: str
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=100, ge=1, le=500)
    min_relevant_postings: int = Field(default=30, ge=1, le=500)
    filters: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    broadening_reason: str | None = None
    revision: int = Field(default=1, ge=1)

    @field_validator("country_code")
    @classmethod
    def validate_country_code(cls, v: str) -> str:
        return _normalize_country_code(v)


class SearchPlanApprovalResponse(BaseModel):
    """Validated user response for optional search plan approval interrupt."""

    action: Literal["approve", "edit", "cancel"]
    primary_title: str | None = None
    title_variants: list[str] | None = None
    location: str | None = None
    max_days_old: int | None = Field(default=None, ge=1, le=365)
    target_postings: int | None = Field(default=None, ge=1, le=500)
    filters: dict[str, Any] | None = None


class SearchAttemptRecord(BaseModel):
    """Execution record for a single jobs API search request."""

    attempt_number: int = Field(ge=1)
    query_title: str
    location: str
    country_code: str
    page: int = Field(ge=1)
    max_days_old: int = Field(ge=1)
    api_reported_count: int | None = None
    fetched_count: int = Field(default=0, ge=0)
    new_unique_count: int = Field(default=0, ge=0)
    status: Literal["ok", "partial", "error"] = "ok"
    error_message: str | None = None
    broadening_reason: str | None = None
    timestamp: str


class JobPosting(BaseModel):
    """Normalized job posting retrieved from an external jobs provider."""

    posting_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    employer: str = "Unknown"
    location: str = "Unspecified"
    country: str = "us"
    description: str = ""
    posting_date: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: SalaryPeriod = "unknown"
    salary_is_predicted: bool = False
    employment_type: str | None = None
    source_url: str | None = None
    source_provider: str = "adzuna"
    collected_at: str
    query_tag: str | None = None

    @field_validator("country")
    @classmethod
    def validate_country(cls, v: str) -> str:
        return _normalize_country_code(v)


class PostingExtraction(BaseModel):
    """Structured semantic evidence extracted for a single job posting."""

    posting_id: str
    is_relevant: bool
    relevance_reason: str
    normalized_title_family: str
    employer_name: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    explicit_salary_min: float | None = None
    explicit_salary_max: float | None = None
    explicit_salary_currency: str | None = None
    explicit_salary_period: SalaryPeriod = "unknown"
    compensation_ambiguity: str | None = None
    observations: list[str] = Field(default_factory=list)


class BatchExtractionOutput(BaseModel):
    """Structured LLM output for a single batch of postings."""

    extractions: list[PostingExtraction] = Field(default_factory=list)


class BatchAnalysis(BaseModel):
    """Persisted batch execution record including status and extracted evidence."""

    batch_id: str
    posting_ids: list[str] = Field(default_factory=list)
    extractions: list[PostingExtraction] = Field(default_factory=list)
    status: Literal["ok", "failed"] = "ok"
    error_message: str | None = None


class SkillStat(BaseModel):
    """Aggregated frequency statistics for a canonical skill."""

    skill: str
    posting_count: int = Field(ge=0)
    percentage: float = Field(ge=0.0, le=100.0)
    required_count: int = Field(default=0, ge=0)
    preferred_count: int = Field(default=0, ge=0)
    supporting_posting_ids: list[str] = Field(default_factory=list)


class CountItem(BaseModel):
    """Name-count pair for title, employer, or geographic distributions."""

    name: str
    count: int = Field(ge=0)
    percentage: float = Field(ge=0.0, le=100.0)


class CompensationStats(BaseModel):
    """Deterministic compensation statistics normalized to annual target currency."""

    target_currency: str
    target_period: Literal["annual"] = "annual"
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    disclosed_count: int = Field(default=0, ge=0)
    disclosure_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    usable_disclosed_count: int = Field(default=0, ge=0)
    predicted_excluded_count: int = Field(default=0, ge=0)
    predicted_median: float | None = None
    excluded_incompatible_count: int = Field(default=0, ge=0)
    exclusion_reasons: list[str] = Field(default_factory=list)
    methodology_notes: list[str] = Field(default_factory=list)
    fx_provenance: str | None = None


class DemandStats(BaseModel):
    """Deterministic demand and coverage statistics."""

    api_reported_max_count: int | None = None
    raw_fetched_count: int = Field(default=0, ge=0)
    duplicate_count: int = Field(default=0, ge=0)
    excluded_irrelevant_count: int = Field(default=0, ge=0)
    unique_relevant_count: int = Field(default=0, ge=0)
    analyzed_relevant_count: int = Field(default=0, ge=0)
    posted_last_7_days: int = Field(default=0, ge=0)
    posted_last_7_days_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    posted_last_14_days: int = Field(default=0, ge=0)
    posted_last_14_days_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    unique_employers_count: int = Field(default=0, ge=0)
    top_employers: list[CountItem] = Field(default_factory=list)
    title_distribution: list[CountItem] = Field(default_factory=list)
    location_distribution: list[CountItem] = Field(default_factory=list)


class MarketStatistics(BaseModel):
    """Combined deterministic market statistics."""

    demand: DemandStats
    compensation: CompensationStats
    top_skills: list[SkillStat] = Field(default_factory=list)
    demand_confidence: ConfidenceTag
    compensation_confidence: ConfidenceTag
    skills_confidence: ConfidenceTag
    failed_batches_count: int = Field(default=0, ge=0)
    total_batches_count: int = Field(default=0, ge=0)


class EvidenceReference(BaseModel):
    """Traceable reference to a retrieved job posting."""

    posting_id: str
    title: str | None = None
    employer: str | None = None
    source_url: str | None = None
    excerpt: str | None = None


class MarketInsight(BaseModel):
    """Evidence-backed market insight with explicit confidence and denominator."""

    dimension: str
    finding: str
    confidence: ConfidenceTag
    supporting_postings: int = Field(ge=0)
    denominator: int = Field(ge=0)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    caveat: str | None = None


class Recommendations(BaseModel):
    """Actionable recruiting recommendations grounded in market evidence."""

    suggested_job_title: str
    suggested_salary_min: float | None = None
    suggested_salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: SalaryPeriod | None = None
    salary_rationale: str | None = None
    top_skills_to_lead: list[str] = Field(default_factory=list)
    recruiting_recommendations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_salary_range(self) -> Recommendations:
        if (
            self.suggested_salary_min is not None
            and self.suggested_salary_max is not None
            and self.suggested_salary_min > self.suggested_salary_max
        ):
            raise ValueError("suggested_salary_min cannot exceed suggested_salary_max")
        return self


class HiringOutlook(BaseModel):
    """Directional posting-side hiring outlook assessment."""

    label: HiringOutlookLabel
    confidence: ConfidenceTag
    reason: str
    uncertainty_disclosure: str
    is_directional_posting_side: bool = True


class RunNotes(BaseModel):
    """Full audit trail and methodology disclosure for a scout run."""

    original_request: str
    clarifications: list[Clarification] = Field(default_factory=list)
    search_plan: SearchPlan | None = None
    search_attempts: list[SearchAttemptRecord] = Field(default_factory=list)
    raw_postings_count: int = 0
    duplicate_postings_count: int = 0
    excluded_postings_count: int = 0
    unique_relevant_postings_count: int = 0
    analyzed_postings_count: int = 0
    failed_batches_count: int = 0
    exclusions_summary: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    data_source: str = "Adzuna Jobs API"
    collection_timestamp: str
    failures_and_warnings: list[str] = Field(default_factory=list)
    data_quality_limitations: list[str] = Field(default_factory=list)
    is_deterministic_fallback: bool = False


class BriefNarrative(BaseModel):
    """Structured LLM output for the market brief narrative sections."""

    executive_summary: str
    insights: list[MarketInsight] = Field(min_length=1)
    recommendations: Recommendations


class MarketBrief(BaseModel):
    """Final validated talent market brief shared with customers."""

    role: str
    location: str
    country_code: str
    executive_summary: str
    statistics: MarketStatistics
    insights: list[MarketInsight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class UserPreferences(BaseModel):
    """Cross-thread user preferences stored in LangGraph InMemoryStore."""

    user_id: str = "default"
    default_currency: str | None = None
    preferred_location: str | None = None
    enable_plan_approval: bool | None = None
