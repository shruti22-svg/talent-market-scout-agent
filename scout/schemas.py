"""Pydantic models.

Two kinds:
1. LLM output schemas (IntakeResult, SearchPlan, BatchSkills, BriefDraft) - the model is
   forced to answer in these shapes via `with_structured_output`, so we never parse free text.
2. Data/report models (JobPosting, MarketBrief ...) - validate data from APIs and the final brief.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------------------------------------------------------------- LLM outputs
class IntakeResult(BaseModel):
    """What the model understood from the hiring request (+ any answers so far)."""
    role: Optional[str] = Field(None, description="Specific job role, e.g. 'Data Analyst'. None if not stated.")
    location: Optional[str] = Field(None, description="City or region to search, e.g. 'Bangalore'. None if not stated.")
    country_code: Optional[str] = Field(None, description="ISO 3166 alpha-2 country code in lowercase, e.g. 'in', 'us', 'gb'.")
    seniority: Optional[str] = Field(None, description="e.g. junior, mid, senior, lead. None if not stated.")
    work_mode: Literal["any", "remote", "hybrid", "onsite"] = "any"
    currency: Optional[str] = Field(None, description="ISO currency code the user wants pay reported in, if stated.")
    is_clear: bool = Field(description="True only if role AND location are specific enough to search.")
    clarifying_questions: list[str] = Field(default_factory=list, description="1-3 short targeted questions when not clear.")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made to fill gaps.")

    @field_validator("clarifying_questions")
    @classmethod
    def max_three(cls, v):
        return [q for q in v if q.strip()][:3]


class SearchPlan(BaseModel):
    titles: list[str] = Field(description="1-4 job title variants to search, most relevant first.")
    location: str = Field(description="Location to search, e.g. 'Bangalore' or 'Texas'.")
    country_code: str = Field(description="ISO alpha-2 lowercase country code.")
    max_days_old: int = Field(30, ge=1, le=90, description="Only postings newer than this many days.")
    target_postings: int = Field(150, ge=20, le=250, description="How many postings to aim for.")
    rationale: str = Field("", description="One sentence explaining the plan.")

    @field_validator("titles")
    @classmethod
    def clean_titles(cls, v):
        seen, out = set(), []
        for t in v:
            t = t.strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t[:80])
        if not out:
            raise ValueError("at least one title is required")
        return out[:4]

    @field_validator("country_code")
    @classmethod
    def lower_code(cls, v):
        return v.strip().lower()[:2]


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(description="Skills/tools/technologies the posting asks for.")


class BatchSkills(BaseModel):
    items: list[PostingSkills]


class Insight(BaseModel):
    dimension: Literal["demand", "compensation", "skills", "other"]
    finding: str
    confidence: Confidence
    evidence_count: int = Field(ge=0, description="Number of postings behind this finding.")


class Recommendations(BaseModel):
    job_title: str
    salary_band: str = Field(description="Suggested pay band, or a note that data is insufficient.")
    top_skills: list[str] = Field(description="3-6 skills to lead the job description with.")


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str = Field(description="One line explaining the rating.")


class BriefDraft(BaseModel):
    """The written part of the brief. All numbers come from computed stats we pass in."""
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[Insight] = Field(description="3-6 findings, each with confidence and evidence count.")
    recommendations: Recommendations
    hiring_outlook: HiringOutlook


# ---------------------------------------------------------------- data models
class JobPosting(BaseModel):
    """One job posting, normalised from any provider."""
    id: str
    source: str                      # adzuna | jooble | simulated
    title: str
    company: str = "Unknown"
    location: str = ""
    created: Optional[str] = None    # ISO date
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[str] = None   # year | month | week | day | hour | None (unknown)
    salary_predicted: bool = False   # Adzuna estimates -> not "disclosed"
    salary_text: str = ""
    description: str = ""
    url: str = ""


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA]
    postings_analysed: int
    assumptions: list[str]
    execution_notes: list[str]


class MarketBrief(BaseModel):
    # complete | no_data (searches worked, 0 postings) | data_unavailable (every provider failed)
    status: Literal["complete", "no_data", "data_unavailable"] = "complete"
    request: str
    role: str
    location: str
    generated_at: str
    data_mode: str                   # live | simulated
    data_sources: list[dict]         # provider, title searched, cached?, retrieved_at
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Optional[HiringOutlook]   # None only when job data could not be retrieved
    outlook_confidence: Confidence
    market_stats: dict
    run_notes: RunNotes
