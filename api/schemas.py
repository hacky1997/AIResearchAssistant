"""
api/schemas.py

Pydantic models for all API request/response bodies.

Rules:
  - Every endpoint has an explicit request and response model
  - No endpoint returns a raw dict
  - Sensitive fields (api_key) are write-only — never returned in responses
  - Pipeline status uses an enum so the frontend can branch on it safely
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from datetime import datetime

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class PipelineStatus(str, Enum):
    PENDING    = "pending"
    RUNNING    = "running"
    WAITING    = "waiting_for_human"  # HITL pause point
    COMPLETED  = "completed"
    FAILED     = "failed"
    CANCELLED  = "cancelled"


class PipelineStage(str, Enum):
    INPUT_GATEWAY     = "input_gateway"
    LITERATURE_SEARCH = "literature_search"
    Q1_VALIDATION     = "q1_validation"
    SUMMARISATION     = "summarisation"
    VENUE_RANKING     = "venue_ranking"
    GAP_ANALYSIS      = "gap_analysis"
    DATASET_FETCH     = "dataset_fetch"
    LATEX_DRAFT       = "latex_draft"
    HITL_REVIEW       = "hitl_review"
    EXPERIMENT_BUILD  = "experiment_build"
    RESULTS_PARSE     = "results_parse"
    FINAL_PAPER       = "final_paper"
    PPT_GENERATION    = "ppt_generation"


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class SessionCreateRequest(BaseModel):
    """User starts a session by providing their API key(s)."""
    openai_api_key: str = Field(..., min_length=20, description="User's OpenAI API key")
    anthropic_api_key: Optional[str] = Field(None, description="Optional — used for gap analysis")
    mistral_api_key: Optional[str]   = Field(None, description="Optional — used for summarisation")

    @field_validator("openai_api_key")
    @classmethod
    def key_must_look_valid(cls, v: str) -> str:
        if not v.startswith("sk-"):
            raise ValueError("OpenAI API key must start with 'sk-'")
        return v


class SessionCreateResponse(BaseModel):
    session_id: str
    created_at: datetime
    message: str = "Session created. Keys stored for this session only."


class SessionStatusResponse(BaseModel):
    session_id: str
    active: bool
    pipeline_count: int   # how many pipelines this session has run
    created_at: datetime


# ---------------------------------------------------------------------------
# Pipeline — start
# ---------------------------------------------------------------------------

class PipelineStartRequest(BaseModel):
    """
    Start a new research pipeline.
    topic is optional — if omitted, Module 0 runs inference mode.
    """
    session_id: str
    topic: Optional[str]         = Field(None, description="Research topic. Omit to get suggestions.")
    domain_hint: Optional[str]   = Field(None, description="Broad domain hint when topic is omitted.")
    preferred_venues: list[str]  = Field(default_factory=list)
    generate_ppt: bool           = Field(False, description="Whether to generate a PPT at the end.")

    @field_validator("topic")
    @classmethod
    def strip_topic(cls, v: Optional[str]) -> Optional[str]:
        return v.strip() if v else None


class PipelineStartResponse(BaseModel):
    pipeline_id: str
    session_id: str
    status: PipelineStatus
    current_stage: PipelineStage
    message: str


# ---------------------------------------------------------------------------
# Pipeline — status polling
# ---------------------------------------------------------------------------

class StageResult(BaseModel):
    stage: PipelineStage
    status: PipelineStatus
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    summary: Optional[str]        # human-readable one-liner of what was produced
    error: Optional[str]          # populated only if status == FAILED


class PipelineStatusResponse(BaseModel):
    pipeline_id: str
    status: PipelineStatus
    current_stage: Optional[PipelineStage]
    progress_pct: int             # 0–100, computed from completed stages
    stages: list[StageResult]
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# Pipeline — topic suggestions (Module 0 inference path)
# ---------------------------------------------------------------------------

class TopicSuggestion(BaseModel):
    index: int
    topic: str
    domain: str
    sub_domain: Optional[str]
    problem_statement: str
    keywords: list[str]
    why_now: str


class TopicSuggestionsResponse(BaseModel):
    pipeline_id: str
    suggestions: list[TopicSuggestion]
    message: str = "Select a topic by index or provide your own."


class TopicConfirmRequest(BaseModel):
    pipeline_id: str
    selected_index: Optional[int] = Field(None, ge=0)
    custom_topic: Optional[str]   = None

    @field_validator("custom_topic")
    @classmethod
    def strip_custom(cls, v: Optional[str]) -> Optional[str]:
        return v.strip() if v else None


# ---------------------------------------------------------------------------
# Pipeline — HITL (human review of LaTeX draft)
# ---------------------------------------------------------------------------

class HITLReviewRequest(BaseModel):
    pipeline_id: str
    action: str = Field(..., pattern="^(approve|edit|reject)$")
    edited_latex: Optional[str] = None   # populated when action == "edit"
    rejection_reason: Optional[str] = None


class HITLReviewResponse(BaseModel):
    pipeline_id: str
    action_recorded: str
    next_stage: PipelineStage
    message: str


# ---------------------------------------------------------------------------
# Pipeline — results upload (before final paper)
# ---------------------------------------------------------------------------

class ResultsUploadRequest(BaseModel):
    pipeline_id: str
    source: str = Field(..., pattern="^(huggingface|google_drive)$")
    hf_repo_id: Optional[str]     = None   # e.g. "sayak/my-experiment"
    drive_folder_url: Optional[str] = None


class ResultsUploadResponse(BaseModel):
    pipeline_id: str
    files_found: list[str]
    metrics_parsed: dict[str, Any]
    message: str


# ---------------------------------------------------------------------------
# Pipeline — outputs
# ---------------------------------------------------------------------------

class PipelineOutputsResponse(BaseModel):
    pipeline_id: str
    latex_url: Optional[str]        # signed Supabase Storage URL
    pdf_url: Optional[str]
    notebook_url: Optional[str]
    ppt_url: Optional[str]
    summaries_url: Optional[str]    # .md file with all Feynman summaries
    gap_report_url: Optional[str]
    venue_list: list[dict]          # top 10 venues, structured
    expires_at: datetime            # signed URLs expire after 24 hours


# ---------------------------------------------------------------------------
# Error response (used globally via exception handler)
# ---------------------------------------------------------------------------

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str]
    stage: Optional[PipelineStage] = None
