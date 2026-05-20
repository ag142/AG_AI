# ============================================================
# schemas.py — Pydantic models for ALL structured outputs
#
# Every agent returns one of these validated models.
# This enforces type safety and makes the system inspectable.
# ============================================================

from __future__ import annotations
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator
from enum import Enum


# ──────────────────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────────────────

class RecommendationTier(str, Enum):
    STRONG_MATCH = "Strong Match"
    MODERATE_MATCH = "Moderate Match"
    WEAK_MATCH = "Weak Match"


class FinalRecommendation(str, Enum):
    STRONG_HIRE = "Strong Hire"
    HIRE = "Hire"
    MAYBE = "Maybe"
    NO_HIRE = "No Hire"


class QuestionType(str, Enum):
    CONCEPTUAL = "conceptual"
    PRACTICAL = "practical"
    DEBUGGING = "debugging"
    ARCHITECTURE = "architecture"
    FOLLOWUP = "followup"


class FollowUpDecision(str, Enum):
    CLARIFICATION = "clarification"
    DEEPER = "deeper"
    NEXT_SKILL = "next_skill"
    CONCLUDE = "conclude"


# ──────────────────────────────────────────────────────────
# Resume Parsing
# ──────────────────────────────────────────────────────────

class Education(BaseModel):
    degree: str = ""
    institution: str = ""
    year: Optional[int] = None
    field_of_study: str = ""


class WorkExperience(BaseModel):
    title: str = ""
    company: str = ""
    duration_months: Optional[int] = None
    description: str = ""
    technologies: List[str] = Field(default_factory=list)


class Project(BaseModel):
    name: str = ""
    description: str = ""
    technologies: List[str] = Field(default_factory=list)


class ParsedResume(BaseModel):
    """Structured output from the Resume Parser Agent."""
    candidate_name: str = "Unknown"
    email: str = ""
    phone: str = ""
    location: str = ""
    summary: str = ""
    skills: List[str] = Field(default_factory=list)
    education: List[Education] = Field(default_factory=list)
    experience: List[WorkExperience] = Field(default_factory=list)
    projects: List[Project] = Field(default_factory=list)
    total_experience_years: float = 0.0
    raw_text: str = ""  # kept for RAG chunking; NOT resent to LLM repeatedly

    @field_validator("skills", mode="before")
    @classmethod
    def deduplicate_skills(cls, v):
        """Remove duplicate skills (case-insensitive)."""
        seen, result = set(), []
        for s in v:
            key = s.lower().strip()
            if key not in seen:
                seen.add(key)
                result.append(s.strip())
        return result


# ──────────────────────────────────────────────────────────
# Job Description
# ──────────────────────────────────────────────────────────

class JobDescription(BaseModel):
    """Parsed / understood job description."""
    title: str = ""
    company: str = ""
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    min_experience_years: float = 0.0
    seniority_level: str = "mid"   # junior / mid / senior / lead
    role_summary: str = ""
    raw_text: str = ""


# ──────────────────────────────────────────────────────────
# Stage 1 — Resume Ranking
# ──────────────────────────────────────────────────────────

class ResumeMatchResult(BaseModel):
    """Output from Skill Matching Agent (Stage 1 ranking)."""
    candidate_name: str
    resume_match_score: float = Field(ge=0.0, le=1.0)
    matching_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    transferable_skills: List[str] = Field(default_factory=list)
    strong_areas: List[str] = Field(default_factory=list)
    experience_alignment: str = ""   # short textual note
    recommendation: RecommendationTier = RecommendationTier.WEAK_MATCH

    @field_validator("resume_match_score", mode="before")
    @classmethod
    def clamp_score(cls, v):
        return max(0.0, min(1.0, float(v)))


# ──────────────────────────────────────────────────────────
# Interview State
# ──────────────────────────────────────────────────────────

class InterviewState(BaseModel):
    """Mutable state object maintained throughout the interview."""
    candidate_name: str
    current_skill: str = ""
    questions_asked: int = 0
    followups_used: int = 0          # per-topic counter; resets on skill change
    validated_skills: List[str] = Field(default_factory=list)
    pending_skills: List[str] = Field(default_factory=list)
    asked_question_hashes: List[int] = Field(default_factory=list)  # duplicate guard
    confidence_score: float = 0.5
    interview_complete: bool = False
    last_question: str = ""
    last_answer: str = ""


class GeneratedQuestion(BaseModel):
    """A single interview question with metadata."""
    question_text: str
    question_type: QuestionType
    target_skill: str
    difficulty: int = Field(ge=1, le=5, default=3)   # 1=easy, 5=very hard
    is_followup: bool = False


# ──────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────

class AnswerEvaluation(BaseModel):
    """LLM evaluation of a single candidate answer."""
    technical_score: float = Field(ge=0.0, le=1.0)
    reasoning_score: float = Field(ge=0.0, le=1.0)
    communication_score: float = Field(ge=0.0, le=1.0)
    confidence_estimate: float = Field(ge=0.0, le=1.0)
    follow_up_decision: FollowUpDecision = FollowUpDecision.NEXT_SKILL
    notes: str = ""


class FinalEvaluation(BaseModel):
    """Full evaluation summary after interview completion."""
    candidate_name: str
    resume_score: float = Field(ge=0.0, le=1.0)
    interview_score: float = Field(ge=0.0, le=1.0)
    reasoning_score: float = Field(ge=0.0, le=1.0)
    communication_score: float = Field(ge=0.0, le=1.0)
    confidence_score: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    interview_summary: str = ""
    final_recommendation: FinalRecommendation = FinalRecommendation.MAYBE


# ──────────────────────────────────────────────────────────
# Memory
# ──────────────────────────────────────────────────────────

class CandidateMemory(BaseModel):
    """Summarized memory stored per candidate (NOT raw transcripts)."""
    candidate_name: str
    validated_skills: List[str] = Field(default_factory=list)
    weak_skills: List[str] = Field(default_factory=list)
    interview_summary: str = ""
    resume_match_score: float = 0.0
    interview_score: float = 0.0
    topics_covered: List[str] = Field(default_factory=list)
    question_count: int = 0


# ──────────────────────────────────────────────────────────
# RAG retrieval
# ──────────────────────────────────────────────────────────

class RAGResult(BaseModel):
    """Relevant documents retrieved by the RAG Agent."""
    query: str
    documents: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    retrieval_method: str = "hybrid"  # "vector", "bm25", or "hybrid"


# ──────────────────────────────────────────────────────────
# Recruiter chat
# ──────────────────────────────────────────────────────────

class RecruiterQuery(BaseModel):
    query: str
    context_candidate: Optional[str] = None   # filter by candidate name


class RecruiterResponse(BaseModel):
    answer: str
    supporting_data: Optional[Dict[str, Any]] = None