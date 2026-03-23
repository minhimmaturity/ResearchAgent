from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, HttpUrl


class ResearchPlan(BaseModel):
    """Plan describing how to answer a research question."""

    main_question: str = Field(..., description="Primary research question")
    sub_questions: List[str] = Field(
        default_factory=list,
        description="Decomposed sub-questions to investigate",
    )
    research_strategy: str = Field(
        ..., description="High-level plan describing research order and depth"
    )


class ResearchFinding(BaseModel):
    """Structured finding extracted from one source."""

    source: HttpUrl
    summary: str = Field(..., description="Short summary of relevant information")
    key_points: List[str] = Field(default_factory=list)
    credibility_score: float = Field(
        ..., ge=0.0, le=1.0, description="Estimated source credibility"
    )
    contradiction_notes: Optional[str] = Field(
        default=None,
        description="Potential conflicts with other findings",
    )


class ResearchReport(BaseModel):
    """Final report returned to the user."""

    title: str
    overview: str
    key_findings: List[str]
    detailed_analysis: str
    sources: List[HttpUrl]
