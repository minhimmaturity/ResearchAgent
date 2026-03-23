from __future__ import annotations

from typing import List

from .schemas import ResearchFinding, ResearchReport


class ReportGenerator:
    """Generates final structured research report."""

    @staticmethod
    def generate(
        main_question: str,
        analysis: str,
        findings: List[ResearchFinding],
    ) -> ResearchReport:
        key_findings: List[str] = []
        for finding in sorted(findings, key=lambda f: f.credibility_score, reverse=True)[:8]:
            key_findings.append(f"{finding.summary} (credibility={finding.credibility_score:.2f})")

        unique_sources = list({finding.source for finding in findings})
        return ResearchReport(
            title=f"Research Report: {main_question}",
            overview=(
                "This report synthesizes multi-source web research gathered through "
                "an autonomous planning, investigation, and analysis workflow."
            ),
            key_findings=key_findings,
            detailed_analysis=analysis,
            sources=unique_sources,
        )
