from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .schemas import ResearchFinding


@dataclass
class ResearchMemory:
    """In-memory store for intermediate findings and conclusions."""

    notes_by_question: Dict[str, List[str]] = field(default_factory=dict)
    findings_by_question: Dict[str, List[ResearchFinding]] = field(default_factory=dict)
    intermediate_conclusions: List[str] = field(default_factory=list)

    def add_note(self, question: str, note: str) -> None:
        self.notes_by_question.setdefault(question, []).append(note)

    def add_finding(self, question: str, finding: ResearchFinding) -> None:
        self.findings_by_question.setdefault(question, []).append(finding)

    def add_conclusion(self, conclusion: str) -> None:
        self.intermediate_conclusions.append(conclusion)

    def all_findings(self) -> List[ResearchFinding]:
        findings: List[ResearchFinding] = []
        for question_findings in self.findings_by_question.values():
            findings.extend(question_findings)
        return findings
