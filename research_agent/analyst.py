from __future__ import annotations

from collections import Counter
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from .schemas import ResearchFinding


class Analyst:
    """Synthesizes evidence, checks contradictions, and drafts conclusions."""

    def __init__(self, llm: Runnable) -> None:
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a senior research analyst. Compare findings, identify "
                    "consensus and contradictions, and produce rigorous synthesis "
                    "with caveats and confidence statements.",
                ),
                (
                    "human",
                    "Main question: {main_question}\n"
                    "Findings:\n{findings_text}\n\n"
                    "Return a concise analysis with:\n"
                    "1) consensus points\n"
                    "2) contradictions\n"
                    "3) confidence assessment\n"
                    "4) implications",
                ),
            ]
        )

    async def synthesize(self, main_question: str, findings: List[ResearchFinding]) -> str:
        lines: List[str] = []
        for idx, finding in enumerate(findings, start=1):
            points = "; ".join(finding.key_points[:4]) if finding.key_points else "No key points"
            lines.append(
                f"{idx}. Source={finding.source}, credibility={finding.credibility_score:.2f}, "
                f"summary={finding.summary}, points={points}"
            )
        findings_text = "\n".join(lines) if lines else "No findings collected."
        chain = self.prompt | self.llm
        try:
            response = await chain.ainvoke(
                {"main_question": main_question, "findings_text": findings_text}
            )
            return response.content if hasattr(response, "content") else str(response)
        except Exception:
            # Fallback keeps the workflow usable when provider quota/rate limits occur.
            return self._fallback_synthesis(main_question=main_question, findings=findings)

    @staticmethod
    def _fallback_synthesis(main_question: str, findings: List[ResearchFinding]) -> str:
        if not findings:
            return (
                f"Main question: {main_question}\n"
                "Consensus points: Not enough evidence collected.\n"
                "Contradictions: Unable to assess due to missing findings.\n"
                "Confidence assessment: Low.\n"
                "Implications: Re-run with valid model quota/API keys to complete synthesis."
            )

        high_cred = [f for f in findings if f.credibility_score >= 0.7]
        avg_cred = sum(f.credibility_score for f in findings) / len(findings)
        domains = [str(f.source).split("/")[2] for f in findings if "://" in str(f.source)]
        top_domains = Counter(domains).most_common(5)
        contradictions = [
            f.contradiction_notes
            for f in findings
            if f.contradiction_notes and f.contradiction_notes.strip()
        ]

        consensus_points = [
            fp for f in sorted(high_cred, key=lambda x: x.credibility_score, reverse=True)[:5]
            for fp in f.key_points[:1]
        ]
        if not consensus_points:
            consensus_points = [f.summary for f in findings[:5]]

        confidence = "High" if avg_cred >= 0.75 else "Medium" if avg_cred >= 0.55 else "Low"
        domain_str = ", ".join(f"{d} ({c})" for d, c in top_domains) or "N/A"
        contradiction_str = (
            "; ".join(contradictions[:3]) if contradictions else "No explicit contradictions detected."
        )

        return (
            f"Main question: {main_question}\n"
            f"Consensus points: {' | '.join(consensus_points)}\n"
            f"Contradictions: {contradiction_str}\n"
            f"Confidence assessment: {confidence} (average credibility={avg_cred:.2f}).\n"
            "Implications: Findings suggest directional evidence but should be validated with additional "
            f"high-quality sources. Most frequent source domains: {domain_str}."
        )
