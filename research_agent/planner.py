from __future__ import annotations

from typing import List

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from .schemas import ResearchPlan


class Planner:
    """Decomposes research query into actionable plan."""

    def __init__(self, llm: Runnable) -> None:
        self.llm = llm
        self.parser = PydanticOutputParser(pydantic_object=ResearchPlan)
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a senior research planner. Break the question into 3-7 "
                    "sub-questions and include a practical research strategy. "
                    "Return only valid JSON.",
                ),
                (
                    "human",
                    "Question: {question}\n"
                    "Constraints: prefer diverse sources, include policy/economic/technical"
                    " angles when relevant.\n"
                    "{format_instructions}",
                ),
            ]
        )

    async def create_plan(self, question: str) -> ResearchPlan:
        chain = self.prompt | self.llm | self.parser
        return await chain.ainvoke(
            {"question": question, "format_instructions": self.parser.get_format_instructions()}
        )

    @staticmethod
    def fallback_plan(question: str) -> ResearchPlan:
        """Safe fallback in case parser/model fails."""
        sub_questions: List[str] = [
            f"What is the current state of {question}?",
            f"What are the main drivers and constraints for {question}?",
            f"What are short-term and long-term implications of {question}?",
        ]
        return ResearchPlan(
            main_question=question,
            sub_questions=sub_questions,
            research_strategy=(
                "Start with broad context, then gather region-specific evidence, "
                "then compare viewpoints and synthesize consensus and disagreements."
            ),
        )
