from __future__ import annotations

from typing import List
from urllib.parse import urlparse

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from .schemas import ResearchFinding
from .tools import NoteTaker, WebSearchTool, WebpageReader


class FindingExtraction(BaseModel):
    summary: str
    key_points: List[str] = Field(default_factory=list)
    credibility_score: float = Field(ge=0.0, le=1.0)


class Researcher:
    """Runs multi-step web research and stores findings."""

    def __init__(
        self,
        llm: Runnable,
        search_tool: WebSearchTool,
        page_reader: WebpageReader,
        note_taker: NoteTaker,
    ) -> None:
        self.llm = llm
        self.search_tool = search_tool
        self.page_reader = page_reader
        self.note_taker = note_taker
        self.extract_parser = PydanticOutputParser(pydantic_object=FindingExtraction)
        self.extract_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a research extraction specialist. Extract key evidence "
                    "for the sub-question and estimate source credibility from 0 to 1. "
                    "Return only valid JSON.",
                ),
                (
                    "human",
                    "Sub-question: {sub_question}\n"
                    "URL: {url}\n"
                    "Source domain: {domain}\n"
                    "Content: {content}\n"
                    "{format_instructions}",
                ),
            ]
        )

    async def investigate_sub_question(
        self,
        main_question: str,
        sub_question: str,
        max_results: int = 4,
    ) -> List[ResearchFinding]:
        findings: List[ResearchFinding] = []
        search_queries = [sub_question, f"{main_question} {sub_question} data report"]

        for query in search_queries:
            results = await self.search_tool.ainvoke({"query": query, "max_results": max_results})
            if not results:
                continue

            for result in results[:max_results]:
                url = result.get("url")
                if not url:
                    continue
                try:
                    content = await self.page_reader.ainvoke({"url": url, "max_chars": 6000})
                except Exception:
                    continue

                parsed = urlparse(url)
                domain = parsed.netloc
                chain = self.extract_prompt | self.llm | self.extract_parser
                try:
                    extracted = await chain.ainvoke(
                        {
                            "sub_question": sub_question,
                            "url": url,
                            "domain": domain,
                            "content": content,
                            "format_instructions": self.extract_parser.get_format_instructions(),
                        }
                    )
                except Exception:
                    continue

                finding = ResearchFinding(
                    source=url,
                    summary=extracted.summary,
                    key_points=extracted.key_points,
                    credibility_score=extracted.credibility_score,
                )
                findings.append(finding)
                await self.note_taker.ainvoke(
                    {
                        "question": sub_question,
                        "note": f"{finding.summary} | Source: {url}",
                    }
                )

        dedup: dict[str, ResearchFinding] = {}
        for finding in findings:
            dedup[str(finding.source)] = finding
        return list(dedup.values())
