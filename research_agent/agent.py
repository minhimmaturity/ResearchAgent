from __future__ import annotations

import os
from typing import Optional

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from .analyst import Analyst
from .memory import ResearchMemory
from .planner import Planner
from .report_generator import ReportGenerator
from .researcher import Researcher
from .schemas import ResearchReport
from .tools import NoteTaker, WebSearchTool, WebpageReader
from .workflow import build_research_graph


class ResearchAgent:
    """Autonomous deep research agent with planning + synthesis workflow."""

    def __init__(
        self,
        model_provider: str = "openai",
        model_name: Optional[str] = None,
        temperature: float = 0.1,
        tavily_api_key: Optional[str] = None,
    ) -> None:
        self.model_provider = model_provider.lower()
        self.model_name = model_name
        self.temperature = temperature
        self.tavily_api_key = tavily_api_key or os.getenv("TAVILY_API_KEY")

        if not self.tavily_api_key:
            raise ValueError("TAVILY_API_KEY is required for web search.")

        self.llm = self._build_llm()
        self.memory = ResearchMemory()

        self.search_tool = WebSearchTool(api_key=self.tavily_api_key)
        self.page_reader = WebpageReader()
        self.note_taker = NoteTaker(memory=self.memory)

        self.planner = Planner(self.llm)
        self.researcher = Researcher(
            llm=self.llm,
            search_tool=self.search_tool,
            page_reader=self.page_reader,
            note_taker=self.note_taker,
        )
        self.analyst = Analyst(self.llm)
        self.report_generator = ReportGenerator()
        self.graph = build_research_graph(
            planner=self.planner,
            researcher=self.researcher,
            analyst=self.analyst,
            report_generator=self.report_generator,
        )

        # Optional DeepAgents adapter hook.
        # If deepagents is available, this can be expanded to register this
        # workflow as a DeepAgents-compatible runtime agent.
        self.deepagents_enabled = self._check_deepagents()

    def _build_llm(self):
        if self.model_provider == "openai":
            model = self.model_name or "gpt-4o-mini"
            return ChatOpenAI(model=model, temperature=self.temperature)
        if self.model_provider == "anthropic":
            model = self.model_name or "claude-3-5-haiku-latest"
            return ChatAnthropic(model=model, temperature=self.temperature)
        raise ValueError("model_provider must be one of: 'openai', 'anthropic'")

    @staticmethod
    def _check_deepagents() -> bool:
        try:
            __import__("deepagents")
            return True
        except Exception:
            return False

    async def run(self, question: str) -> ResearchReport:
        state = await self.graph.ainvoke(
            {
                "question": question,
                "memory": self.memory,
            }
        )
        return state["report"]
