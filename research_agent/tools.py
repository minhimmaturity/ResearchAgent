from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx
from bs4 import BeautifulSoup
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from .memory import ResearchMemory


class WebSearchInput(BaseModel):
    query: str = Field(..., description="Search query")
    max_results: int = Field(default=5, ge=1, le=10)


class WebSearchTool(BaseTool):
    """Web search tool using Tavily API."""

    name: str = "web_search"
    description: str = "Search the web for a given research query."
    args_schema: type[BaseModel] = WebSearchInput

    api_key: str
    timeout_seconds: int = 20

    def _run(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        return self._search(query=query, max_results=max_results)

    async def _arun(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        return await self._asearch(query=query, max_results=max_results)

    def _search(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        response = httpx.post(
            "https://api.tavily.com/search",
            json={
                "api_key": self.api_key,
                "query": query,
                "max_results": max_results,
                "include_answer": False,
                "include_raw_content": False,
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("results", [])

    async def _asearch(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.api_key,
                    "query": query,
                    "max_results": max_results,
                    "include_answer": False,
                    "include_raw_content": False,
                },
            )
            response.raise_for_status()
            data = response.json()
            return data.get("results", [])


class WebpageReaderInput(BaseModel):
    url: str = Field(..., description="URL to fetch")
    max_chars: int = Field(default=6000, ge=500, le=30000)


class WebpageReader(BaseTool):
    """Reads webpage text and returns compact clean content."""

    name: str = "webpage_reader"
    description: str = "Fetch and extract readable text from a webpage URL."
    args_schema: type[BaseModel] = WebpageReaderInput
    timeout_seconds: int = 20
    user_agent: str = "ResearchAgent/1.0 (+https://example.local)"

    def _run(self, url: str, max_chars: int = 6000) -> str:
        return self._read(url=url, max_chars=max_chars)

    async def _arun(self, url: str, max_chars: int = 6000) -> str:
        return await self._aread(url=url, max_chars=max_chars)

    def _read(self, url: str, max_chars: int) -> str:
        headers = {"User-Agent": self.user_agent}
        response = httpx.get(url, headers=headers, timeout=self.timeout_seconds)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:max_chars]

    async def _aread(self, url: str, max_chars: int) -> str:
        headers = {"User-Agent": self.user_agent}
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            text = " ".join(soup.get_text(separator=" ").split())
            return text[:max_chars]


class NoteTakerInput(BaseModel):
    question: str = Field(..., description="Associated sub-question")
    note: str = Field(..., description="Intermediate note to store")


class NoteTaker(BaseTool):
    """Stores notes in shared research memory."""

    name: str = "note_taker"
    description: str = "Persist intermediate notes linked to a sub-question."
    args_schema: type[BaseModel] = NoteTakerInput

    memory: Optional[ResearchMemory] = None

    def _run(self, question: str, note: str) -> str:
        if self.memory is None:
            return "No memory attached."
        self.memory.add_note(question, note)
        return "Note stored."

    async def _arun(self, question: str, note: str) -> str:
        return self._run(question=question, note=note)
