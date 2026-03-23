from __future__ import annotations

import argparse
import asyncio
import json
import os

from dotenv import load_dotenv

from .agent import ResearchAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deep Research Agent CLI")
    parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Research question to investigate",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="openai",
        choices=["openai", "anthropic"],
        help="LLM provider",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override default model name",
    )
    return parser.parse_args()


async def _run() -> None:
    load_dotenv()
    args = parse_args()

    agent = ResearchAgent(
        model_provider=args.provider,
        model_name=args.model,
        tavily_api_key=os.getenv("TAVILY_API_KEY"),
    )
    report = await agent.run(args.question)
    print(json.dumps(report.model_dump(), indent=2))


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
