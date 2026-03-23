# Deep Research Agent (DeepAgents + LangChain + LangGraph)

Autonomous research agent that plans, investigates, analyzes, and generates a structured report with citations.

## Features

- Query decomposition into research sub-questions
- Multi-step web research (Tavily)
- Intermediate memory for notes and findings
- Cross-source synthesis and contradiction-aware analysis
- Structured output via Pydantic schemas
- Async LangGraph workflow orchestration
- OpenAI or Anthropic model support

## Project Structure

```text
research_agent/
  __init__.py
  agent.py
  planner.py
  researcher.py
  analyst.py
  tools.py
  memory.py
  schemas.py
  workflow.py
  report_generator.py
  main.py
main.py
requirements.txt
```

## Installation

1. Create and activate virtual environment:

```bash
python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment variables:

```bash
copy .env.example .env
```

Set:
- `TAVILY_API_KEY` (required)
- `OPENAI_API_KEY` (for OpenAI models)
- `ANTHROPIC_API_KEY` (for Anthropic models)

## Run

OpenAI example:

```bash
python main.py --question "What are the economic impacts of AI automation in Southeast Asia?" --provider openai --model gpt-4o-mini
```

Anthropic example:

```bash
python main.py --question "What are the economic impacts of AI automation in Southeast Asia?" --provider anthropic --model claude-3-5-haiku-latest
```

The CLI prints a JSON report with:

- `title`
- `overview`
- `key_findings`
- `detailed_analysis`
- `sources`

## Notes

- The agent includes an optional DeepAgents compatibility check (`deepagents_enabled` in `ResearchAgent`).
- You can extend `agent.py` to register this workflow inside your DeepAgents runtime if your environment uses a specific DeepAgents adapter.
