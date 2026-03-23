from __future__ import annotations

from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph

from .analyst import Analyst
from .memory import ResearchMemory
from .planner import Planner
from .report_generator import ReportGenerator
from .researcher import Researcher
from .schemas import ResearchFinding, ResearchPlan, ResearchReport


class ResearchState(TypedDict, total=False):
    question: str
    plan: ResearchPlan
    findings: List[ResearchFinding]
    analysis: str
    report: ResearchReport
    memory: ResearchMemory


def build_research_graph(
    planner: Planner,
    researcher: Researcher,
    analyst: Analyst,
    report_generator: ReportGenerator,
):
    async def plan_node(state: ResearchState) -> Dict[str, Any]:
        question = state["question"]
        try:
            plan = await planner.create_plan(question)
        except Exception:
            plan = Planner.fallback_plan(question)
        return {"plan": plan}

    async def research_node(state: ResearchState) -> Dict[str, Any]:
        plan = state["plan"]
        memory = state["memory"]
        findings: List[ResearchFinding] = []
        for sub_question in plan.sub_questions:
            sub_findings = await researcher.investigate_sub_question(
                main_question=plan.main_question,
                sub_question=sub_question,
                max_results=3,
            )
            for finding in sub_findings:
                memory.add_finding(sub_question, finding)
            findings.extend(sub_findings)
        return {"findings": findings}

    async def analysis_node(state: ResearchState) -> Dict[str, Any]:
        question = state["question"]
        findings = state.get("findings", [])
        analysis = await analyst.synthesize(question, findings)
        state["memory"].add_conclusion(analysis)
        return {"analysis": analysis}

    async def report_node(state: ResearchState) -> Dict[str, Any]:
        report = report_generator.generate(
            main_question=state["question"],
            analysis=state.get("analysis", "No analysis generated."),
            findings=state.get("findings", []),
        )
        return {"report": report}

    graph_builder = StateGraph(ResearchState)
    graph_builder.add_node("planner", plan_node)
    graph_builder.add_node("researcher", research_node)
    graph_builder.add_node("analyst", analysis_node)
    graph_builder.add_node("reporter", report_node)

    graph_builder.add_edge(START, "planner")
    graph_builder.add_edge("planner", "researcher")
    graph_builder.add_edge("researcher", "analyst")
    graph_builder.add_edge("analyst", "reporter")
    graph_builder.add_edge("reporter", END)

    return graph_builder.compile()
