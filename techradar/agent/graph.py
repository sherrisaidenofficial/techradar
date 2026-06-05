from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from techradar.agent.nodes import (
    assess_gaps,
    decompose_query,
    retrieve_for_gaps,
    retrieve_for_subquestions,
    should_iterate,
    synthesize,
)
from techradar.agent.state import AgentState


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("decompose_query", decompose_query)
    graph.add_node("retrieve_for_subquestions", retrieve_for_subquestions)
    graph.add_node("assess_gaps", assess_gaps)
    graph.add_node("retrieve_for_gaps", retrieve_for_gaps)
    graph.add_node("synthesize", synthesize)

    graph.add_edge(START, "decompose_query")
    graph.add_edge("decompose_query", "retrieve_for_subquestions")
    graph.add_edge("retrieve_for_subquestions", "assess_gaps")

    graph.add_conditional_edges(
        "assess_gaps",
        should_iterate,
        {
            "iterate": "retrieve_for_gaps",
            "synthesize": "synthesize",
        },
    )

    graph.add_edge("retrieve_for_gaps", "assess_gaps")
    graph.add_edge("synthesize", END)

    return graph.compile()


def run(query: str) -> dict:
    graph = build_graph()
    initial_state: AgentState = {
        "query": query,
        "subquestions": [],
        "active_buckets": [],
        "retrieved_chunks": [],
        "intermediate_findings": [],
        "gaps": [],
        "iteration": 0,
        "brief": None,
        "messages": [],
    }
    final_state = graph.invoke(initial_state)
    return final_state["brief"]
