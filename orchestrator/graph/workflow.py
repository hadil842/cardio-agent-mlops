
from langgraph.graph import StateGraph, START, END

from graph.state import CardioState

from agents.audio_agent import audio_agent
from agents.knowledge_agent import knowledge_agent
from agents.reasoning_agent import reasoning_agent


def build_graph():

    workflow = StateGraph(CardioState)

    workflow.add_node("audio_agent", audio_agent)
    workflow.add_node("knowledge_agent", knowledge_agent)
    workflow.add_node("reasoning_agent", reasoning_agent)

    workflow.add_edge(START, "audio_agent")
    workflow.add_edge("audio_agent", "knowledge_agent")
    workflow.add_edge("knowledge_agent", "reasoning_agent")
    workflow.add_edge("reasoning_agent", END)

    return workflow.compile()


graph = build_graph()
