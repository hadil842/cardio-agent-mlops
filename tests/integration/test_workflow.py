import asyncio

from orchestrator.graph import workflow as workflow_module


def test_workflow_passes_state_between_agents(monkeypatch):
    calls = []

    async def audio_node(state):
        calls.append("audio")
        return {"audio_findings": {"prediction": "abnormal"}}

    async def knowledge_node(state):
        calls.append("knowledge")
        assert state["audio_findings"]["prediction"] == "abnormal"
        return {
            "retrieved_context": [
                {
                    "text": "Evidence",
                    "source": "guideline.pdf",
                    "page": 1,
                }
            ]
        }

    async def reasoning_node(state):
        calls.append("reasoning")
        assert state["retrieved_context"][0]["source"] == "guideline.pdf"
        return {
            "final_answer": {
                "status": "supported",
                "assessment": "Needs clinical correlation.",
            }
        }

    monkeypatch.setattr(workflow_module, "audio_agent", audio_node)
    monkeypatch.setattr(workflow_module, "knowledge_agent", knowledge_node)
    monkeypatch.setattr(workflow_module, "reasoning_agent", reasoning_node)
    graph = workflow_module.build_graph()

    result = asyncio.run(
        graph.ainvoke(
            {
                "audio": {
                    "filename": "heart.wav",
                    "content": b"wav",
                    "content_type": "audio/wav",
                }
            }
        )
    )

    assert calls == ["audio", "knowledge", "reasoning"]
    assert result["final_answer"]["status"] == "supported"
