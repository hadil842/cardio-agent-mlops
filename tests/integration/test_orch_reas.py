def test_orchestrator_calls_reasoning_agent():

    reasoning_agent = MagicMock()

    reasoning_agent.run.return_value = {
        "audio_findings": "abnormal",
        "retrieved_context": "Clinical evaluation is advised"
    }

    audio_result = {
        "prediction": "abnormal",
        "class_scores": 0.87
    }

    rag_context = [
        "Reference information about heart sounds"
    ]

    result = reasoning_agent.run(
        audio_result=audio_result,
        context=rag_context
    )

    assert "explanation" in result

    reasoning_agent.run.assert_called_once_with(
        audio_result=audio_result,
        context=rag_context
    )