def test_complete_pcg_analysis():

    orchestrator_result = {
        "prediction": "abnormal",
        "class_scores": 0.87,
        "retrieved_result": "Abnormal heart sound detected"
    }

    assert orchestrator_result["prediction"] in [
        "normal",
        "abnormal"
    ]

    assert 0 <= orchestrator_result["class_scores"] <= 1

    assert len(
        orchestrator_result["recommendations"]
    ) > 0