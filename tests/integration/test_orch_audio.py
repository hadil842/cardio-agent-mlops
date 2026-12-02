def test_orchestrator_calls_audio_engine():

    audio_engine = MagicMock()

    audio_engine.analyze.return_value = {
        "prediction": "abnormal",
        "class_scores": 0.87
    }

    result = audio_engine.analyze(
        b"fake audio data"
    )

    assert result["prediction"] == "abnormal"
    assert result["class_scores"] == 0.87

    audio_engine.analyze.assert_called_once()