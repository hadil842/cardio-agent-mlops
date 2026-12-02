import pytest
import numpy as np
def validate_analysis_result(result):

    required_fields = [
        "audio_findings",
        "assessment"
    ]

    for field in required_fields:
        if field not in result:
            raise ValueError(f"Missing field: {field}")

    if not isinstance(result["audio_findings"], str):
        raise ValueError("Invalid audio findings")

    assesment= result["assessment"]

    if not isinstance(assesment,str):
        raise ValueError("Invalid assesment")

    return True


def test_valid_analysis_result():
    result = {
        "assesment": "",
        "audio_findings:": "normal"
    }

    assert validate_analysis_result(result) is True


def test_missing_assesmnet():
    result = {
        "audio_findings":"normal"
    }

    with pytest.raises(ValueError):
        validate_analysis_result(result)


def test_invalid_audio_findings():
    result = {
        "audio_findings":"normal",
        "assesment": ""
    }

    with pytest.raises(ValueError):
        validate_analysis_result(result)
