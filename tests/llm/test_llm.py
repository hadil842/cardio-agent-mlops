
import pytest
from unittest.mock import MagicMock

# À remplacer par les imports réels de ton projet
from reasoning_agent.validator import validate_llm_response


@pytest.fixture
def valid_llm_response():
    return {
        "audio_findings": "normal",
        "retrieved_context": "No significant abnormality detected.",
        "recommendation": "Clinical correlation is recommended."
    }


def test_llm_response_is_valid(valid_llm_response):
    """La réponse du LLM respecte le format attendu."""
    assert validate_llm_response(valid_llm_response) is True


def test_llm_missing_required_field():
    """La réponse doit contenir tous les champs obligatoires."""
    response = {
       "audio_findings": "normal"
    }

    assert validate_llm_response(response) is False


def test_llm_invalid_classification():
    """La classification doit appartenir aux valeurs autorisées."""
    response = {
        "audio_findings": "unknown_class",
        "class_scores": 0.95,
        "retrieved_context": "Example explanation",
        "recommendation": "Clinical correlation recommended."
    }

    assert validate_llm_response(response) is False


def test_llm_invalid_confidence():
    """La confiance doit être comprise entre 0 et 1."""
    response = {
        "audio_findings": "normal",
        "class_scores": 1.5,
        "retrieved_context": "Example explanation",
        "recommendation": "Clinical correlation recommended."
    }

    assert validate_llm_response(response) is False


def test_llm_empty_response():
    """Une réponse vide doit être rejetée."""
    assert validate_llm_response({}) is False


def test_llm_invalid_response_type():
    """Une réponse qui n'est pas un dictionnaire doit être rejetée."""
    assert validate_llm_response("This is not JSON") is False
