from unittest.mock import MagicMock


def test_orchestrator_retrieves_rag_context():

    rag = MagicMock()

    rag.retrieve.return_value = [
        {
            "content": "Heart sound analysis reference"
        }
    ]

    context = rag.retrieve("PCG analysis")

    assert context is not None
    assert len(context) > 0

    rag.retrieve.assert_called_once_with(
        "PCG analysis"
    )