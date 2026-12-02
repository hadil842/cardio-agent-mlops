import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime

with patch.dict(os.environ, {"PCG_MODEL": "resnet18"}):
    with patch.object(onnxruntime, "InferenceSession", return_value=MagicMock()):
        from audio_engine.inference import inference


def test_onnx_prediction_decodes_label_and_class_probabilities():
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name="features")]
    session.get_outputs.return_value = [
        SimpleNamespace(name="label"),
        SimpleNamespace(name="probabilities"),
    ]
    session.run.return_value = [
        np.array([b"abnormal"]),
        [{"normal": 0.2, "abnormal": 0.8}],
    ]

    result = inference._predict_with_onnx(session, np.zeros((1, 26)))

    assert result == {
        "prediction": "abnormal",
        "class_scores": {"normal": 0.2, "abnormal": 0.8},
        "score_type": "probability",
    }
    session.run.assert_called_once()


def test_onnx_prediction_omits_scores_when_labels_do_not_match():
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name="features")]
    session.get_outputs.return_value = [
        SimpleNamespace(name="label"),
        SimpleNamespace(name="scores"),
    ]
    session.get_modelmeta.return_value.custom_metadata_map = {}
    session.run.return_value = [
        np.array(["normal"]),
        np.array([[0.2, 0.3, 0.5]]),
    ]

    result = inference._predict_with_onnx(session, np.zeros((1, 26)))

    assert result == {"prediction": "normal"}
