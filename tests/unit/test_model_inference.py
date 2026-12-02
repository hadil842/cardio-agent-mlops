import pytest
import numpy as np
def validate_prediction(probabilities):
    probabilities = np.array(probabilities)

    if probabilities.ndim != 1 or len(probabilities) == 0:
        raise ValueError("Invalid prediction shape")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Invalid probabilities")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Probabilities out of range")

    if not np.isclose(np.sum(probabilities), 1.0):
        raise ValueError("Probabilities must sum to 1")

    return True


def test_valid_prediction():
    probabilities = [0.2, 0.8]

    assert validate_prediction(probabilities) is True


def test_invalid_prediction():
    probabilities = [0.2, 0.9]

    with pytest.raises(ValueError):
        validate_prediction(probabilities)


def test_prediction_out_of_range():
    probabilities = [1.2, -0.2]

    with pytest.raises(ValueError):
        validate_prediction(probabilities)


def test_prediction_with_nan():
    probabilities = [0.5, np.nan]

    with pytest.raises(ValueError):
        validate_prediction(probabilities)

