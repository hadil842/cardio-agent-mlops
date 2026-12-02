import pytest
import numpy as np
def normalize_audio(signal):
    signal = np.array(signal, dtype=float)

    if len(signal) == 0:
        raise ValueError("Empty signal")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Invalid signal")

    max_value = np.max(np.abs(signal))

    if max_value == 0:
        return signal

    return signal / max_value


def test_audio_normalization():
    signal = [-2.0, 0.0, 2.0]

    result = normalize_audio(signal)

    assert np.max(np.abs(result)) == 1.0


def test_silent_audio():
    signal = [0.0, 0.0, 0.0]

    result = normalize_audio(signal)

    assert np.all(result == 0)


def test_empty_audio():
    with pytest.raises(ValueError):
        normalize_audio([])


def test_audio_with_nan():
    signal = [1.0, np.nan, 2.0]

    with pytest.raises(ValueError):
        normalize_audio(signal)