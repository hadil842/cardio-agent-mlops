import pytest
import numpy as np

def validate_audio(filename):
    if not filename:
        raise ValueError("Filename is empty")

    if not filename.endswith(".wav"):
        raise ValueError("Invalid audio format")

    return True


def test_valid_audio():
    assert validate_audio("heart.wav") is True


def test_invalid_audio_format():
    with pytest.raises(ValueError):
        validate_audio("heart.mp3")


def test_empty_filename():
    with pytest.raises(ValueError):
        validate_audio("")
