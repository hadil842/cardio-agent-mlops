import numpy as np
import soundfile as sf

from audio_engine.preprocessing.audio import preprocess_audio


def test_preprocess_audio_resamples_and_returns_mfcc_metadata(tmp_path):
    source_rate = 4000
    duration = 0.5
    time = np.arange(int(source_rate * duration)) / source_rate
    signal = 0.5 * np.sin(2 * np.pi * 440 * time)
    audio_path = tmp_path / "sample.wav"
    sf.write(audio_path, signal, source_rate)

    features, metadata = preprocess_audio(str(audio_path))

    assert features.shape == (13,)
    assert np.isfinite(features).all()
    assert metadata["sample_rate"] == 2000
    assert metadata["duration_seconds"] == duration
    assert metadata["n_mfcc"] == 13


def test_preprocess_audio_accepts_silence(tmp_path):
    audio_path = tmp_path / "silence.wav"
    sf.write(audio_path, np.zeros(800), 4000)

    features, metadata = preprocess_audio(str(audio_path))

    assert features.shape == (13,)
    assert np.isfinite(features).all()
    assert metadata["duration_seconds"] == 0.2
