
from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 2000
N_MFCC = 13
N_MELS = 64
FIXED_DURATION = 5.0


def load_audio(filename: str) -> np.ndarray:
    """Load mono audio and standardize its sample rate and duration."""
    audio, _ = librosa.load(
        filename,
        sr=SAMPLE_RATE,
        mono=True,
    )

    if audio.size == 0:
        raise ValueError(f"Empty audio file: {filename}")

    # Normalize amplitude without dividing by zero.
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    target_length = int(SAMPLE_RATE * FIXED_DURATION)

    # Pad short recordings and crop long ones.
    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio)),
        )
    else:
        audio = audio[:target_length]

    return audio.astype(np.float32)


def extract_classical_features(filename: str) -> np.ndarray:
    """Return a fixed-length MFCC feature vector."""
    audio = load_audio(filename)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
    )

    return np.concatenate(
        [
            mfcc.mean(axis=1),
            mfcc.std(axis=1),
        ]
    ).astype(np.float32)


def extract_spectrogram(filename: str) -> np.ndarray:
    """Return a log-mel spectrogram for deep-learning models."""
    audio = load_audio(filename)

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        n_fft=512,
        hop_length=128,
        power=2.0,
    )

    log_mel = librosa.power_to_db(
        mel,
        ref=np.max,
    )

    # Scale approximately to [0, 1].
    log_mel = np.clip(log_mel, -80, 0)
    log_mel = (log_mel + 80) / 80

    return log_mel.astype(np.float32)
