import librosa
import numpy as np


TARGET_SAMPLE_RATE = 2000
N_MFCC = 13


def preprocess_audio(file_path):

    # 1. Load audio and resample to 2000 Hz
    audio, sample_rate = librosa.load(
        file_path,
        sr=TARGET_SAMPLE_RATE,
        mono=True
    )

    # Check that the audio is not empty
    if len(audio) == 0:
        raise ValueError("Audio signal is empty")

    # 2. Normalize audio
    max_value = np.max(np.abs(audio))

    if max_value > 0:
        audio = audio / max_value

    # 3. Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=TARGET_SAMPLE_RATE,
        n_mfcc=N_MFCC
    )

    # 4. Convert MFCC matrix into one feature vector
    features = mfcc.mean(axis=1)

    # Information about the processed audio
    metadata = {
        "sample_rate": sample_rate,
        "duration_seconds": len(audio) / sample_rate,
        "num_samples": len(audio),
        "n_mfcc": N_MFCC,
        "feature_shape": list(features.shape)
    }

    return features, metadata