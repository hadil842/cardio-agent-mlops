
from pathlib import Path
import os

import joblib
import librosa
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
CLASSICAL_DIR = PROJECT_DIR / "models" / "classical"
DEEP_DIR = PROJECT_DIR / "models" / "deep"

SAMPLE_RATE = 2000
N_MFCC = 13
N_MELS = 64
IMAGE_SIZE = 128

DEVICE = torch.device("cpu")

AVAILABLE_MODELS = {
    "decision_tree",
    "svm",
    "custom_cnn",
    "resnet18",
    "transformer_cnn",
}

MODEL_NAME = os.getenv("PCG_MODEL", "resnet18").lower()

if MODEL_NAME not in AVAILABLE_MODELS:
    raise ValueError(
        f"Unknown model '{MODEL_NAME}'. "
        f"Choose one of: {sorted(AVAILABLE_MODELS)}"
    )


# --------------------------------------------------
# Model architectures
# These must match the training architectures.
# --------------------------------------------------

class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(64, 2)

    def forward(self, x):
        return self.classifier(self.features(x))


class ResNetPCG(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.resnet18(weights=None)

        backbone.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        backbone.fc = nn.Linear(backbone.fc.in_features, 2)

        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x)


class TransformerCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.projection = nn.Linear(32, 64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
        )

        self.classifier = nn.Linear(64, 2)

    def forward(self, x):
        x = self.cnn(x)
        x = x.mean(dim=2)
        x = x.transpose(1, 2)
        x = self.projection(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)


# --------------------------------------------------
# Load the selected model once
# --------------------------------------------------

def load_selected_model():
    if MODEL_NAME in {"decision_tree", "svm"}:
        path = CLASSICAL_DIR / f"{MODEL_NAME}.joblib"

        if not path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {path}"
            )

        model = joblib.load(path)
        return model

    architectures = {
        "custom_cnn": CustomCNN,
        "resnet18": ResNetPCG,
        "transformer_cnn": TransformerCNN,
    }

    path = DEEP_DIR / f"{MODEL_NAME}.pth"

    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    model = architectures[MODEL_NAME]()

    state = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    return model


model = load_selected_model()


# --------------------------------------------------
# Audio preprocessing
# --------------------------------------------------

def load_audio(audio_path):
    audio, _ = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True,
    )

    if audio.size == 0:
        raise ValueError("The audio recording is empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("The audio contains invalid values.")

    peak = np.max(np.abs(audio))

    if peak > 0:
        audio = audio / peak

    return audio


def extract_mfcc(audio):
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
    )

    return np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
    ]).astype(np.float32)


def extract_spectrogram(audio):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=256,
        hop_length=64,
        n_mels=N_MELS,
        fmax=SAMPLE_RATE // 2,
    )

    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = np.clip((log_mel + 80.0) / 80.0, 0.0, 1.0)

    image = Image.fromarray(
        (log_mel * 255).astype(np.uint8)
    )
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    array = np.asarray(image, dtype=np.float32) / 255.0

    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict_audio(audio_path):
    audio = load_audio(audio_path)
    duration = len(audio) / SAMPLE_RATE

    if MODEL_NAME in {"decision_tree", "svm"}:
        features = extract_mfcc(audio).reshape(1, -1)
        prediction = str(model.predict(features)[0])

        result = {
            "prediction": prediction,
            "model": MODEL_NAME,
            "duration_seconds": round(duration, 3),
            "sample_rate": SAMPLE_RATE,
        }

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]

            result["class_scores"] = {
                str(label): round(float(score), 4)
                for label, score in zip(
                    model.classes_, probabilities
                )
            }
            result["score_type"] = "probability"

        elif hasattr(model, "decision_function"):
            margin = np.asarray(
                model.decision_function(features)
            ).reshape(-1)

            result["decision_margin"] = [
                round(float(value), 4) for value in margin
            ]
            result["score_type"] = "decision_margin"

        return result

    inputs = extract_spectrogram(audio).to(DEVICE)

    with torch.no_grad():
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1)[0]

    class_id = int(torch.argmax(probabilities).item())
    labels = ["normal", "abnormal"]

    return {
        "prediction": labels[class_id],
        "model": MODEL_NAME,
        "duration_seconds": round(duration, 3),
        "sample_rate": SAMPLE_RATE,
        "class_scores": {
            labels[i]: round(float(probabilities[i]), 4)
            for i in range(len(labels))
        },
        "score_type": "softmax_score",
    }
