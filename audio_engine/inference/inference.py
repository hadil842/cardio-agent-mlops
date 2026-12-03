
from pathlib import Path
import os
import json

import librosa
import numpy as np
from PIL import Image
import onnxruntime as ort

if __package__ == "audio_engine.inference":
    from ..preprocessing.waveform_image import waveform_to_image
else:
    from preprocessing.waveform_image import waveform_to_image

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
CLASSICAL_DIR = PROJECT_DIR / "models" / "classical"
DEEP_DIR = PROJECT_DIR / "models" / "deep"

SAMPLE_RATE = 2000
N_MFCC = 13
N_MELS = 64
IMAGE_SIZE = 128
N_FOLDS = 5

AVAILABLE_MODELS = {
    "decision_tree",
    "svm",
    "custom_cnn",
    "resnet18",
    "transformer_cnn",
}

def _default_model():
    selection_path = PROJECT_DIR / "reports" / "selected_model.json"
    if selection_path.is_file():
        return json.loads(selection_path.read_text(encoding="utf-8"))[
            "selected_model"
        ]
    return "resnet18"


MODEL_NAME = (os.getenv("PCG_MODEL") or _default_model()).lower()

if MODEL_NAME not in AVAILABLE_MODELS:
    raise ValueError(
        f"Unknown model '{MODEL_NAME}'. "
        f"Choose one of: {sorted(AVAILABLE_MODELS)}"
    )


# --------------------------------------------------
# Load the selected model once
# --------------------------------------------------

def load_selected_models():
    model_dir = (
        CLASSICAL_DIR
        if MODEL_NAME in {"decision_tree", "svm"}
        else DEEP_DIR
    )

    if MODEL_NAME not in {"decision_tree", "svm"}:
        fold_paths = sorted(model_dir.glob(f"{MODEL_NAME}_fold_*.onnx"))
        if fold_paths:
            if len(fold_paths) != N_FOLDS:
                raise FileNotFoundError(
                    f"Expected {N_FOLDS} fold models for {MODEL_NAME}, "
                    f"found {len(fold_paths)}."
                )
            return [
                ort.InferenceSession(
                    str(path),
                    providers=["CPUExecutionProvider"],
                )
                for path in fold_paths
            ]

    path = model_dir / f"{MODEL_NAME}.onnx"

    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    return [
        ort.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )
    ]


models = load_selected_models()
def load_threshold():
    path = DEEP_DIR / "thresholds.json"
    if MODEL_NAME in {"decision_tree", "svm"} or not path.is_file():
        return 0.5
    return float(json.loads(path.read_text())["thresholds"].get(MODEL_NAME, 0.5))


ABNORMAL_THRESHOLD = load_threshold()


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

    return array[np.newaxis, np.newaxis, :, :].astype(np.float32)


def _decode_onnx_label(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value)


def _predict_with_onnx(session, inputs):
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: inputs})
    prediction = _decode_onnx_label(np.asarray(outputs[0]).reshape(-1)[0])
    result = {"prediction": prediction}

    if len(outputs) > 1:
        raw_scores = outputs[1]
        if isinstance(raw_scores, list) and raw_scores and isinstance(raw_scores[0], dict):
            class_scores = {
                _decode_onnx_label(label): round(float(score), 4)
                for label, score in raw_scores[0].items()
            }
            output_name = session.get_outputs()[1].name.lower()
            score_type = "probability"
        else:
            scores = np.asarray(raw_scores)
            if scores.ndim > 1:
                scores = scores[0]
            metadata = session.get_modelmeta().custom_metadata_map
            labels = json.loads(metadata.get("class_labels", '["normal", "abnormal"]'))
            if len(labels) != scores.size:
                return result
            class_scores = {
                str(label): round(float(score), 4)
                for label, score in zip(labels, scores)
            }
            output_name = session.get_outputs()[1].name.lower()
            score_type = "probability" if "prob" in output_name else "model_score"

        result["class_scores"] = class_scores
        result["score_type"] = score_type

    return result


# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict_audio(audio_path):
    audio = load_audio(audio_path)
    duration = len(audio) / SAMPLE_RATE

    if MODEL_NAME in {"decision_tree", "svm"}:
        features = extract_mfcc(audio).reshape(1, -1)
        onnx_result = _predict_with_onnx(models[0], features)
        result = {
            **onnx_result,
            "model": MODEL_NAME,
            "duration_seconds": round(duration, 3),
            "sample_rate": SAMPLE_RATE,
        }
        return result

    inputs = extract_spectrogram(audio)
    fold_probabilities = []
    for session in models:
        logits = session.run(
            [session.get_outputs()[0].name],
            {session.get_inputs()[0].name: inputs},
        )[0][0]
        logits = logits - np.max(logits)
        probabilities = np.exp(logits) / np.sum(np.exp(logits))
        fold_probabilities.append(probabilities)

    probabilities = np.mean(fold_probabilities, axis=0)
    class_id = int(probabilities[1] >= ABNORMAL_THRESHOLD)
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
        "score_type": (
            "ensemble_softmax_score"
            if len(models) > 1
            else "softmax_score"
        ),
    }
