
from pathlib import Path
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

CLASSICAL_MODELS = ("decision_tree", "svm")
DEEP_MODELS = ("custom_cnn", "resnet18", "transformer_cnn")
AVAILABLE_MODELS = CLASSICAL_MODELS + DEEP_MODELS
MODEL_NAME = "all_models"


# --------------------------------------------------
# Load every available model once
# --------------------------------------------------

def load_all_models():
    loaded_models = {}

    for model_name in CLASSICAL_MODELS:
        path = CLASSICAL_DIR / f"{model_name}.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        loaded_models[model_name] = [
            ort.InferenceSession(
                str(path),
                providers=["CPUExecutionProvider"],
            )
        ]

    for model_name in DEEP_MODELS:
        fold_paths = sorted(
            DEEP_DIR.glob(f"{model_name}_fold_*.onnx")
        )
        if fold_paths:
            if len(fold_paths) != N_FOLDS:
                raise FileNotFoundError(
                    f"Expected {N_FOLDS} fold models for {model_name}, "
                    f"found {len(fold_paths)}."
                )
            model_paths = fold_paths
        else:
            path = DEEP_DIR / f"{model_name}.onnx"
            if not path.is_file():
                raise FileNotFoundError(f"Model file not found: {path}")
            model_paths = [path]

        loaded_models[model_name] = [
            ort.InferenceSession(
                str(path),
                providers=["CPUExecutionProvider"],
            )
            for path in model_paths
        ]

    return loaded_models


models = None


def initialize_models():
    global models
    if models is None:
        models = load_all_models()
    return models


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


def _softmax(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0 or not np.all(np.isfinite(scores)):
        raise ValueError("Model returned invalid class scores.")
    scores = scores - np.max(scores)
    exponentials = np.exp(scores)
    return exponentials / np.sum(exponentials)


def _predict_with_onnx(session, inputs):
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: inputs})
    metadata = session.get_modelmeta().custom_metadata_map
    labels = json.loads(metadata.get("class_labels", '["normal", "abnormal"]'))

    if len(outputs) < 2:
        raise ValueError("Classical ONNX model did not return class scores.")

    raw_scores = outputs[1]
    score_type = "probability"
    if (
        isinstance(raw_scores, list)
        and raw_scores
        and isinstance(raw_scores[0], dict)
    ):
        class_scores = {
            _decode_onnx_label(label): float(score)
            for label, score in raw_scores[0].items()
        }
        scores = np.asarray(
            [class_scores.get(str(label), 0.0) for label in labels],
            dtype=np.float64,
        )
    else:
        scores = np.asarray(raw_scores)
        if scores.ndim > 1:
            scores = scores[0]
        if len(labels) != scores.size:
            raise ValueError(
                "Classical ONNX score count does not match its class labels."
            )
        scores = scores.astype(np.float64)
        is_probability = (
            np.all(np.isfinite(scores))
            and np.all(scores >= 0)
            and np.all(scores <= 1)
            and np.isclose(np.sum(scores), 1.0)
        )
        if not is_probability:
            score_type = "margin_confidence"
            confidence_scores = _softmax(scores)
            predicted_label = _decode_onnx_label(
                np.asarray(outputs[0]).reshape(-1)[0]
            )
            scores = np.zeros(len(labels), dtype=np.float64)
            if predicted_label not in labels:
                raise ValueError(
                    f"Unknown ONNX prediction label: {predicted_label}"
                )
            scores[labels.index(predicted_label)] = np.max(confidence_scores)
            other_indices = [
                index for index, label in enumerate(labels)
                if label != predicted_label
            ]
            if other_indices:
                remaining = 1.0 - scores[labels.index(predicted_label)]
                scores[other_indices] = remaining / len(other_indices)

    if not np.all(np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError("Classical ONNX model returned invalid class scores.")
    score_total = float(np.sum(scores))
    if score_total <= 0:
        raise ValueError("Classical ONNX model returned empty class scores.")
    scores = scores / score_total

    class_scores = {
        str(label): float(score)
        for label, score in zip(labels, scores)
    }
    prediction = max(class_scores, key=class_scores.get)

    return {
        "prediction": prediction,
        "class_scores": class_scores,
        "score_type": score_type,
    }


# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict_audio(audio_path):
    selected_models = initialize_models()
    audio = load_audio(audio_path)
    duration = len(audio) / SAMPLE_RATE

    mfcc_features = extract_mfcc(audio).reshape(1, -1)
    spectrogram = extract_spectrogram(audio)
    waveform_image = waveform_to_image(audio)[
        np.newaxis, :, :, :
    ].astype(np.float32)

    model_results = {}
    for model_name, sessions in selected_models.items():
        if model_name in CLASSICAL_MODELS:
            model_results[model_name] = _predict_with_onnx(
                sessions[0],
                mfcc_features,
            )
            continue

        inputs = (
            waveform_image
            if model_name in {"custom_cnn", "transformer_cnn"}
            else spectrogram
        )
        fold_probabilities = []
        for session in sessions:
            logits = session.run(
                [session.get_outputs()[0].name],
                {session.get_inputs()[0].name: inputs},
            )[0][0]
            fold_probabilities.append(_softmax(logits))

        probabilities = np.mean(fold_probabilities, axis=0)
        labels = ["normal", "abnormal"]
        if probabilities.size != len(labels):
            raise ValueError(
                f"Unexpected class count from model {model_name}: "
                f"{probabilities.size}"
            )
        model_results[model_name] = {
            "prediction": labels[int(np.argmax(probabilities))],
            "class_scores": {
                labels[i]: float(probabilities[i])
                for i in range(len(labels))
            },
            "score_type": (
                "ensemble_softmax_score"
                if len(sessions) > 1
                else "softmax_score"
            ),
        }

    best_model = max(
        model_results,
        key=lambda name: max(
            model_results[name]["class_scores"].values()
        ),
    )
    best_result = model_results[best_model]
    model_confidences = {
        name: round(max(result["class_scores"].values()), 4)
        for name, result in model_results.items()
    }

    return {
        "prediction": best_result["prediction"],
        "model": best_model,
        "confidence": model_confidences[best_model],
        "model_confidences": model_confidences,
        "duration_seconds": round(duration, 3),
        "sample_rate": SAMPLE_RATE,
        "class_scores": {
            label: round(score, 4)
            for label, score in best_result["class_scores"].items()
        },
        "score_type": "cross_model_confidence",
    }
