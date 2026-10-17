
from pathlib import Path
import json

import librosa
import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_DIR / "data" / "splits"
OUTPUT_DIR = PROJECT_DIR / "models" / "classical"

SAMPLE_RATE = 2000
N_MFCC = 13
LABELS = ["normal", "abnormal"]


# --------------------------------------------------
# 2. Extract MFCC features from one audio file
# --------------------------------------------------

def extract_features(filename):
    audio, _ = librosa.load(
        filename,
        sr=SAMPLE_RATE,
        mono=True,
    )

    if audio.size == 0:
        raise ValueError(f"Empty audio file: {filename}")

    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Invalid audio values: {filename}")

    # Normalize the amplitude
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    # Extract 13 MFCC coefficients
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
    )

    # Summarize each coefficient using its mean and std
    features = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
    ])

    return features.astype(np.float32)


# --------------------------------------------------
# 3. Load a split and extract its features
# --------------------------------------------------

def resolve_audio_path(filename_value, label):
    raw_path = str(filename_value).strip().replace("\\", "/")
    candidates = []

    if raw_path:
        candidates.append(Path(raw_path))

    # Handle historical Windows-style paths created on another machine
    for marker in (
        "audio_engine/data/ourdataset/",
        "data/ourdataset/",
        "ourdataset/",
    ):
        idx = raw_path.lower().find(marker.lower())
        if idx != -1:
            suffix = raw_path[idx + len(marker):]
            candidates.append(PROJECT_DIR / "data" / "ourdataset" / suffix)
            candidates.append(PROJECT_DIR / "data" / suffix)

    basename = Path(raw_path).name
    if basename:
        for split_name in ("train", "validation", "test"):
            candidates.append(
                PROJECT_DIR / "data" / "ourdataset" / split_name / label / basename
            )
            candidates.append(
                PROJECT_DIR / "data" / "ourdataset" / split_name / basename
            )

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    return Path(raw_path)


def load_split(filename):
    csv_path = SPLITS_DIR / filename
    df = pd.read_csv(csv_path)

    X = []
    y = []

    for index, row in df.iterrows():
        raw_path = row["filename"]
        label = str(row["label"]).strip().lower()
        audio_path = resolve_audio_path(raw_path, label)

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        print(
            f"Extracting {filename}: "
            f"{index + 1}/{len(df)}",
            end="\r",
        )

        X.append(extract_features(str(audio_path)))
        y.append(label)

    print()

    return np.array(X), np.array(y)


# --------------------------------------------------
# 4. Evaluate a model
# --------------------------------------------------

def evaluate_model(name, model, X_val, y_val):
    predictions = model.predict(X_val)

    metrics = {
        "accuracy": float(
            accuracy_score(y_val, predictions)
        ),
        "precision_abnormal": float(
            precision_score(
                y_val, predictions,
                pos_label="abnormal",
                zero_division=0,
            )
        ),
        "recall_abnormal": float(
            recall_score(
                y_val, predictions,
                pos_label="abnormal",
                zero_division=0,
            )
        ),
        "f1_abnormal": float(
            f1_score(
                y_val, predictions,
                pos_label="abnormal",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_val,
            predictions,
            labels=LABELS,
        ).tolist(),
        "classification_report": classification_report(
            y_val,
            predictions,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }

    print(f"\n--- {name} ---")
    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Abnormal precision: {metrics['precision_abnormal']:.4f}")
    print(f"Abnormal recall:    {metrics['recall_abnormal']:.4f}")
    print(f"Abnormal F1-score:  {metrics['f1_abnormal']:.4f}")
    print("Confusion matrix (true rows, predicted columns):")
    print("                 Predicted normal | Predicted abnormal")
    print(f"True normal:     {metrics['confusion_matrix'][0]}")
    print(f"True abnormal:   {metrics['confusion_matrix'][1]}")

    return metrics


# --------------------------------------------------
# 5. Main training workflow
# --------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading training recordings...")
    X_train, y_train = load_split("train.csv")

    print("Loading validation recordings...")
    X_val, y_val = load_split("validation.csv")

    print(f"Training feature shape:   {X_train.shape}")
    print(f"Validation feature shape: {X_val.shape}")

    if len(set(y_train)) != 2:
        raise ValueError(
            "Training set must contain normal and abnormal recordings."
        )

    if len(set(y_val)) != 2:
        raise ValueError(
            "Validation set must contain both classes."
        )

    # Model 1: Decision Tree
    decision_tree = DecisionTreeClassifier(
        max_depth=10,
        class_weight="balanced",
        random_state=42,
    )

    # Model 2: SVM with standardized features
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    models = {
        "decision_tree": decision_tree,
        "svm": svm,
    }

    all_metrics = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        all_metrics[name] = evaluate_model(
            name, model, X_val, y_val
        )

        model_path = OUTPUT_DIR / f"{name}.onnx"
        initial_type = [("input", FloatTensorType([None, X_train.shape[1]]))]
        classifier = model.steps[-1][1] if isinstance(model, Pipeline) else model
        onnx_model = convert_sklearn(
            model,
            initial_types=initial_type,
            options={id(classifier): {"zipmap": False}},
        )
        metadata = onnx_model.metadata_props.add()
        metadata.key = "class_labels"
        metadata.value = json.dumps([str(label) for label in model.classes_])

        with open(model_path, "wb") as f:
            f.write(onnx_model.SerializeToString())


        print(f"Model saved to: {model_path}")

    metrics_path = OUTPUT_DIR / "validation_metrics.json"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\nMetrics saved to: {metrics_path}")
    print("Classical model training completed.")


if __name__ == "__main__":
    main()
