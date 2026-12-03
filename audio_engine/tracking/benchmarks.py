import json

import numpy as np
import onnxruntime as ort
import pandas as pd
from torch.utils.data import DataLoader

from ..training.train_classical import (
        LABELS,
        OUTPUT_DIR as CLASSICAL_DIR,
        PROJECT_DIR,
        SPLITS_DIR,
        evaluate_model,
        load_split,
    )
from ..training.train_deep import (
        BATCH_SIZE,
        ID_TO_LABEL,
        N_FOLDS,
        OUTPUT_DIR as DEEP_DIR,
        PCGDataset,
    )

REPORTS_DIR = PROJECT_DIR / "reports"
CLASSICAL_MODELS = ("decision_tree", "svm")
DEEP_MODELS = ("custom_cnn", "resnet18", "transformer_cnn")
THRESHOLDS_FILE = DEEP_DIR / "thresholds.json"


def _load_thresholds():
    if THRESHOLDS_FILE.is_file():
        return json.loads(THRESHOLDS_FILE.read_text())["thresholds"]
    return {}
def _decode_classical_predictions(values, class_labels):
    predictions = []
    for value in np.asarray(values).reshape(-1):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bytes):
            value = value.decode("utf-8")

        if isinstance(value, (int, np.integer)) or (
            isinstance(value, (float, np.floating))
            and float(value).is_integer()
        ):
            value = class_labels[int(value)]
        else:
            value = str(value).strip().lower()

        if value not in LABELS:
            raise ValueError(f"Unknown ONNX prediction label: {value}")
        predictions.append(value)

    return predictions


class ClassicalONNXPredictor:
    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        metadata = session.get_modelmeta().custom_metadata_map
        self.class_labels = json.loads(
            metadata.get("class_labels", json.dumps(LABELS))
        )

    def predict(self, features):
        outputs = self.session.run(
            None,
            {self.input_name: np.asarray(features, dtype=np.float32)},
        )
        return _decode_classical_predictions(
            outputs[0], self.class_labels
        )


class DeepONNXPredictor:
    def __init__(self, sessions, threshold=0.5):
        self.sessions = sessions
        self.threshold = threshold
    def predict(self, dataset):
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )
        predictions = []

        for inputs, _ in loader:
            fold_probabilities = []
            batch = inputs.numpy().astype(np.float32)
            for session in self.sessions:
                logits = session.run(
                    [session.get_outputs()[0].name],
                    {session.get_inputs()[0].name: batch},
                )[0]
                logits = logits - np.max(logits, axis=1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                fold_probabilities.append(probabilities)

            mean_probabilities = np.mean(fold_probabilities, axis=0)
            class_ids = (mean_probabilities[:, 1] >= self.threshold).astype(int)
            predictions.extend(
                ID_TO_LABEL[int(class_id)] for class_id in class_ids
            )

        return predictions


def _load_session(model_path):
    return ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )


def _load_deep_model_sessions(model_name):
    fold_paths = sorted(DEEP_DIR.glob(f"{model_name}_fold_*.onnx"))
    if fold_paths:
        if len(fold_paths) != N_FOLDS:
            raise FileNotFoundError(
                f"Expected {N_FOLDS} fold models for {model_name}, "
                f"found {len(fold_paths)}."
            )
        return [_load_session(path) for path in fold_paths]

    legacy_path = DEEP_DIR / f"{model_name}.onnx"
    if legacy_path.is_file():
        return [_load_session(legacy_path)]
    return []


def main():
    test_csv = SPLITS_DIR / "test.csv"
    if not test_csv.is_file():
        raise FileNotFoundError(f"Missing test split: {test_csv}")

    features, labels = load_split("test.csv")
    if set(labels) != set(LABELS):
        raise ValueError("Test split must contain both classes.")

    results = {}

    for name in CLASSICAL_MODELS:
        model_path = CLASSICAL_DIR / f"{name}.onnx"
        if not model_path.is_file():
            print(f"Skipping {name}: ONNX model not found at {model_path}")
            continue

        print(f"\nEvaluating {name} ONNX model...")
        predictor = ClassicalONNXPredictor(_load_session(model_path))
        results[name] = evaluate_model(name, predictor, features, labels)

    test_datasets = {}
    thresholds = _load_thresholds()
    for name in DEEP_MODELS:
        sessions = _load_deep_model_sessions(name)
        if not sessions:
            print(f"Skipping {name}: no ONNX model or fold models found.")
            continue

        print(f"\nEvaluating {name} ONNX model...")
        image_type = (
            "waveform"
            if name in {"custom_cnn", "transformer_cnn"}
            else "spectrogram"
        )
        if image_type not in test_datasets:
            test_datasets[image_type] = PCGDataset(
                test_csv,
                image_type = "spectrogram",
            )
        predictor = DeepONNXPredictor(sessions, threshold=thresholds.get(name, 0.5))
        results[name] = evaluate_model(
            name,
            predictor,
            test_datasets[image_type],
            labels,
        )

    if not results:
        raise FileNotFoundError("No trained ONNX models were found to benchmark.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = REPORTS_DIR / "test_metrics.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    rows = [
        {
            "model": name,
            "accuracy": metrics["accuracy"],
            "precision_abnormal": metrics["precision_abnormal"],
            "recall_abnormal": metrics["recall_abnormal"],
            "f1_abnormal": metrics["f1_abnormal"],
        }
        for name, metrics in results.items()
    ]
    comparison = pd.DataFrame(rows).sort_values(
        ["recall_abnormal", "f1_abnormal"], ascending=False
    ).reset_index(drop=True)
    comparison["selected"] = comparison.index == 0
    (REPORTS_DIR / "selected_model.json").write_text(json.dumps(
        {"selected_model": comparison.loc[0, "model"], "criterion": "recall_abnormal"}))

    csv_path = REPORTS_DIR / "model_comparison.csv"
    comparison.to_csv(csv_path, index=False)

    print("\n=== TEST SET COMPARISON ===")
    print(comparison.to_string(index=False))
    print(f"\nSaved detailed metrics: {json_path}")
    print(f"Saved comparison CSV:   {csv_path}")


if __name__ == "__main__":
    main()