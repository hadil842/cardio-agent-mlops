import json

import numpy as np
import onnxruntime as ort
import pandas as pd
from torch.utils.data import DataLoader

if __package__ in {None, ""}:
    from train_classical import (
        LABELS,
        OUTPUT_DIR as CLASSICAL_DIR,
        PROJECT_DIR,
        SPLITS_DIR,
        evaluate_model,
        load_split,
    )
    from train_deep import (
        BATCH_SIZE,
        ID_TO_LABEL,
        OUTPUT_DIR as DEEP_DIR,
        PCGDataset,
    )
else:
    from .train_classical import (
        LABELS,
        OUTPUT_DIR as CLASSICAL_DIR,
        PROJECT_DIR,
        SPLITS_DIR,
        evaluate_model,
        load_split,
    )
    from .train_deep import (
        BATCH_SIZE,
        ID_TO_LABEL,
        OUTPUT_DIR as DEEP_DIR,
        PCGDataset,
    )

REPORTS_DIR = PROJECT_DIR / "reports"
CLASSICAL_MODELS = ("decision_tree", "svm")
DEEP_MODELS = ("custom_cnn", "resnet18", "transformer_cnn")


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
    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name

    def predict(self, dataset):
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )
        predictions = []

        for inputs, _ in loader:
            logits = self.session.run(
                [self.output_name],
                {self.input_name: inputs.numpy().astype(np.float32)},
            )[0]
            class_ids = np.asarray(logits).argmax(axis=1)
            predictions.extend(
                ID_TO_LABEL[int(class_id)] for class_id in class_ids
            )

        return predictions


def _load_session(model_path):
    return ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )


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

    test_dataset = None
    for name in DEEP_MODELS:
        model_path = DEEP_DIR / f"{name}.onnx"
        if not model_path.is_file():
            print(f"Skipping {name}: ONNX model not found at {model_path}")
            continue

        if test_dataset is None:
            test_dataset = PCGDataset(test_csv)

        print(f"\nEvaluating {name} ONNX model...")
        predictor = DeepONNXPredictor(_load_session(model_path))
        results[name] = evaluate_model(name, predictor, test_dataset, labels)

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
        "f1_abnormal", ascending=False
    )

    csv_path = REPORTS_DIR / "model_comparison.csv"
    comparison.to_csv(csv_path, index=False)

    print("\n=== TEST SET COMPARISON ===")
    print(comparison.to_string(index=False))
    print(f"\nSaved detailed metrics: {json_path}")
    print(f"Saved comparison CSV:   {csv_path}")


if __name__ == "__main__":
    main()