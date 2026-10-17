
from pathlib import Path

import mlflow
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

BENCHMARK_FILE = REPORTS_DIR / "model_comparison.csv"

MODEL_FILES = {
    "svm": MODELS_DIR / "classical" / "svm.onnx",
    "decision_tree": MODELS_DIR / "classical" / "decision_tree.onnx",
    "resnet18": MODELS_DIR / "deep" / "resnet18.onnx",
    "custom_cnn": MODELS_DIR / "deep" / "custom_cnn.onnx",
    "transformer_cnn": MODELS_DIR / "deep" / "transformer_cnn.onnx",
}

def main():
    if not BENCHMARK_FILE.exists():
        raise FileNotFoundError(
            f"Benchmark file not found: {BENCHMARK_FILE}"
        )

    df = pd.read_csv(BENCHMARK_FILE)

    if "model" not in df.columns:
        raise ValueError("The benchmark CSV must contain a 'model' column.")

    metric_columns = [
        "accuracy",
        "precision_abnormal",
        "recall_abnormal",
        "f1_abnormal",
    ]

    missing = [col for col in metric_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing benchmark columns: {missing}")

    # Store tracking data locally in the project directory.
    tracking_db = ROOT / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
    

    mlflow.set_experiment("PCG Model Benchmark")

    for _, row in df.iterrows():
        model_name = str(row["model"])
        metrics = {
            col: float(row[col])
            for col in metric_columns
            if pd.notna(row[col])
        }

        with mlflow.start_run(run_name=model_name):
            mlflow.set_tag("model_name", model_name)
            mlflow.set_tag("evaluation_stage", "test_set_posthoc")
            mlflow.set_tag(
                "note",
                "Existing test results logged after evaluation; "
                "no model retraining performed."
            )

            mlflow.log_params({
                "model_name": model_name,
                "evaluation_dataset": "test",
            })

            mlflow.log_metrics(metrics)

            # Preserve the benchmark report with each run.
            mlflow.log_artifact(
                str(BENCHMARK_FILE),
                artifact_path="benchmark"
            )

            # Attach the corresponding saved model if it exists.
            model_file = MODEL_FILES.get(model_name)
            if model_file and model_file.exists():
                mlflow.log_artifact(
                    str(model_file),
                    artifact_path="model_artifact"
                )
            else:
                print(f"Model artifact not found for: {model_name}")

            print(f"Logged {model_name}: {metrics}")

    print("\nBenchmark logging complete.")
    print("Experiment: PCG Model Benchmark")


if __name__ == "__main__":
    main()
