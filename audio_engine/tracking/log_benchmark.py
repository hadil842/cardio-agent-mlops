
import os
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

# Project paths
ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
MLFLOW_DATA_DIR = Path(
    os.environ.get("MLFLOW_DATA_DIR", ROOT / "mlflow_data")
)

BENCHMARK_FILE = REPORTS_DIR / "model_comparison.csv"

MODEL_FILES = {
    "svm": MODELS_DIR / "classical" / "svm.onnx",
    "decision_tree": MODELS_DIR / "classical" / "decision_tree.onnx",
}

DEEP_MODEL_NAMES = {
    "resnet18",
    "custom_cnn",
    "transformer_cnn",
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

    # Keep the SQLite database and logged artifacts in the mounted data directory.
    MLFLOW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tracking_db = MLFLOW_DATA_DIR / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")

    artifact_location = (MLFLOW_DATA_DIR / "artifacts").resolve().as_uri()
    experiment_name = "PCG Model Benchmark"
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)

    # MLflow does not change an experiment's artifact location after creation.
    # Use a separate experiment when the old one points to a different store.
    if experiment and experiment.artifact_location.rstrip("/") != artifact_location.rstrip("/"):
        experiment_name = f"{experiment_name} (persistent artifacts)"
        experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        experiment_id = client.create_experiment(
            experiment_name,
            artifact_location=artifact_location,
        )
    elif experiment.artifact_location.rstrip("/") != artifact_location.rstrip("/"):
        raise RuntimeError(
            f"Experiment '{experiment_name}' uses artifact location "
            f"{experiment.artifact_location!r}, expected "
            f"{artifact_location!r}."
        )
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(experiment_id=experiment_id)
    print(f"MLflow tracking database: {tracking_db.resolve()}")
    print(f"MLflow experiment: {experiment_name} (ID {experiment_id})")
    print(f"MLflow artifact location: {artifact_location}")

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

            # Attach the classical model or all saved deep-model fold models.
            model_file = MODEL_FILES.get(model_name)
            if model_file is not None:
                model_files = [model_file] if model_file.is_file() else []
            elif model_name in DEEP_MODEL_NAMES:
                model_files = sorted(
                    (MODELS_DIR / "deep").glob(f"{model_name}_fold_*.onnx")
                )
            else:
                model_files = []

            if model_files:
                for model_file in model_files:
                    mlflow.log_artifact(
                        str(model_file),
                        artifact_path="model_artifact",
                    )
            else:
                print(
                    f"No model artifact found for {model_name} under "
                    f"{MODELS_DIR}."
                )

            print(f"Logged {model_name}: {metrics}")

    print("\nBenchmark logging complete.")
    print("Experiment: PCG Model Benchmark")


if __name__ == "__main__":
    main()
