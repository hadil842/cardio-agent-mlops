# Local baseline. Final CNN models were trained with training/heartbeat_cnn_kaggle.ipynb (transfer learning, thresholds, 5-fold ONNX)
from pathlib import Path
import json
import random
import sys

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models
import onnxruntime as ort
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

# Allow this script to be run directly from either the repository root or
# the audio_engine directory.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from preprocessing.waveform_image import waveform_to_image

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SPLITS_DIR = PROJECT_DIR / "data" / "splits"
OUTPUT_DIR = PROJECT_DIR / "models" / "deep"

SAMPLE_RATE = 2000
N_MELS = 64
IMAGE_SIZE = 128
BATCH_SIZE = 4
EPOCHS = 5
N_FOLDS = 5
LEARNING_RATE = 0.001

LABEL_TO_ID = {"normal": 0, "abnormal": 1}
ID_TO_LABEL = ["normal", "abnormal"]

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. Dataset: audio to model image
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

class PCGDataset(Dataset):
    def __init__(self, csv_file, image_type="spectrogram"):
        if image_type not in {"spectrogram", "waveform"}:
            raise ValueError(f"Unknown image type: {image_type}")

        self.image_type = image_type
        self.data = (
            csv_file.copy()
            if isinstance(csv_file, pd.DataFrame)
            else pd.read_csv(csv_file)
        )
        
        required = {"filename", "label"}
        if not required.issubset(self.data.columns):
            raise ValueError(
                f"{csv_file} must contain columns: {required}"
            )

        self.data["label"] = (
            self.data["label"].astype(str).str.strip().str.lower()
        )

        invalid = set(self.data["label"]) - set(LABEL_TO_ID)
        if invalid:
            raise ValueError(f"Unknown labels: {invalid}")

        if self.data.empty:
            raise ValueError(f"No recordings found in {csv_file}")

        missing = [
            resolve_audio_path(row["filename"], row["label"])
            for _, row in self.data.iterrows()
            if not resolve_audio_path(row["filename"], row["label"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing audio file: {missing[0]}"
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        audio_path = resolve_audio_path(row["filename"], row["label"])
        label = LABEL_TO_ID[row["label"]]

        audio, _ = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            mono=True,
        )

        if audio.size == 0 or not np.all(np.isfinite(audio)):
            raise ValueError(f"Invalid audio: {audio_path}")

        # Normalize recording amplitude
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

        if self.image_type == "waveform":
            array = waveform_to_image(audio)
        else:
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

            from PIL import Image

            image = Image.fromarray((log_mel * 255).astype(np.uint8))
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
            array = np.asarray(image, dtype=np.float32)[np.newaxis, :, :] / 255.0

        tensor = torch.from_numpy(array)

        return tensor, torch.tensor(label, dtype=torch.long)


# --------------------------------------------------
# 3. Model A: custom CNN
# --------------------------------------------------

class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        self.classifier = nn.Linear(64, 2)

    def forward(self, x):
        return self.classifier(self.features(x))


# --------------------------------------------------
# 4. Model B: ResNet-18 transfer learning
# --------------------------------------------------

class ResNetPCG(nn.Module):
    def __init__(self):
        super().__init__()

        # Use pretrained ImageNet weights.
        # This downloads the weights on first use.
        backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        # Freeze most pretrained layers to reduce training cost
        for parameter in backbone.parameters():
            parameter.requires_grad = False

        # Adapt the first layer for single-channel spectrograms
        original_conv = backbone.conv1
        new_conv = nn.Conv2d(
            1,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False,
        )

        with torch.no_grad():
            new_conv.weight.copy_(
                original_conv.weight.mean(dim=1, keepdim=True)
            )

        backbone.conv1 = new_conv
        for parameter in backbone.conv1.parameters():
            parameter.requires_grad = True

        # Replace the classifier for two classes
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, 2)

        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x)


# --------------------------------------------------
# 5. Model C: CNN + Transformer
# --------------------------------------------------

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

        # Each image column becomes a 32-dimensional token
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
        x = self.cnn(x)          # B x 32 x 32 x 32
        x = x.mean(dim=2)        # B x 32 x 32
        x = x.transpose(1, 2)    # B x 32 x 32
        x = self.projection(x)   # B x 32 x 64
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)


# --------------------------------------------------
# 6. Training and validation
# --------------------------------------------------

def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    predictions = []
    targets = []

    for inputs, labels in loader:
        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        predictions.extend(outputs.argmax(dim=1).cpu().tolist())
        targets.extend(labels.cpu().tolist())

    average_loss = total_loss / len(loader.dataset)

    metrics = {
        "loss": float(average_loss),
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision_abnormal": float(
            precision_score(
                targets, predictions, pos_label=1, zero_division=0
            )
        ),
        "recall_abnormal": float(
            recall_score(
                targets, predictions, pos_label=1, zero_division=0
            )
        ),
        "f1_abnormal": float(
            f1_score(
                targets, predictions, pos_label=1, zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=[0, 1]
        ).tolist(),
    }

    return metrics


# --------------------------------------------------
# 7. Train each fold and save its ONNX model
# --------------------------------------------------

def train_model(name, model, train_loader, val_loader, train_labels, fold):
    model = model.to(DEVICE)
    if name in {"custom_cnn", "transformer_cnn"}:
        counts = train_labels.value_counts()
        if any(label not in counts for label in LABEL_TO_ID):
            raise ValueError("Training data must contain both classes.")
        class_weights = torch.tensor(
            [
                len(train_labels) / (len(LABEL_TO_ID) * counts[label])
                for label in LABEL_TO_ID
            ],
            dtype=torch.float32,
            device=DEVICE,
        )
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    trainable_parameters = [
        p for p in model.parameters() if p.requires_grad
    ]

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=LEARNING_RATE,
    )

    history = []
    final_val_metrics = None

    for epoch in range(1, EPOCHS + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer
        )

        with torch.no_grad():
            val_metrics = run_epoch(
                model, val_loader, criterion
            )

        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
        })
        final_val_metrics = val_metrics

        print(
            f"{name} | Epoch {epoch}/{EPOCHS} | "
            f"train loss={train_metrics['loss']:.4f} | "
            f"val accuracy={val_metrics['accuracy']:.4f} | "
            f"val abnormal F1={val_metrics['f1_abnormal']:.4f}"
        )

    if final_val_metrics is None:
        raise RuntimeError(f"No training epochs completed for {name}.")

    model_path = OUTPUT_DIR / f"{name}_fold_{fold}.onnx"
    model.eval()
    example_input, _ = next(iter(val_loader))
    example_input = example_input[:1].to(DEVICE)

    torch.onnx.export(
        model,
        example_input,
        model_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    onnx_logits = session.run(
        ["logits"],
        {"input": example_input.cpu().numpy()},
    )[0]
    with torch.inference_mode():
        torch_logits = model(example_input).cpu().numpy()
    if not np.allclose(torch_logits, onnx_logits, rtol=1e-3, atol=1e-5):
        raise RuntimeError(f"ONNX output mismatch for {name}, fold {fold}")

    print(f"Saved model: {model_path}")

    return final_val_metrics, history


def create_cross_validation_splits(data):
    required = {"filename", "label"}
    if not required.issubset(data.columns):
        raise ValueError(f"Development data must contain columns: {required}")
    if data.empty:
        raise ValueError("Development data is empty.")
    if set(data["label"]) != set(LABEL_TO_ID):
        raise ValueError(
            "Development data must contain both normal and abnormal labels."
        )
    if data["filename"].duplicated().any():
        raise ValueError("Development data contains duplicate filenames.")

    labels = data["label"].to_numpy()
    class_counts = data["label"].value_counts()
    if class_counts.min() < N_FOLDS:
        raise ValueError(
            f"Each class needs at least {N_FOLDS} examples for "
            f"{N_FOLDS}-fold cross-validation."
        )

    group_column = next(
        (
            column
            for column in ("patient_id", "group_id")
            if column in data.columns
        ),
        None,
    )
    if group_column is not None:
        if data[group_column].isna().any():
            raise ValueError(
                f"Column '{group_column}' contains missing group IDs."
            )
        splitter = StratifiedGroupKFold(
            n_splits=N_FOLDS,
            shuffle=True,
            random_state=SEED,
        )
        groups = data[group_column].to_numpy()
        splits = splitter.split(data, labels, groups)
        print(f"Using grouped stratification by '{group_column}'.")
    else:
        splitter = StratifiedKFold(
            n_splits=N_FOLDS,
            shuffle=True,
            random_state=SEED,
        )
        splits = splitter.split(data, labels)
        print(
            "No patient/group ID found; using stratified recording-level "
            "folds."
        )

    splits = list(splits)
    for fold, (_, val_indices) in enumerate(splits, start=1):
        fold_labels = set(data.iloc[val_indices]["label"])
        if fold_labels != set(LABEL_TO_ID):
            raise ValueError(
                f"Fold {fold} does not contain both classes. "
                "For grouped folds, provide more patient groups per class "
                "or reduce the number of folds."
            )
    return splits


def summarize_fold_metrics(fold_metrics):
    metric_names = (
        "accuracy",
        "precision_abnormal",
        "recall_abnormal",
        "f1_abnormal",
    )
    return {
        metric: {
            "mean": float(np.mean([fold[metric] for fold in fold_metrics])),
            "std": float(np.std([fold[metric] for fold in fold_metrics])),
        }
        for metric in metric_names
    }


# --------------------------------------------------
# 8. Main
# --------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_csv = SPLITS_DIR / "train.csv"
    val_csv = SPLITS_DIR / "validation.csv"
    test_csv = SPLITS_DIR / "test.csv"

    if not train_csv.is_file() or not val_csv.is_file() or not test_csv.is_file():
        raise FileNotFoundError(
            "Missing data/splits/train.csv, validation.csv, or test.csv. "
            "Run training/split_data.py first."
        )

    development_data = pd.concat(
        [pd.read_csv(train_csv), pd.read_csv(val_csv)],
        ignore_index=True,
    )
    development_data["label"] = (
        development_data["label"].astype(str).str.strip().str.lower()
    )
    test_data = pd.read_csv(test_csv)
    development_files = set(
        development_data["filename"]
        .astype(str)
        .str.strip()
        .str.replace("\\", "/", regex=False)
        .str.casefold()
    )
    test_files = set(
        test_data["filename"]
        .astype(str)
        .str.strip()
        .str.replace("\\", "/", regex=False)
        .str.casefold()
    )
    overlap = development_files.intersection(test_files)
    if overlap:
        raise ValueError(
            "The development data and held-out test data contain "
            f"{len(overlap)} overlapping filenames."
        )
    group_column = next(
        (
            column
            for column in ("patient_id", "group_id")
            if column in development_data.columns
        ),
        None,
    )
    if group_column is not None:
        if group_column not in test_data.columns:
            raise ValueError(
                f"'{group_column}' must also be present in test.csv to "
                "verify patient-level separation."
            )
        shared_groups = set(development_data[group_column]).intersection(
            test_data[group_column]
        )
        if shared_groups:
            raise ValueError(
                "The development and test sets share "
                f"{len(shared_groups)} values in '{group_column}'. "
                "Regenerate the splits by patient before training."
            )

    print("Loading development dataset...")
    fold_splits = create_cross_validation_splits(development_data)
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs per model: {EPOCHS}")
    print(f"Cross-validation folds: {N_FOLDS}")

    model_factories = {
        "custom_cnn": (CustomCNN, "waveform"),
        "resnet18": (ResNetPCG, "spectrogram"),
        "transformer_cnn": (TransformerCNN, "waveform"),
    }
    all_results = {}

    for name, (model_factory, image_type) in model_factories.items():
        print(f"\n{'=' * 50}")
        print(f"Cross-validating {name}")
        print(f"{'=' * 50}")

        dataset = PCGDataset(development_data, image_type=image_type)
        fold_results = []

        for fold, (train_indices, val_indices) in enumerate(fold_splits, start=1):
            print(f"\n{name} | Fold {fold}/{N_FOLDS}")
            train_subset = Subset(dataset, train_indices.tolist())
            val_subset = Subset(dataset, val_indices.tolist())
            train_loader = DataLoader(
                train_subset,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=0,
            )
            val_loader = DataLoader(
                val_subset,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=0,
            )

            fold_train_labels = development_data.iloc[train_indices]["label"]
            torch.manual_seed(SEED + fold)
            np.random.seed(SEED + fold)
            random.seed(SEED + fold)
            model = model_factory()
            val_metrics, history = train_model(
                name,
                model,
                train_loader,
                val_loader,
                train_labels=fold_train_labels,
                fold=fold,
            )
            fold_results.append({
                "fold": fold,
                "validation": val_metrics,
                "history": history,
            })

        all_results[name] = {
            "folds": fold_results,
            "summary": summarize_fold_metrics(
                [result["validation"] for result in fold_results]
            ),
        }

    metrics_path = OUTPUT_DIR / "cross_validation_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "n_folds": N_FOLDS,
                "seed": SEED,
                "test_set_used_for_training_or_selection": False,
                "models": all_results,
            },
            file,
            indent=2,
        )

    summary_rows = []
    for name, results in all_results.items():
        row = {"model": name}
        for metric, values in results["summary"].items():
            row[f"{metric}_mean"] = values["mean"]
            row[f"{metric}_std"] = values["std"]
        summary_rows.append(row)

    summary_path = OUTPUT_DIR / "cross_validation_summary.csv"
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved fold metrics: {metrics_path}")
    print(f"Saved cross-validation summary: {summary_path}")
    print(summary.to_string(index=False))
    print("\nCross-validation training completed.")


if __name__ == "__main__":
    main()
