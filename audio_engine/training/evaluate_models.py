
from pathlib import Path
import json

import joblib
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_DIR / "data" / "splits"
CLASSICAL_DIR = PROJECT_DIR / "models" / "classical"
DEEP_DIR = PROJECT_DIR / "models" / "deep"
OUTPUT_DIR = PROJECT_DIR / "reports"

SAMPLE_RATE = 2000
N_MFCC = 13
N_MELS = 64
IMAGE_SIZE = 128
BATCH_SIZE = 4
DEVICE = torch.device("cpu")

LABEL_TO_ID = {"normal": 0, "abnormal": 1}
ID_TO_LABEL = ["normal", "abnormal"]


# --------------------------------------------------
# 1. Feature extraction for Decision Tree and SVM
# --------------------------------------------------

def extract_mfcc(filename):
    audio, _ = librosa.load(
        filename, sr=SAMPLE_RATE, mono=True
    )

    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise ValueError(f"Invalid audio: {filename}")

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
    )

    return np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
    ]).astype(np.float32)


# --------------------------------------------------
# 2. Dataset for the deep-learning models
# --------------------------------------------------

class PCGDataset(Dataset):
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)

        required = {"filename", "label"}
        if not required.issubset(self.data.columns):
            raise ValueError(
                f"{csv_path} must contain {required}"
            )

        self.data["label"] = (
            self.data["label"].astype(str).str.strip().str.lower()
        )

        invalid = set(self.data["label"]) - set(LABEL_TO_ID)
        if invalid:
            raise ValueError(f"Unknown labels: {invalid}")

        if self.data.empty:
            raise ValueError(f"No recordings in {csv_path}")

        for filename in self.data["filename"]:
            if not Path(filename).is_file():
                raise FileNotFoundError(filename)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        audio, _ = librosa.load(
            str(row["filename"]),
            sr=SAMPLE_RATE,
            mono=True,
        )

        if audio.size == 0 or not np.all(np.isfinite(audio)):
            raise ValueError(f"Invalid audio: {row['filename']}")

        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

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
        tensor = torch.from_numpy(array).unsqueeze(0)

        label = LABEL_TO_ID[row["label"]]
        return tensor, label


# --------------------------------------------------
# 3. Model architectures (must match training)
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
        # No pretrained download is needed for evaluation:
        # the saved checkpoint supplies all parameters.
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

        # This matches the corrected training script:
        # each frequency-column token has 32 features.
        self.projection = nn.Linear(32, 64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=2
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
# 4. Metric calculation
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision_abnormal": float(
            precision_score(
                y_true, y_pred, pos_label=1, zero_division=0
            )
        ),
        "recall_abnormal": float(
            recall_score(
                y_true, y_pred, pos_label=1, zero_division=0
            )
        ),
        "f1_abnormal": float(
            f1_score(
                y_true, y_pred, pos_label=1, zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=ID_TO_LABEL,
            output_dict=True,
            zero_division=0,
        ),
    }


# --------------------------------------------------
# 5. Evaluation functions
# --------------------------------------------------

def evaluate_classical(name, model, test_df):
    print(f"\nEvaluating {name}...")

    features = []
    labels = []

    for i, row in enumerate(test_df.itertuples(index=False), 1):
        features.append(extract_mfcc(row.filename))
        labels.append(LABEL_TO_ID[str(row.label).strip().lower()])

        if i % 100 == 0 or i == len(test_df):
            print(f"  Processed {i}/{len(test_df)}", end="\r")

    predictions = model.predict(np.asarray(features))
    return calculate_metrics(
        np.asarray(labels), np.asarray([
            LABEL_TO_ID[str(p).strip().lower()]
            for p in predictions
        ])
    )


def evaluate_deep(name, model, loader):
    print(f"\nEvaluating {name}...")
    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():
        for i, (inputs, labels) in enumerate(loader, 1):
            outputs = model(inputs.to(DEVICE))
            predictions.extend(
                outputs.argmax(dim=1).cpu().tolist()
            )
            targets.extend(
                labels.cpu().tolist()
                if isinstance(labels, torch.Tensor)
                else labels
            )

            if i % 100 == 0 or i == len(loader):
                print(
                    f"  Processed {min(i * BATCH_SIZE, len(loader.dataset))}"
                    f"/{len(loader.dataset)}",
                    end="\r",
                )

    return calculate_metrics(
        np.asarray(targets), np.asarray(predictions)
    )


# --------------------------------------------------
# 6. Main
# --------------------------------------------------

def main():
    test_csv = SPLITS_DIR / "test.csv"
    if not test_csv.is_file():
        raise FileNotFoundError(
            f"Missing test split: {test_csv}"
        )

    test_df = pd.read_csv(test_csv)
    test_df["label"] = (
        test_df["label"].astype(str).str.strip().str.lower()
    )

    if set(test_df["label"]) != {"normal", "abnormal"}:
        raise ValueError("Test split must contain both classes.")

    for filename in test_df["filename"]:
        if not Path(filename).is_file():
            raise FileNotFoundError(filename)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    # Classical models
    for name in ["decision_tree", "svm"]:
        path = CLASSICAL_DIR / f"{name}.joblib"
        if not path.is_file():
            raise FileNotFoundError(path)

        model = joblib.load(path)
        results[name] = evaluate_classical(
            name, model, test_df
        )

    # Deep-learning models
    test_dataset = PCGDataset(test_csv)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    deep_models = {
        "custom_cnn": CustomCNN,
        "resnet18": ResNetPCG,
        "transformer_cnn": TransformerCNN,
    }

    for name, model_class in deep_models.items():
        path = DEEP_DIR / f"{name}.pth"
        if not path.is_file():
            raise FileNotFoundError(path)

        model = model_class()
        state = torch.load(
            path, map_location=DEVICE, weights_only=True
        )
        model.load_state_dict(state)
        model.to(DEVICE)

        results[name] = evaluate_deep(
            name, model, test_loader
        )

    # Save full metrics
    json_path = OUTPUT_DIR / "test_metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save a compact comparison table
    rows = []
    for name, metrics in results.items():
        rows.append({
            "model": name,
            "accuracy": metrics["accuracy"],
            "precision_abnormal": metrics["precision_abnormal"],
            "recall_abnormal": metrics["recall_abnormal"],
            "f1_abnormal": metrics["f1_abnormal"],
        })

    comparison = pd.DataFrame(rows).sort_values(
        "f1_abnormal", ascending=False
    )

    csv_path = OUTPUT_DIR / "model_comparison.csv"
    comparison.to_csv(csv_path, index=False)

    print("\n\n=== TEST SET COMPARISON ===")
    print(comparison.to_string(index=False))
    print("\nConfusion matrices (rows=true, columns=predicted):")

    for name, metrics in results.items():
        print(f"\n{name}:")
        print("                 Pred normal | Pred abnormal")
        print(f"True normal:     {metrics['confusion_matrix'][0]}")
        print(f"True abnormal:   {metrics['confusion_matrix'][1]}")

    print(f"\nSaved detailed metrics: {json_path}")
    print(f"Saved comparison CSV:   {csv_path}")


if __name__ == "__main__":
    main()
