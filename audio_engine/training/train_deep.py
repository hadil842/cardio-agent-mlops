
from pathlib import Path
import json
import copy
import random

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import onnxruntime as ort
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_DIR / "data" / "splits"
OUTPUT_DIR = PROJECT_DIR / "models" / "deep"

SAMPLE_RATE = 2000
N_MELS = 64
IMAGE_SIZE = 128
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.001

LABEL_TO_ID = {"normal": 0, "abnormal": 1}
ID_TO_LABEL = ["normal", "abnormal"]

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. Dataset: audio to log-mel spectrogram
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
    def __init__(self, csv_file):
        
        self.data = pd.read_csv(csv_file)
        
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

        # Compute log-mel spectrogram
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=SAMPLE_RATE,
            n_fft=256,
            hop_length=64,
            n_mels=N_MELS,
            fmax=SAMPLE_RATE // 2,
        )

        log_mel = librosa.power_to_db(mel, ref=np.max)

        # Normalize the spectrogram
        log_mel = (log_mel + 80.0) / 80.0
        log_mel = np.clip(log_mel, 0.0, 1.0)

        # Resize to a fixed 128 x 128 representation
        from PIL import Image

        image = Image.fromarray(
            (log_mel * 255).astype(np.uint8)
        )
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

        array = np.asarray(image, dtype=np.float32) / 255.0

        # Shape: channels x height x width
        tensor = torch.from_numpy(array).unsqueeze(0)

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

        # Each frequency column becomes a 32-dimensional token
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
# 7. Train each model and save the best checkpoint
# --------------------------------------------------

def train_model(name, model, train_loader, val_loader):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    trainable_parameters = [
        p for p in model.parameters() if p.requires_grad
    ]

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=LEARNING_RATE,
    )

    best_f1 = -1.0
    best_state = None
    history = []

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

        print(
            f"{name} | Epoch {epoch}/{EPOCHS} | "
            f"train loss={train_metrics['loss']:.4f} | "
            f"val accuracy={val_metrics['accuracy']:.4f} | "
            f"val abnormal F1={val_metrics['f1_abnormal']:.4f}"
        )

        if val_metrics["f1_abnormal"] > best_f1:
            best_f1 = val_metrics["f1_abnormal"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    model_path = OUTPUT_DIR / f"{name}.onnx"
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
        raise RuntimeError(f"ONNX output mismatch for {name}")

    metrics_path = OUTPUT_DIR / f"{name}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")

    return model


# --------------------------------------------------
# 8. Main
# --------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_csv = SPLITS_DIR / "train.csv"
    val_csv = SPLITS_DIR / "validation.csv"

    if not train_csv.is_file() or not val_csv.is_file():
        raise FileNotFoundError(
            "Missing data/splits/train.csv or validation.csv. "
            "Run training/split_data.py first."
        )

    print("Loading datasets...")
    train_dataset = PCGDataset(train_csv)
    val_dataset = PCGDataset(val_csv)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print(f"Training recordings: {len(train_dataset)}")
    print(f"Validation recordings: {len(val_dataset)}")
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs per model: {EPOCHS}")

    models_to_train = [
        ("custom_cnn", CustomCNN()),
        ("resnet18", ResNetPCG()),
        ("transformer_cnn", TransformerCNN()),
    ]

    for name, model in models_to_train:
        print(f"\n{'=' * 50}")
        print(f"Training {name}")
        print(f"{'=' * 50}")

        train_model(name, model, train_loader, val_loader)

    print("\nAll deep-learning models have been trained and exported to ONNX.")


if __name__ == "__main__":
    main()
