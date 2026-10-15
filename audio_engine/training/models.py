
import torch
from torch import nn
from torchvision import models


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
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Linear(64, 2)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class ResNetTransfer(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.network = models.resnet18(weights=weights)

        # Replace the ImageNet classifier with two PCG classes.
        self.network.fc = nn.Linear(
            self.network.fc.in_features,
            2,
        )

        # Freeze the pretrained backbone initially.
        for parameter in self.network.parameters():
            parameter.requires_grad = False

        for parameter in self.network.fc.parameters():
            parameter.requires_grad = True

    def forward(self, x):
        # Convert one-channel spectrograms to three channels.
        x = x.repeat(1, 3, 1, 1)
        return self.network(x)


class TransformerCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Pool over frequency to obtain one vector per time step.
        self.projection = nn.Linear(64, 128)

        layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=2,
        )

        self.classifier = nn.Linear(128, 2)

    def forward(self, x):
        x = self.cnn(x)

        # [batch, channels, frequency, time]
        x = x.mean(dim=2)
        x = x.transpose(1, 2)

        x = self.projection(x)
        x = self.transformer(x)
        x = x.mean(dim=1)

        return self.classifier(x)
