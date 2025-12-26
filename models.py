import torch
import torch.nn as nn

# -----------------------------------------------------------------------------
# MODEL IMPLEMENTATION NOTES
#
# Goal:
#   Build a model that consumes the audio features produced by `LoadAudio`
#   and outputs logits over the audio scene classes.
#
# Features:
#   - You may pass *multiple* features from the DataLoader
#     Keep their order consistent with the dataset.
#   - Example loader usage:
#         for (feat1, feat2, labels) in loader:
#             logits = model(feat1, feat2)
#
# 1D vs 2D:
#   - Starting with 1D raw waveforms is fine.
#   - Converting to 2D (Spectrograms / Mel-Spectrograms) is common and often
#     improves performance; design the network (e.g., CNNs) to match the feature
#     dimensionality.
#
# Evaluation requirements:
#   - Forward must accept features in the same order they are yielded by the dataset.
#   - Your model must have ≤ 5M trainable parameters (enforced during review).
# -----------------------------------------------------------------------------


# TODO: design and implement a better model
class AudioClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        # Input: [batch, channel=1, freq=128, time=861]
        # Conv blocks: keep channels moderate to fit parameter budget
        self.features = nn.Sequential(
            # conv1
            nn.Conv2d(1, 64, kernel_size=11, stride=2, padding=4),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 2)),  # only pool freq dim
            # conv2
            nn.Conv2d(64, 128, kernel_size=9, stride=2, padding=3),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 2)),
            # conv3
            nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 2)),
            # conv4
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

        # reduce to fixed-length representation
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

        # self.conv1d = nn.Conv1d(1, 50, kernel_size=5, stride=2, padding=2)
        # self.pool = nn.AdaptiveAvgPool1d(1)
        # self.output = nn.Linear(50, num_classes)

    def forward(self, feature1):
        x = feature1  # expecting [B, 1, T]
        x = self.features(x)
        x = self.classifier(x)

        # x = feature1
        # x = self.conv1d(x)  # Single conv layer
        # x = self.pool(x)  # Reduce temporal dimension to 1
        # x = x.squeeze(-1)  # [B, C, 1] -> [B, C]
        # x = self.output(x)  # [B, num_classes]
        return x
