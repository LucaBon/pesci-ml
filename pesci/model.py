"""Classificatore: la rete a 7 convoluzioni del progetto originale, in PyTorch."""
from torch import nn

from .config import CLASSES


def _conv(inputs, outputs, pool):
    layers = [nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
              nn.BatchNorm2d(outputs), nn.ReLU()]
    return layers + [nn.MaxPool2d(2)] if pool else layers


class FishNet(nn.Module):
    """Riceve N x 3 x 96 x 96 e restituisce i punteggi N x classi, prima della softmax."""

    def __init__(self, n_classes=len(CLASSES), dropout=0.25):
        super().__init__()
        self.features = nn.Sequential(
            *_conv(3, 16, pool=True), *_conv(16, 64, pool=True),
            *_conv(64, 64, pool=True), *_conv(64, 64, pool=True),
            *_conv(64, 64, pool=False), *_conv(64, 64, pool=False),
            *_conv(64, 64, pool=True))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 3 * 3, 1024), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(1024, n_classes))

    def forward(self, images):
        return self.classifier(self.features(images))
