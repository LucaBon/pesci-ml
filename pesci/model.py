"""Classificatori in PyTorch: pesce ritagliato (CropNet) e rete del 2016 (FishNet)."""
import timm
import torch
from torch import nn

from .config import CLASSES


def _conv(inputs, outputs, pool):
    layers = [nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
              nn.BatchNorm2d(outputs), nn.ReLU()]
    return layers + [nn.MaxPool2d(2)] if pool else layers


class FishNet(nn.Module):
    """La rete a 7 convoluzioni del 2016. Riceve N x 3 x 96 x 96 e restituisce i punteggi N x classi, prima della softmax."""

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


class CropNet(nn.Module):
    """Classificatore del pesce ritagliato, con una rete timm pre-addestrata su ImageNet.

    Riceve immagini in [0, 1]; la normalizzazione è parte del modello.
    pretrained_file permette di usare pesi già scaricati, dove Hugging Face non è raggiungibile.
    """

    def __init__(self, backbone="resnet18d", size=(400, 200), pretrained=True,
                 pretrained_file=None):
        super().__init__()
        self.settings = {"backbone": backbone, "size": tuple(size)}
        overlay = {"file": str(pretrained_file)} if pretrained_file else None
        self.net = timm.create_model(backbone, pretrained=pretrained, num_classes=len(CLASSES),
                                     pretrained_cfg_overlay=overlay)
        for name in ("mean", "std"):
            values = torch.tensor(self.net.pretrained_cfg[name]).view(1, 3, 1, 1)
            self.register_buffer(name, values, persistent=False)

    def forward(self, images):
        return self.net((images - self.mean) / self.std)
