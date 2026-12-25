"""Rilevatore: trova il pesce nella foto intera, con testa, coda e pinne.

La rete divide la foto in celle di 8 pixel. Per ogni cella stima quanto è probabile
che lì ci sia il centro di un pesce e dove sono i 4 punti rispetto a quella cella.
Così i 4 punti appartengono sempre allo stesso pesce, anche se in foto ce ne sono altri.
"""
import numpy as np
import timm
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from . import transforms
from .config import POINT_CLASSES

STRIDE = 8
SIZE = (384, 224)


def fish_points(item):
    """Testa, coda, pinna superiore e inferiore di un'annotazione (4 x 2, in pixel)."""
    return np.array([(p.x, p.y) for p in map(item.get, POINT_CLASSES)], dtype=np.float32)


class FishDataset(Dataset):
    """Foto e punti del pesce, in pixel della foto ridimensionata a size.

    points ha un elemento per foto: un array 4 x 2 in pixel della foto originale,
    oppure None se la foto non contiene pesci.
    """

    def __init__(self, paths, points=None, size=SIZE, training=False, seed=0):
        self.paths = list(paths)
        self.points = [None] * len(self.paths) if points is None else list(points)
        self.size = tuple(size)
        self.training = training
        self.rng = np.random.default_rng(seed)
        self._cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index not in self._cache:
            with Image.open(self.paths[index]) as image:
                self._cache[index] = image.size, np.asarray(
                    image.convert("RGB").resize(self.size, Image.Resampling.BILINEAR))
        original, image = self._cache[index]
        points = self.points[index]
        present = points is not None
        points = points * np.divide(self.size, original) if present else np.zeros((4, 2))
        if self.training:
            image, points = transforms.augment_photo(
                image, self.rng, max_degrees=25, max_zoom=0.3, points=points)
            centre = points[:2].mean(0)
            present = present and bool((centre >= 0).all() and (centre < self.size).all())
        return (torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255,
                torch.from_numpy(np.asarray(points, dtype=np.float32)), present)


class FishDetector(nn.Module):
    """Riceve N x 3 x H x W in [0, 1]; restituisce punteggi N x H/8 x W/8 e punti N x 8 x H/8 x W/8."""

    def __init__(self, backbone="resnet18d", size=SIZE, pretrained=True, pretrained_file=None):
        super().__init__()
        self.settings = {"backbone": backbone, "size": tuple(size)}
        overlay = {"file": str(pretrained_file)} if pretrained_file else None
        self.net = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                     out_indices=(2, 3, 4), pretrained_cfg_overlay=overlay)
        config = timm.get_pretrained_cfg(backbone)
        for name in ("mean", "std"):
            self.register_buffer(name, torch.tensor(getattr(config, name)).view(1, 3, 1, 1),
                                 persistent=False)
        self.lateral = nn.ModuleList(nn.Conv2d(c, 96, 1) for c in self.net.feature_info.channels())
        self.smooth = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(96), nn.ReLU())
        self.head = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.ReLU(), nn.Conv2d(96, 9, 1))
        with torch.no_grad():
            self.head[-1].bias[0] = -4.0  # all'inizio quasi nessuna cella contiene un pesce

    def forward(self, images):
        features = self.net((images - self.mean) / self.std)
        x = None
        for feature, lateral in zip(reversed(features), reversed(self.lateral)):
            y = lateral(feature)
            x = y if x is None else y + F.interpolate(x, size=y.shape[-2:], mode="nearest")
        output = self.head(self.smooth(x)).float()
        return output[:, 0], output[:, 1:]

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"settings": self.settings, "weights": self.state_dict()}, path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**data["settings"], pretrained=False)
        model.load_state_dict(data["weights"])
        return model.eval()


def _cell_centres(height, width, device):
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device),
                          indexing="ij")
    return (torch.stack((x, y)).float() + 0.5) * STRIDE


def detection_loss(scores, offsets, points, present):
    """Focal loss di CenterNet sui centri, più errore dei punti relativo alla lunghezza del pesce."""
    cells = _cell_centres(*scores.shape[-2:], scores.device)
    centre = points[:, :2].mean(1)
    length = (points[:, 0] - points[:, 1]).norm(dim=1).clamp(min=4 * STRIDE)
    distance = (cells[None] - centre[:, :, None, None]).norm(dim=1) / length[:, None, None]
    target = torch.exp(-(distance / 0.12) ** 2 / 2) * present[:, None, None]
    # La cella più vicina al centro, e quelle entro il 10% della lunghezza, sono positive.
    nearest = distance == distance.amin((1, 2), keepdim=True)
    positive = (nearest | (distance < 0.1)) & present[:, None, None]

    log_p, log_not_p, p = F.logsigmoid(scores), F.logsigmoid(-scores), scores.sigmoid()
    per_photo = positive.sum((1, 2)).clamp(min=1)
    good = ((1 - p) ** 2 * log_p * positive).sum((1, 2)) / per_photo
    bad = ((1 - target) ** 4 * p ** 2 * log_not_p * ~positive).sum((1, 2))
    focal = -(good + bad).mean()

    predicted = offsets.unflatten(1, (4, 2)) * STRIDE + cells[None, None]
    error = (predicted - points[:, :, :, None, None]).abs() / length[:, None, None, None, None]
    # Le pinne servono solo per sapere qual è il lato superiore: pesano meno.
    weight = error.new_tensor((1.0, 1.0, 0.5, 0.5)).view(1, 4, 1, 1, 1)
    error = (F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=0.05)
             * weight).sum((1, 2))
    located = (error * positive).sum((1, 2)) / per_photo
    return focal + 2 * located.sum() / present.sum().clamp(min=1)


def train_detector(model, dataset, epochs=8, batch_size=16, lr=1e-3, log=print, autocast=False):
    """Addestra il rilevatore e restituisce la loss media di ogni epoca."""
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        drop_last=len(dataset) % batch_size == 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=epochs * len(loader))
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, points, present in loader:
            with torch.autocast(device.type, torch.bfloat16, enabled=autocast):
                outputs = model(images.to(device))
            loss = detection_loss(*outputs, points.to(device), present.to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(images)
            seen += len(images)
        history.append(total / seen)
        log(f"Epoca {epoch:>3}  loss rilevatore {history[-1]:.4f}")
    return history


@torch.no_grad()
def detect(model, dataset, batch_size=32):
    """Per ogni foto: (punteggi N, punti N x 4 x 2) del pesce più evidente, in pixel della foto originale."""
    device = next(model.parameters()).device
    model.eval()
    scores, points = [], []
    for images, _, _ in DataLoader(dataset, batch_size=batch_size):
        heat, offsets = model(images.to(device))
        best = heat.flatten(1).argmax(1)
        rows = torch.arange(len(best), device=device)
        cells = _cell_centres(*heat.shape[-2:], device).flatten(1)[:, best].T
        found = offsets.flatten(2)[rows, :, best].unflatten(1, (4, 2)) * STRIDE + cells[:, None]
        scores.append(heat.flatten(1)[rows, best].sigmoid().cpu())
        points.append(found.cpu())
    points = torch.cat(points).numpy()
    for index in range(len(points)):
        points[index] *= np.divide(dataset._cache[index][0], dataset.size)
    return torch.cat(scores).numpy(), points
