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
from .training import fast_bfloat16

STRIDE = 8
SIZE = (384, 224)
EMPTY, FISH, IGNORED = 0, 1, 2


def fish_points(item):
    """Testa, coda, pinna superiore e inferiore di un'annotazione (4 x 2, in pixel).

    Le pinne sono NaN negli altri pesci di cui non si distinguono dorso e ventre.
    """
    names = {shape.name for shape in item.shapes}
    if names.isdisjoint(("up_fin", "low_fin")):
        head, tail = item.get("head"), item.get("tail")
        return np.array([(head.x, head.y), (tail.x, tail.y), *[(np.nan, np.nan)] * 2], np.float32)
    return np.array([(p.x, p.y) for p in map(item.get, POINT_CLASSES)], dtype=np.float32)


class FishDataset(Dataset):
    """Foto e punti dei pesci, in pixel della foto ridimensionata a size.

    points e ignored hanno un elemento per foto, in pixel della foto originale: la lista dei
    pesci (4 x 2) e quella dei pesci visibili solo in parte (testa e coda, 2 x 2), sui quali
    il rilevatore non viene né premiato né punito. Una foto senza pesci ha liste vuote.
    Restituisce (foto, punti K x 4 x 2, tipo K), con tipo FISH, IGNORED o EMPTY.
    """

    def __init__(self, paths, points=None, ignored=None, size=SIZE, training=False, seed=0):
        self.paths = list(paths)
        self.points = [[] for _ in self.paths] if points is None else list(points)
        self.ignored = [[] for _ in self.paths] if ignored is None else list(ignored)
        self.slots = max([1] + [len(a) + len(b) for a, b in zip(self.points, self.ignored)])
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
        fishes, ignored = self.points[index], self.ignored[index]
        points = np.zeros((self.slots, 4, 2))
        kind = np.full(self.slots, EMPTY)
        for slot, fish in enumerate(fishes):
            points[slot], kind[slot] = fish, FISH
        for slot, ends in enumerate(ignored, len(fishes)):
            points[slot, :2], kind[slot] = ends, IGNORED
        points *= np.divide(self.size, original)
        if self.training:
            image, flat = transforms.augment_photo(
                image, self.rng, max_degrees=25, max_zoom=0.3, points=points.reshape(-1, 2))
            points = flat.reshape(points.shape)
            centre = points[:, :2].mean(1)
            outside = ~((centre >= 0) & (centre < self.size)).all(1)
            # Il centro è uscito dalla foto, ma una parte del pesce può essere ancora visibile.
            kind[outside & (kind == FISH)] = IGNORED
        return (torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255,
                torch.from_numpy(points.astype(np.float32)), torch.from_numpy(kind))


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


def _cell_centres(height, width, device):
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device),
                          indexing="ij")
    return (torch.stack((x, y)).float() + 0.5) * STRIDE


def detection_loss(scores, offsets, points, kind):
    """Focal loss di CenterNet sui centri, più errore dei punti relativo alla lunghezza del pesce.

    points è N x K x 4 x 2, kind è N x K. Ogni cella positiva impara i punti del pesce più vicino.
    """
    cells = _cell_centres(*scores.shape[-2:], scores.device)
    fish, ignored = (kind == FISH)[:, :, None, None], (kind == IGNORED)[:, :, None, None]
    head, tail = points[:, :, 0], points[:, :, 1]
    centre = (head + tail) / 2
    length = (head - tail).norm(dim=2).clamp(min=4 * STRIDE)[:, :, None, None]
    distance = (cells - centre[..., None, None]).norm(dim=2) / length
    # La cella più vicina al centro, e quelle entro il 10% della lunghezza, sono positive.
    nearest = distance == distance.amin((2, 3), keepdim=True)
    candidate = (nearest | (distance < 0.1)) & fish
    positive = candidate.any(1)
    target = (torch.exp(-(distance / 0.12) ** 2 / 2) * fish).amax(1)

    # Attorno a un pesce visibile solo in parte lo sfondo non conta.
    axis = (tail - head)[..., None, None]
    offset = cells - head[..., None, None]
    along = ((offset * axis).sum(2) / (axis ** 2).sum(2).clamp(min=1e-6)).clamp(0, 1)
    apart = (offset - along[:, :, None] * axis).norm(dim=2)
    negative = ~positive & ~((apart < 0.25 * length) & ignored).any(1)

    log_p, log_not_p, p = F.logsigmoid(scores), F.logsigmoid(-scores), scores.sigmoid()
    per_photo = positive.sum((1, 2)).clamp(min=1)
    good = ((1 - p) ** 2 * log_p * positive).sum((1, 2)) / per_photo
    fishes = fish.sum((1, 2, 3)).clamp(min=1)
    bad = ((1 - target) ** 4 * p ** 2 * log_not_p * negative).sum((1, 2)) / fishes
    focal = -(good + bad).mean()

    owner = torch.where(candidate, distance, torch.inf).argmin(1)
    rows = torch.arange(len(points), device=points.device)[:, None, None]
    wanted = points[rows, owner].permute(0, 3, 4, 1, 2)
    predicted = offsets.unflatten(1, (4, 2)) * STRIDE + cells[None, None]
    known = ~wanted.isnan()  # di alcuni pesci non si sa dove siano le pinne
    error = (predicted - torch.where(known, wanted, 0)).abs() * known / length[rows, owner].permute(0, 3, 4, 1, 2)
    # Le pinne servono solo per sapere qual è il lato superiore: pesano meno.
    weight = error.new_tensor((1.0, 1.0, 0.5, 0.5)).view(1, 4, 1, 1, 1)
    error = (F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=0.05)
             * weight).sum((1, 2))
    located = (error * positive).sum((1, 2)) / per_photo
    return focal + 2 * located.sum() / positive.any((1, 2)).sum().clamp(min=1)


def train_detector(model, dataset, epochs=8, batch_size=16, lr=1e-3, log=print):
    """Addestra il rilevatore e restituisce la loss media di ogni epoca."""
    device = next(model.parameters()).device
    autocast = fast_bfloat16(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        drop_last=len(dataset) % batch_size == 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=epochs * len(loader))
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, points, kind in loader:
            with torch.autocast(device.type, torch.bfloat16, enabled=autocast):
                outputs = model(images.to(device))
            loss = detection_loss(*outputs, points.to(device), kind.to(device))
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
