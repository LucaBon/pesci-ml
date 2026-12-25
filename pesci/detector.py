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


NO_FISH, FISH, UNCERTAIN = 0, 1, 2


def fish_points(item):
    """Testa, coda, pinna superiore e inferiore (4 x 2, in pixel); NaN per le pinne non annotate."""
    found = {shape.name: (shape.x, shape.y) for shape in item.shapes if shape.name in POINT_CLASSES}
    return np.array([found.get(name, (np.nan, np.nan)) for name in POINT_CLASSES], dtype=np.float32)


class FishDataset(Dataset):
    """Foto con i punti di tutti i pesci, in pixel della foto ridimensionata a size.

    points ha un elemento per foto: un array K x 4 x 2 in pixel della foto originale.
    uncertain, nello stesso formato, indica ciò che forse è un pesce: lì il rilevatore non
    viene né premiato né punito. Ogni elemento è (immagine, punti M x 4 x 2, stato M).
    """

    def __init__(self, paths, points=None, size=SIZE, training=False, seed=0, uncertain=None):
        def tidy(groups):
            groups = [None] * len(self.paths) if groups is None else groups
            return [np.zeros((0, 4, 2)) if g is None else np.reshape(g, (-1, 4, 2)) for g in groups]

        self.paths = list(paths)
        self.points = tidy(points)
        self.uncertain = tidy(uncertain)
        self.most = max([1, *(len(a) + len(b) for a, b in zip(self.points, self.uncertain))])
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
        sure, unsure = self.points[index], self.uncertain[index]
        points = np.concatenate((sure, unsure)) * np.divide(self.size, original)
        state = np.repeat((FISH, UNCERTAIN), (len(sure), len(unsure)))
        if self.training:
            image, points = transforms.augment_photo(
                image, self.rng, max_degrees=25, max_zoom=0.3, points=points)
            centre = points[:, :2].mean(1)
            state[((centre < 0) | (centre >= self.size)).any(1)] = NO_FISH
        padding = self.most - len(points)
        return (torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255,
                torch.from_numpy(np.pad(points, ((0, padding), (0, 0), (0, 0))).astype(np.float32)),
                torch.from_numpy(np.pad(state, (0, padding))))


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


def detection_loss(scores, offsets, points, state):
    """Focal loss di CenterNet sui centri, più errore dei punti relativo alla lunghezza del pesce.

    points è N x M x 4 x 2 (NaN: punto ignoto) e state N x M vale NO_FISH, FISH o UNCERTAIN.
    """
    cells = _cell_centres(*scores.shape[-2:], scores.device)
    centre = points[:, :, :2].mean(2)
    length = (points[:, :, 0] - points[:, :, 1]).norm(dim=2).clamp(min=4 * STRIDE)
    distance = (cells[None, None] - centre[..., None, None]).norm(dim=2) / length[..., None, None]
    fish = (state == FISH)[..., None, None]
    # La cella più vicina al centro, e quelle entro il 10% della lunghezza, sono positive.
    # Se due pesci si contendono una cella vince il più vicino.
    nearest = distance == distance.amin((2, 3), keepdim=True)
    rivals = distance.masked_fill(~fish, torch.inf)
    owned = rivals == rivals.amin(1, keepdim=True)
    positive = (nearest | ((distance < 0.1) & owned)) & fish
    target = (torch.exp(-(distance / 0.12) ** 2 / 2) * fish).amax(1)
    anywhere = positive.any(1)
    ignored = ((distance < 0.35) & (state == UNCERTAIN)[..., None, None]).any(1)

    log_p, log_not_p, p = F.logsigmoid(scores), F.logsigmoid(-scores), scores.sigmoid()
    per_fish = positive.sum((2, 3)).clamp(min=1)
    good = (((1 - p) ** 2 * log_p)[:, None] * positive).sum((2, 3)) / per_fish
    bad = ((1 - target) ** 4 * p ** 2 * log_not_p * ~(anywhere | ignored)).sum((1, 2))
    focal = -(good.sum(1) + bad).mean()

    predicted = offsets.unflatten(1, (4, 2)) * STRIDE + cells[None, None]
    known = points.isfinite()
    error = (predicted[:, None] - points.nan_to_num()[..., None, None]).abs() / length[..., None, None, None, None]
    # Le pinne servono solo per sapere qual è il lato superiore: pesano meno.
    weight = error.new_tensor((1.0, 1.0, 0.5, 0.5)).view(1, 1, 4, 1, 1, 1) * known[..., None, None]
    error = (F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=0.05)
             * weight).sum((2, 3))
    located = (error * positive).sum((2, 3)) / per_fish
    return focal + 2 * located.sum() / fish.sum().clamp(min=1)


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
        for images, points, state in loader:
            with torch.autocast(device.type, torch.bfloat16, enabled=autocast):
                outputs = model(images.to(device))
            loss = detection_loss(*outputs, points.to(device), state.to(device))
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
def detect(model, dataset, batch_size=32, most=1):
    """I pesci più evidenti di ogni foto, dal più sicuro: (punteggi N x most, punti N x most x 4 x 2).

    I punti sono in pixel della foto originale. Un picco vicino a uno più alto è lo stesso pesce;
    se i picchi sono meno di most i punteggi restanti sono 0 e i punti ripetono il primo.
    """
    device = next(model.parameters()).device
    model.eval()
    all_scores = np.zeros((len(dataset), most), dtype=np.float32)
    all_points = np.zeros((len(dataset), most, 4, 2), dtype=np.float32)
    row = 0
    for images, _, _ in DataLoader(dataset, batch_size=batch_size):
        heat, offsets = model(images.to(device))
        cells = _cell_centres(*heat.shape[-2:], device)
        places = (offsets.unflatten(1, (4, 2)) * STRIDE + cells).flatten(3).permute(0, 3, 1, 2)
        peaks = heat.masked_fill(heat < F.max_pool2d(heat[:, None], 3, 1, 1)[:, 0], -torch.inf)
        best, index = peaks.flatten(1).topk(min(most * 8, peaks[0].numel()), dim=1)
        for scores, points in zip(best.sigmoid().cpu().numpy(),
                                  places[torch.arange(len(best), device=device)[:, None], index].cpu().numpy()):
            chosen = []
            for k in range(len(scores)):
                if len(chosen) == most or (chosen and scores[k] == 0):
                    break
                middle = points[k, :2].mean(0)
                if all(np.linalg.norm(middle - points[j, :2].mean(0))
                       >= 0.3 * np.linalg.norm(points[j, 0] - points[j, 1]) for j in chosen):
                    chosen.append(k)
            all_scores[row, :len(chosen)] = scores[chosen]
            all_points[row] = points[chosen[0]]
            all_points[row, :len(chosen)] = points[chosen]
            all_points[row] *= np.divide(dataset._cache[row][0], dataset.size)
            row += 1
    return all_scores, all_points
