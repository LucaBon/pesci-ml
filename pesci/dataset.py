"""Dataset PyTorch dei pesci ritagliati e raddrizzati."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import transforms


def read_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


class PassportDataset(Dataset):
    """Restituisce (immagine 3 x size x size in [0, 1], etichetta).

    Le foto passaporto si calcolano una volta e restano in memoria: per 3.500
    foto a 96 pixel servono circa 100 MB.
    """

    def __init__(self, items, images_dir, size=96, training=False, seed=0):
        self.items = list(items)
        self.images_dir = images_dir
        self.size = size
        self.training = training
        self.rng = np.random.default_rng(seed)
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        if index not in self._cache:
            image = read_image(item.path(self.images_dir))
            self._cache[index] = transforms.passport(image, item, self.size)
        image = self._cache[index]
        if self.training:
            image = transforms.augment(image, self.rng)
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
        return tensor, item.label


def normalized_crop(path, points, size, length=1.2):
    """Ritaglio raddrizzato del pesce, con i colori corretti in base alla foto intera."""
    image = read_image(path)
    return transforms.normalize_colors(
        transforms.fish_crop(image, points, size, length), image[::8, ::8])


class CropDataset(Dataset):
    """Pesci ritagliati e raddrizzati a partire dai 4 punti; senza labels l'etichetta è -1.

    In training si tiene in memoria un ritaglio 1,5 volte più largo, da cui ogni volta se ne
    estrae uno casuale: circa 850 MB per 3.300 pesci.
    """

    def __init__(self, paths, points, labels=None, size=(272, 136), training=False, seed=0):
        self.paths, self.points = list(paths), list(points)
        self.labels = [-1] * len(self.paths) if labels is None else list(labels)
        self.size = tuple(size)
        self.training = training
        self.rng = np.random.default_rng(seed)
        self._cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index not in self._cache:
            scale = 1.5 if self.training else 1
            self._cache[index] = normalized_crop(
                self.paths[index], self.points[index],
                tuple(int(side * scale) for side in self.size), 1.2 * scale)
        image = self._cache[index]
        if self.training:
            image = transforms.augment_crop(image, self.size, self.rng)
        return torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255, self.labels[index]
