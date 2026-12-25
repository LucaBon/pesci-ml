"""Dataset PyTorch delle foto passaporto e delle foto intere."""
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


class PhotoDataset(Dataset):
    """Foto intere ridimensionate a size = (larghezza, altezza).

    labels può mancare, per le foto da classificare: in quel caso l'etichetta è -1.
    Le foto ridimensionate restano in memoria: circa 1 GB per 3.777 foto a 384 x 224.
    """

    def __init__(self, paths, labels=None, size=(384, 224), training=False, seed=0):
        self.paths = list(paths)
        self.labels = [-1] * len(self.paths) if labels is None else list(labels)
        self.size = tuple(size)
        self.training = training
        self.rng = np.random.default_rng(seed)
        self._cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index not in self._cache:
            with Image.open(self.paths[index]) as image:
                image.draft("RGB", (2 * self.size[0], 2 * self.size[1]))  # JPEG più veloci
                self._cache[index] = np.asarray(
                    image.convert("RGB").resize(self.size, Image.Resampling.BILINEAR))
        image = self._cache[index]
        if self.training:
            image = transforms.augment_photo(image, self.rng)
        return torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255, self.labels[index]
