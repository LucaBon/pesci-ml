"""Ricrea annotations/splits.csv dalle foto: a quale barca e a quale parte appartiene ognuna.

Uso: python -m scripts.build_splits

Le foto con lo sfondo simile finiscono nello stesso gruppo; i gruppi sono poi stati uniti
a mano in "barche" guardando camera, equipaggio e risoluzione. Nel dubbio sono stati uniti.
"""
import csv
from multiprocessing import Pool

import numpy as np
from PIL import Image

from pesci.config import IMAGES_DIR, SPLITS_FILE

SIMILARITY = 0.35

# Per ogni barca, la prima foto (specie/numero) di ciascun gruppo automatico che ne fa parte.
BOATS = {
    "A": (
        "ALB/00019 "
    ),
    "B": (
        "ALB/00003 ALB/00010 YFT/00061 BET/00443 NoF/00146 ALB/01079 ALB/04917 ALB/06313 "
    ),
    "C": (
        "ALB/00012 ALB/02689 NoF/00094 DOL/01397 NoF/03318 NoF/04506 "
    ),
    "D": (
        "ALB/00015 ALB/00037 ALB/00136 ALB/00361 "
    ),
    "E": (
        "BET/01118 ALB/00294 ALB/00215 ALB/00291 "
    ),
    "F": (
        "ALB/00206 ALB/00188 ALB/00110 ALB/00032 ALB/02058 BET/00329 ALB/06545 "
    ),
    "G": (
        "BET/01215 NoF/01925 YFT/01625 ALB/07452 NoF/04063 NoF/06375 NoF/04501 NoF/07115 "
        "NoF/07544 YFT/02364 "
    ),
    "H": (
        "ALB/00074 "
    ),
    "I": (
        "ALB/04308 "
    ),
    "J": (
        "ALB/01738 ALB/00594 ALB/00130 ALB/00668 ALB/00762 ALB/00366 ALB/00706 ALB/00994 "
        "ALB/03047 YFT/00312 ALB/04982 ALB/03357 ALB/01638 ALB/02820 ALB/03780 ALB/04537 "
        "ALB/04771 ALB/06995 BET/03315 BET/07545 NoF/07758 "
    ),
}

# Barche che potrebbero essere imparentate (C e D) stanno nella stessa parte.
FOLDS = {"A": 0, "B": 1, "C": 2, "D": 2, "E": 3, "F": 3, "G": 3, "H": 3, "I": 3, "J": 3}


def thumbnail(path):
    with Image.open(path) as image:
        image.draft("RGB", (320, 180))
        small = image.convert("RGB").resize((64, 36), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float32).mean(2)


def box_mean(images, radius):
    padded = np.pad(images, ((0, 0), (radius + 1, radius), (radius + 1, radius)), mode="edge")
    total = padded.cumsum(1).cumsum(2)
    n = 2 * radius + 1
    return (total[:, n:, n:] - total[:, :-n, n:] - total[:, n:, :-n] + total[:, :-n, :-n]) / n ** 2


def similarity(images):
    """Correlazione tra le foto dopo aver tolto luminosità e contrasto locali."""
    mean = box_mean(images, 5)
    deviation = np.sqrt(np.maximum(box_mean(images ** 2, 5) - mean ** 2, 0))
    flat = ((images - mean) / (deviation + 8)).reshape(len(images), -1)
    flat -= flat.mean(1, keepdims=True)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    return flat @ flat.T


def connected_groups(linked):
    """Gruppi di foto collegate tra loro, anche indirettamente."""
    groups = np.full(len(linked), -1)
    for start in range(len(linked)):
        if groups[start] >= 0:
            continue
        groups[start], stack = start, [start]
        while stack:
            found = np.where(linked[stack.pop()] & (groups < 0))[0]
            groups[found] = start
            stack += found.tolist()
    return groups


def main():
    paths = sorted(IMAGES_DIR.glob("*/*.jpg"))
    keys = [f"{path.parent.name}/{path.name}" for path in paths]
    with Pool() as pool:
        images = np.stack(pool.map(thumbnail, paths, chunksize=32))
    groups = connected_groups(similarity(images) >= SIMILARITY)
    boats = {short.replace("/", "/img_") + ".jpg": boat
             for boat, photos in BOATS.items() for short in photos.split()}
    # start è la prima foto del gruppo: un gruppo non previsto dà KeyError.
    rows = [(key, boats[keys[start]], FOLDS[boats[keys[start]]]) for key, start in zip(keys, groups)]
    with open(SPLITS_FILE, "w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(("photo", "boat", "fold"))
        writer.writerows(rows)
    print(f"{len(rows)} foto salvate in {SPLITS_FILE}")


if __name__ == "__main__":
    main()
