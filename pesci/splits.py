"""Divisione fissa delle foto in 4 parti, che non hanno barche in comune.

Con una divisione casuale foto quasi identiche finirebbero sia in training sia in test.
"""
import csv
from dataclasses import dataclass

from .config import LABELS, SPLITS_FILE


@dataclass(frozen=True)
class Photo:
    key: str
    boat: str
    fold: int

    @property
    def species(self):
        return self.key.split("/")[0]

    @property
    def label(self):
        return LABELS[self.species]


def load(path=SPLITS_FILE):
    """Tutte le foto di training, comprese NoF e quelle senza annotazioni."""
    with open(path, newline="", encoding="utf-8") as source:
        return [Photo(row["photo"], row["boat"], int(row["fold"])) for row in csv.DictReader(source)]


def split(items, photos, test_fold):
    """Divide items (foto o annotazioni) in (training, test); il test è la parte test_fold."""
    folds = {photo.key: photo.fold for photo in photos}
    if test_fold not in folds.values():
        raise ValueError(f"Parte inesistente: {test_fold}")
    missing = [item.key for item in items if item.key not in folds]
    if missing:
        raise ValueError(f"{len(missing)} foto senza parte assegnata, per esempio {missing[0]}")
    return ([item for item in items if folds[item.key] != test_fold],
            [item for item in items if folds[item.key] == test_fold])
