from collections import Counter, defaultdict

import pytest

from pesci import annotations, splits
from pesci.config import ANNOTATIONS_FILE, CLASSES


def test_file_covers_every_annotated_photo_once():
    photos = splits.load()
    keys = [photo.key for photo in photos]
    assert len(keys) == len(set(keys)) == 3777
    assert {item.key for item in annotations.load(ANNOTATIONS_FILE)} <= set(keys)
    assert Counter(photo.species for photo in photos)["NoF"] == 465


def test_a_boat_is_never_in_two_folds():
    folds = defaultdict(set)
    for photo in splits.load():
        folds[photo.boat].add(photo.fold)
    assert all(len(found) == 1 for found in folds.values())
    assert set.union(*folds.values()) == {0, 1, 2, 3}


def test_default_test_fold_contains_every_class():
    train, test = splits.split(splits.load(), splits.load(), 0)
    assert {p.species for p in train} == {p.species for p in test} == set(CLASSES)
    assert not {p.boat for p in train} & {p.boat for p in test}


def test_split_rejects_unknown_photos_and_folds():
    photos = splits.load()
    with pytest.raises(ValueError, match="senza parte"):
        splits.split([splits.Photo("ALB/nuova.jpg", "A", 0)], photos, 0)
    with pytest.raises(ValueError, match="inesistente"):
        splits.split(photos, photos, 9)
