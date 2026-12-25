import json

import pytest

from pesci import annotations
from pesci.annotations import ImageAnnotation, Point, Rect
from pesci.config import ANNOTATIONS_FILE, LABELS, ROOT


def make(species="ALB", filename="img_1.jpg", **changes):
    shapes = {"fish": Rect("fish", 10, 20, 40, 30), "non_fish": Rect("non_fish", 60, 60, 10, 10),
              "head": Point("head", 45, 30), "tail": Point("tail", 12, 30),
              "up_fin": Point("up_fin", 30, 22), "low_fin": Point("low_fin", 30, 45), **changes}
    return ImageAnnotation(species, filename, tuple(s for s in shapes.values() if s))


def test_labels_are_the_original_classifier_ones():
    assert LABELS == {"ALB": 0, "BET": 1, "DOL": 2, "LAG": 3,
                      "NoF": 4, "OTHER": 5, "SHARK": 6, "YFT": 7}


ALL_FILES = sorted((ROOT / "annotations").glob("*.json")) + sorted(
    (ROOT / "annotations" / "sparse annotations").glob("*.json"))


@pytest.mark.parametrize("path", ALL_FILES, ids=lambda p: p.stem)
def test_every_repository_file_loads(path):
    with open(path) as source:
        raw = json.load(source)
    items = annotations.load(path)
    assert len(items) == len(raw) > 0
    assert [i.key for i in items] == ["/".join(r["filename"].split("/")[-2:]) for r in raw]


def test_definitive_file_has_no_problems():
    assert [i.key for i in annotations.load(ANNOTATIONS_FILE) if annotations.problems(i)] == []


def test_save_and_load_round_trip(tmp_path):
    annotations.save([make()], tmp_path / "a.json")
    assert annotations.load(tmp_path / "a.json") == [make()]


def test_unknown_species_is_rejected():
    with pytest.raises(ValueError):
        annotations.parse_image({"filename": "/x/TONNO/img.jpg", "annotations": []})


def test_problems():
    assert annotations.problems(make(), (100, 100)) == []
    assert "tail: 0" in annotations.problems(make(tail=None))[0]
    assert annotations.problems(make(), (65, 100)) == ["non_fish: fuori dalla foto"]
    assert annotations.problems(make(head=Point("head", -1, 5))) == ["head: fuori dalla foto"]
    assert annotations.problems(make(non_fish=Rect("non_fish", 45, 45, 9, 9))) == [
        "fish e non_fish si sovrappongono"]


def test_sample_keeps_species_proportions_and_is_repeatable():
    items = [make("ALB", f"a{i}") for i in range(20)] + [make("LAG", f"l{i}") for i in range(10)]
    chosen = annotations.sample(items, 0.5, seed=1)
    assert [i.species for i in chosen] == ["ALB"] * 10 + ["LAG"] * 5
    assert chosen == annotations.sample(items, 0.5, seed=1)


def test_split_never_separates_annotations_of_the_same_photo():
    items = annotations.load(ANNOTATIONS_FILE)
    train, test = annotations.split(items)
    assert len(train) + len(test) == len(items)
    assert not {i.key for i in train} & {i.key for i in test}
    assert {i.species for i in train} == {i.species for i in test}
