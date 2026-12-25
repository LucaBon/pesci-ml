import json
from dataclasses import replace

import pytest

from pesci import annotations
from pesci.annotations import ImageAnnotation, Point, Rect
from pesci.config import ANNOTATIONS_FILE, LABELS, ROOT, UNKNOWN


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


DEFINITIVE = ROOT / "annotations" / "ALL_clean_definitive.json"


def test_definitive_file_has_no_problems():
    assert [i.key for i in annotations.load(DEFINITIVE) if annotations.problems(i)] == []


def test_merged_file_is_the_merge_of_the_definitive_one():
    items = annotations.load(DEFINITIVE)
    merged, discarded = annotations.merge(items)
    assert annotations.load(ROOT / "annotations" / "ALL_merged.json") == merged
    assert (len(items), len(merged), len(discarded)) == (3519, 3311, 208)
    assert {i.key for i in items} == {i.key for i in merged}
    assert [i.key for i in merged if annotations.problems(i)] == []
    # In questa foto ogni non_fish copriva l'altro pesce: è facoltativo, quindi non è un problema.
    assert [i.key for i in merged if all(s.name != "non_fish" for s in i.shapes)] == ["YFT/img_03313.jpg"] * 2


def test_a_fish_can_have_its_own_species(tmp_path):
    item = replace(make("OTHER", up_fin=None, low_fin=None, non_fish=None), fish_species="ALB")
    annotations.save([item], tmp_path / "a.json")
    assert annotations.load(tmp_path / "a.json") == [item]
    assert (item.key, item.label) == ("OTHER/img_1.jpg", LABELS["ALB"])
    assert annotations.problems(item) == []


def test_unknown_or_uncertain_fish_do_not_teach_species(tmp_path):
    unknown = replace(make(), fish_species=UNKNOWN)
    uncertain = replace(make(), uncertain=True)
    annotations.save([unknown, uncertain], tmp_path / "a.json")
    assert annotations.load(tmp_path / "a.json") == [unknown, uncertain]
    assert unknown.label is None and uncertain.label == LABELS["ALB"]
    assert [i.classifiable for i in (make(), unknown, uncertain)] == [True, False, False]


def test_reviewed_file():
    items = annotations.load(ANNOTATIONS_FILE)
    assert [i.key for i in items if annotations.problems(i)] == []
    # Nessun pesce è annotato due volte.
    by_photo = {}
    for item in items:
        by_photo.setdefault(item.key, []).append(item.get("fish"))
    assert [key for key, found in by_photo.items()
            if any(a.iou(b) > 0.8 for n, a in enumerate(found) for b in found[:n])] == []


def test_iou():
    rect = Rect("fish", 0, 0, 10, 10)
    assert rect.iou(rect) == 1
    assert rect.iou(Rect("fish", 5, 0, 10, 10)) == pytest.approx(1 / 3)
    assert rect.iou(Rect("fish", 20, 20, 5, 5)) == 0


def test_merge_keeps_the_last_annotation_of_the_same_fish():
    first, last = make(), make(fish=Rect("fish", 11, 20, 40, 32))
    other = make(filename="img_2.jpg")
    assert annotations.merge([first, other, last]) == ([other, last], [(first, last)])


def test_merge_keeps_two_fish_and_fixes_the_background():
    far = Rect("fish", 58, 58, 20, 20)  # coperto dal non_fish di make()
    clean = Rect("non_fish", 80, 5, 10, 10)
    merged, discarded = annotations.merge([make(), make(fish=far, non_fish=clean)])
    assert discarded == [] and [i.get("non_fish") for i in merged] == [clean, clean]

    merged, _ = annotations.merge([make(), make(fish=far, non_fish=Rect("non_fish", 12, 22, 5, 5))])
    assert all(s.name != "non_fish" for i in merged for s in i.shapes)


def test_fins_flipped():
    swapped = make(up_fin=Point("up_fin", 30, 45), low_fin=Point("low_fin", 30, 22))
    assert annotations.fins_flipped(make(), swapped)
    assert not annotations.fins_flipped(make(), make())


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
