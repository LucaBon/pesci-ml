import json

import pytest

from pesci import annotations
from pesci.annotations import ImageAnnotation, Point, Rect
from pesci.config import ANNOTATIONS_FILE, IGNORED_FILE, LABELS, OTHER_FISH_FILE, ROOT
from scripts import apply_review


def make(species="ALB", filename="img_1.jpg", **changes):
    shapes = {"fish": Rect("fish", 10, 20, 40, 30), "non_fish": Rect("non_fish", 60, 60, 10, 10),
              "head": Point("head", 45, 30), "tail": Point("tail", 12, 30),
              "up_fin": Point("up_fin", 30, 22), "low_fin": Point("low_fin", 30, 45), **changes}
    return ImageAnnotation(species, filename, tuple(s for s in shapes.values() if s))


def test_labels_are_the_original_classifier_ones():
    assert LABELS == {"ALB": 0, "BET": 1, "DOL": 2, "LAG": 3,
                      "NoF": 4, "OTHER": 5, "SHARK": 6, "YFT": 7}


ALL_FILES = [ROOT / "annotations" / f"{name}.json" for name in (
    "ALL", "ALL_clean", "ALL_clean_definitive", "ALL_merged", "ALL_reviewed", "other_fish")] + sorted(
    (ROOT / "annotations" / "sparse annotations").glob("*.json"))


@pytest.mark.parametrize("path", ALL_FILES, ids=lambda p: p.stem)
def test_every_repository_file_loads(path):
    with open(path) as source:
        raw = json.load(source)
    items = annotations.load(path)
    assert len(items) == len(raw) > 0
    assert [i.key for i in items] == ["/".join(r["filename"].split("/")[-2:]) for r in raw]


MERGED = ROOT / "annotations" / "ALL_merged.json"
DEFINITIVE = ROOT / "annotations" / "ALL_clean_definitive.json"


def test_definitive_file_has_no_problems():
    assert [i.key for i in annotations.load(DEFINITIVE) if annotations.problems(i)] == []


def test_merged_file_is_the_merge_of_the_definitive_one():
    items = annotations.load(DEFINITIVE)
    merged, discarded = annotations.merge(items)
    assert annotations.load(MERGED) == merged
    assert (len(items), len(merged), len(discarded)) == (3519, 3311, 208)
    assert {i.key for i in items} == {i.key for i in merged}
    assert not any(annotations.problems(i) for i in merged)


def test_reviewed_files_come_from_the_review():
    with open(apply_review.REVIEW, encoding="utf-8") as source:
        items, other, ignored = apply_review.apply(annotations.load(MERGED), json.load(source))
    assert annotations.load(ANNOTATIONS_FILE) == items
    assert annotations.load(OTHER_FISH_FILE) == other
    assert sum(map(len, annotations.load_ignored(IGNORED_FILE).values())) == len(ignored)
    assert not any(annotations.problems(i) for i in items)
    assert not any(item.species == "NoF" for item in items + other)


def corrected(**change):
    item = make()
    head = item.get("head")
    review = {"corrections": [{"photo": item.key, "head_before": [head.x, head.y],
                               "conf": "high", **change}], "other_fish": []}
    return apply_review.apply([item], review)


def test_corrections():
    before, (main, other, _) = make(), corrected(flip=True, swap=True)
    after = main[0]
    for one, two in (("head", "tail"), ("up_fin", "low_fin")):
        old, new = before.get(one), after.get(two)
        assert (old.x, old.y) == (new.x, new.y)
    assert other == [] and after.get("fish") == before.get("fish")

    assert corrected(remove=True) == ([], [], [])
    assert corrected(flip=True, conf="low")[0] == [before]
    # Un pesce di specie diversa dall'etichetta non va insegnato al classificatore.
    main, other, _ = corrected(visible_species="YFT")
    assert main == [] and other == [before]


def test_other_fish_teach_the_species_only_when_recognised():
    found = {"photo": "ALB/img_1.jpg", "conf": "high", "head": [50, 50], "tail": [10, 50],
             "size": [100, 100]}
    review = {"corrections": [], "other_fish": [found]}
    main, other, _ = apply_review.apply([], review)
    assert main == [] and len(other) == 1
    found["species_ok"] = True
    main, other, _ = apply_review.apply([], review)
    assert other == [] and [i.species for i in main] == ["ALB"]
    assert annotations.problems(main[0]) == []  # le pinne possono mancare, ma solo insieme
    one_fin = main[0].with_shapes([*main[0].shapes, annotations.Point("up_fin", 30, 45)])
    assert annotations.problems(one_fin) == ["low_fin: 0 annotazioni invece di 1"]


def test_points_moved_to_another_fish_keep_the_side():
    (item,), _, _ = corrected(points={"head": [245, 230], "tail": [212, 230]}, size=[246, 400])
    assert item.get("up_fin").y < 230 < item.get("low_fin").y
    fish = item.get("fish")
    assert fish.x < 212 and fish.x + fish.width == 246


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
