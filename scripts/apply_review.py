"""Applica annotations/review.json ad ALL_merged.json: python -m scripts.apply_review

Scrive in annotations/:
- ALL_reviewed.json: i pesci della specie indicata dall'etichetta. Insegnano la specie al classificatore;
- other_fish.json: i pesci di specie diversa, dubbia o non riconoscibile. Li usa solo il rilevatore;
- ignored.csv: i pesci visibili solo in parte, sui quali il rilevatore non viene valutato.
"""
import csv
import json
from collections import defaultdict

import numpy as np

from pesci import annotations
from pesci.annotations import Point, Rect
from pesci.config import ANNOTATIONS_FILE, FINS, IGNORED_FILE, OTHER_FISH_FILE, ROOT

SOURCE = ROOT / "annotations" / "ALL_merged.json"
REVIEW = ROOT / "annotations" / "review.json"


def _side(points):
    """Vettore dal ventre al dorso, perpendicolare all'asse coda-testa e lungo 1."""
    axis = points["head"] - points["tail"]
    normal = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    return normal if (points["up_fin"] - points["low_fin"]) @ normal > 0 else -normal


def _bounds(points, size, margin=0.05):
    """Rettangolo attorno ai punti, con un margine proporzionale alla lunghezza del pesce.

    size è (larghezza, altezza) della foto: il rettangolo non ne esce.
    """
    values = np.array(list(points.values()))
    extra = margin * np.linalg.norm(points["head"] - points["tail"])
    low, high = np.clip((values.min(0) - extra, values.max(0) + extra), 0, size)
    return Rect("fish", *map(float, low), *map(float, high - low))


def correct(item, change):
    points = {s.name: np.array([s.x, s.y]) for s in item.shapes if isinstance(s, Point)}
    moved = {name: np.array(xy) for name, xy in change.get("points", {}).items()}
    points.update(moved)
    if change.get("swap"):
        points["head"], points["tail"] = points["tail"], points["head"]
    centre = (points["head"] + points["tail"]) / 2
    length = np.linalg.norm(points["head"] - points["tail"])
    if np.linalg.norm((points["up_fin"] + points["low_fin"]) / 2 - centre) > 0.6 * length:
        # I punti delle pinne erano su un altro pesce: resta valido solo il lato.
        side = _side(points)
        points["up_fin"], points["low_fin"] = centre + side * length / 5, centre - side * length / 5
    if change.get("flip"):
        points["up_fin"], points["low_fin"] = points["low_fin"], points["up_fin"]

    fish = item.get("fish")
    outside = any(not (fish.x - 5 <= x <= fish.x + fish.width + 5
                       and fish.y - 5 <= y <= fish.y + fish.height + 5) for x, y in points.values())
    if moved and outside:
        fish = _bounds(points, change["size"])
    shapes = []
    for shape in item.shapes:
        if shape.name == "non_fish" and shape.overlaps(fish) and fish is not item.get("fish"):
            continue
        if isinstance(shape, Point):
            shape = Point(shape.name, *map(float, points[shape.name]))
        shapes.append(fish if shape.name == "fish" else shape)
    return item.with_shapes(shapes)


def _ends(item):
    return tuple(np.array([item.get(name).x, item.get(name).y]) for name in ("head", "tail"))


def _same_fish(head, tail, item):
    other = _ends(item)
    length = max(np.linalg.norm(head - tail), np.linalg.norm(other[0] - other[1]))
    return np.linalg.norm((head + tail) / 2 - (other[0] + other[1]) / 2) < 0.2 * length


def apply(items, review):
    """Restituisce (pesci della specie dell'etichetta, altri pesci, righe di ignored.csv)."""
    changes = {(c["photo"], *c["head_before"]): c for c in review["corrections"]}
    main, other, ignored = [], [], []
    for item in items:
        head = item.get("head")
        change = changes.pop((item.key, round(head.x, 1), round(head.y, 1)), None)
        if change is None or change["conf"] == "low":
            main.append(item)
        elif not change.get("remove"):
            (other if "visible_species" in change else main).append(correct(item, change))
    if changes:
        raise ValueError(f"Correzioni senza annotazione: {list(changes)[:3]}")

    known = defaultdict(list)
    for item in main + other:
        known[item.key].append(item)
    for found in review["other_fish"]:
        head, tail = np.array(found["head"]), np.array(found["tail"])
        if any(_same_fish(head, tail, item) for item in known[found["photo"]]):
            continue
        # Nelle NoF un pesce non viene insegnato: per la competizione la foto resta senza pesci.
        if found.get("partial") or found["conf"] == "low" or found["photo"].startswith("NoF/"):
            ignored.append((found["photo"], *found["head"], *found["tail"]))
            continue
        points = {"head": head, "tail": tail}
        if "up" in found:
            length = np.linalg.norm(head - tail)
            side = _side({**points, "up_fin": np.array(found["up"]), "low_fin": (head + tail) / 2})
            for name, sign in zip(FINS, (1, -1)):
                points[name] = (head + tail) / 2 + sign * side * length / 5
        species, filename = found["photo"].split("/")
        item = annotations.ImageAnnotation(species, filename, (
            _bounds(points, found["size"]), *(Point(name, *map(float, xy)) for name, xy in points.items())))
        known[item.key].append(item)
        # species_ok: riconosciuto senza vedere l'etichetta, e coincide con l'etichetta.
        (main if found.get("species_ok") else other).append(item)
    return main, other, ignored


def main():
    with open(REVIEW, encoding="utf-8") as source:
        review = json.load(source)
    items, other, ignored = apply(annotations.load(SOURCE), review)
    annotations.save(items, ANNOTATIONS_FILE)
    annotations.save(other, OTHER_FISH_FILE)
    with open(IGNORED_FILE, "w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(("photo", "head_x", "head_y", "tail_x", "tail_y"))
        writer.writerows(ignored)
    print(f"{len(items)} pesci della specie indicata, {len(other)} altri pesci, {len(ignored)} parziali")


if __name__ == "__main__":
    main()
