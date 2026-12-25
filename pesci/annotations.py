"""Lettura, controllo e campionamento delle annotazioni JSON.

Coordinate: x cresce verso destra, y verso il basso, in pixel della foto originale.
"""
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from .config import LABELS, POINT_CLASSES, RECT_CLASSES, UNKNOWN


@dataclass(frozen=True)
class Rect:
    name: str
    x: float
    y: float
    width: float
    height: float

    def overlaps(self, other):
        return (self.x < other.x + other.width and other.x < self.x + self.width
                and self.y < other.y + other.height and other.y < self.y + self.height)

    def iou(self, other):
        """Area in comune divisa per area totale: 1 se coincidono, 0 se sono separati."""
        width = min(self.x + self.width, other.x + other.width) - max(self.x, other.x)
        height = min(self.y + self.height, other.y + other.height) - max(self.y, other.y)
        common = max(width, 0) * max(height, 0)
        return common / (self.width * self.height + other.width * other.height - common)

    def crop(self, image):
        """Ritaglia il rettangolo da un array (righe, colonne, ...)."""
        x0, y0 = max(0, int(self.x)), max(0, int(self.y))
        x1, y1 = int(self.x + self.width), int(self.y + self.height)
        return image[y0:max(y0, y1), x0:max(x0, x1)]


@dataclass(frozen=True)
class Point:
    name: str
    x: float
    y: float


@dataclass(frozen=True)
class ImageAnnotation:
    species: str  # cartella della foto, cioè l'etichetta della competizione
    filename: str
    shapes: tuple
    fish_species: str | None = None  # specie di questo pesce, se diversa dalla cartella
    uncertain: bool = False  # forse non è un pesce: il rilevatore ignora quella zona

    @property
    def key(self):
        """Identificativo della foto, uguale su ogni computer: 'ALB/img_00003.jpg'."""
        return f"{self.species}/{self.filename}"

    @property
    def label(self):
        """Etichetta del pesce, che può essere diversa da quella della foto; None se ignota."""
        return LABELS.get(self.fish_species or self.species)

    @property
    def classifiable(self):
        """Vero se si può usare per insegnare le specie."""
        return self.label is not None and not self.uncertain

    def path(self, images_dir):
        return Path(images_dir) / self.species / self.filename

    def get(self, name):
        """L'unica annotazione con quel nome; errore se manca o è ripetuta."""
        found = [shape for shape in self.shapes if shape.name == name]
        if len(found) != 1:
            raise ValueError(f"{self.key}: attesa una annotazione '{name}', trovate {len(found)}")
        return found[0]

    def with_shapes(self, shapes):
        return replace(self, shapes=tuple(shapes))


def _parse_shape(raw):
    name = raw["class"]
    if name in RECT_CLASSES:
        return Rect(name, raw["x"], raw["y"], raw["width"], raw["height"])
    if name in POINT_CLASSES:
        return Point(name, raw["x"], raw["y"])
    raise ValueError(f"Classe di annotazione sconosciuta: {name!r}")


def parse_image(raw):
    # Del percorso originale contano solo la specie e il nome del file.
    parts = raw["filename"].replace("\\", "/").split("/")
    if len(parts) < 2 or parts[-2] not in LABELS:
        raise ValueError(f"Specie non riconosciuta nel percorso: {raw['filename']!r}")
    fish_species = raw.get("species")
    if fish_species is not None and fish_species not in (*LABELS, UNKNOWN):
        raise ValueError(f"Specie del pesce non riconosciuta: {fish_species!r}")
    return ImageAnnotation(parts[-2], parts[-1],
                           tuple(_parse_shape(shape) for shape in raw["annotations"]), fish_species,
                           bool(raw.get("uncertain", False)))


def load(path):
    with open(path, encoding="utf-8") as source:
        return [parse_image(raw) for raw in json.load(source)]


def save(items, path):
    def shape_dict(shape):
        kind = "rect" if isinstance(shape, Rect) else "point"
        values = {k: v for k, v in vars(shape).items() if k != "name"}
        return {"class": shape.name, "type": kind, **values}

    data = [{"class": "image", "filename": item.key,
             **({"species": item.fish_species} if item.fish_species else {}),
             **({"uncertain": True} if item.uncertain else {}),
             "annotations": [shape_dict(shape) for shape in item.shapes]} for item in items]
    with open(path, "w", encoding="utf-8") as target:
        json.dump(data, target, indent=4)


def problems(item, image_size=None):
    """Elenca i problemi di una foto. image_size è (larghezza, altezza), se nota."""
    found = []
    counts = Counter(shape.name for shape in item.shapes)
    for name in RECT_CLASSES + POINT_CLASSES:
        # Pinne e sfondo sono facoltativi: mancano nei pesci aggiunti con la revisione.
        optional = name in ("up_fin", "low_fin", "non_fish")
        if counts[name] > 1 or (counts[name] == 0 and not optional):
            found.append(f"{name}: {counts[name]} annotazioni invece di 1")

    for shape in item.shapes:
        right, bottom = shape.x, shape.y
        if isinstance(shape, Rect):
            right, bottom = shape.x + shape.width, shape.y + shape.height
            if shape.width <= 0 or shape.height <= 0:
                found.append(f"{shape.name}: dimensioni non positive")
        outside = shape.x < 0 or shape.y < 0
        if image_size is not None:
            outside = outside or right > image_size[0] or bottom > image_size[1]
        if outside:
            found.append(f"{shape.name}: fuori dalla foto")

    if counts["fish"] == counts["non_fish"] == 1 and item.get("fish").overlaps(item.get("non_fish")):
        found.append("fish e non_fish si sovrappongono")
    return found


def fins_flipped(first, second):
    """Vero se due annotazioni dello stesso pesce scambiano pinna superiore e inferiore."""
    def side(item):
        head, tail, up, low = (item.get(name) for name in POINT_CLASSES)
        return ((head.x - tail.x) * (low.y - up.y) - (head.y - tail.y) * (low.x - up.x)) > 0

    return side(first) != side(second)


def merge(items, same_fish_iou=0.2):
    """Tiene una sola annotazione per pesce. Restituisce (annotazioni, scartate).

    scartate è una lista di coppie (scartata, tenuta). Tra due annotazioni dello stesso
    pesce vince l'ultima: nel file del 2016 è quella coerente con le altre foto YFT.
    Pesci diversi nella stessa foto restano voci separate; un non_fish che copre un
    altro pesce viene sostituito con quello di un'altra voce, o tolto se non ce n'è uno valido.
    """
    kept, discarded = defaultdict(list), []
    for item in reversed(items):
        fish = item.get("fish")
        same = next((other for other in kept[item.key]
                     if fish.iou(other.get("fish")) >= same_fish_iou), None)
        if same:
            discarded.append((item, same))
        else:
            kept[item.key].append(item)

    fixed = {}
    for group in kept.values():
        fishes = [item.get("fish") for item in group]
        backgrounds = [shape for item in group for shape in item.shapes
                       if shape.name == "non_fish" and not any(map(shape.overlaps, fishes))]
        for item in group:
            background = [shape for shape in item.shapes if shape.name == "non_fish"]
            if len(group) > 1 and not all(shape in backgrounds for shape in background):
                others = [shape for shape in item.shapes if shape.name != "non_fish"]
                fixed[id(item)] = item.with_shapes(others + backgrounds[:1])
            else:
                fixed[id(item)] = item
    return [fixed[id(item)] for item in items if id(item) in fixed], discarded[::-1]


def sample(items, fraction, seed=0):
    """Sottoinsieme casuale con la stessa frazione di foto per ogni specie."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction deve essere tra 0 e 1")
    by_species = defaultdict(list)
    for item in items:
        by_species[item.species].append(item)
    rng = random.Random(seed)
    return [item for species in sorted(by_species)
            for item in rng.sample(by_species[species], int(fraction * len(by_species[species])))]
