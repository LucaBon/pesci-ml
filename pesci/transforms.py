"""Trasformazioni di immagini (array uint8 righe x colonne x 3) e annotazioni."""
import math

import numpy as np
from PIL import Image

from .annotations import Rect, Point


def _map_shapes(item, rect, point):
    return item.with_shapes(rect(s) if isinstance(s, Rect) else point(s) for s in item.shapes)


def mirror(image, item, horizontal=False, vertical=False):
    """Specchia foto e annotazioni: horizontal scambia destra e sinistra, vertical alto e basso."""
    height, width = image.shape[:2]
    if horizontal:
        image = image[:, ::-1]
        # Un punto indica un pixel (0..width-1), un rettangolo un intervallo [x, x+width).
        item = _map_shapes(
            item,
            lambda r: Rect(r.name, width - r.x - r.width, r.y, r.width, r.height),
            lambda p: Point(p.name, width - 1 - p.x, p.y))
    if vertical:
        image = image[::-1]
        item = _map_shapes(
            item,
            lambda r: Rect(r.name, r.x, height - r.y - r.height, r.width, r.height),
            lambda p: Point(p.name, p.x, height - 1 - p.y))
    return image.copy(), item


def resize(image, item, size):
    """Ridimensiona foto e annotazioni a size = (larghezza, altezza)."""
    height, width = image.shape[:2]
    fx, fy = size[0] / width, size[1] / height
    resized = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BICUBIC))
    return resized, _map_shapes(
        item,
        lambda r: Rect(r.name, r.x * fx, r.y * fy, r.width * fx, r.height * fy),
        lambda p: Point(p.name, p.x * fx, p.y * fy))


def passport(image, item, size=96):
    """"Foto passaporto": pesce orizzontale, testa a destra, pinna superiore in alto.

    La finestra contiene tutto il rettangolo del pesce, anche dopo la rotazione,
    ed è deformata in un quadrato size x size.
    """
    def xy(name):
        point = item.get(name)
        return np.array([point.x, point.y], dtype=float)

    axis = xy("head") - xy("tail")
    length = np.linalg.norm(axis)
    if length == 0:
        raise ValueError(f"{item.key}: testa e coda coincidono")
    right = axis / length
    down = np.array([-right[1], right[0]])
    if (xy("low_fin") - xy("up_fin")) @ down < 0:
        down = -down  # pesce rovesciato: serve anche una specchiatura

    fish = item.get("fish")
    corners = np.array([(x, y) for x in (fish.x, fish.x + fish.width)
                        for y in (fish.y, fish.y + fish.height)])
    along, across = corners @ right, corners @ down
    origin = along.min() * right + across.min() * down
    step_x = right * np.ptp(along) / size
    step_y = down * np.ptp(across) / size
    # PIL chiede la trasformazione dalle coordinate di uscita a quelle della foto.
    coefficients = (step_x[0], step_y[0], origin[0], step_x[1], step_y[1], origin[1])
    return np.asarray(Image.fromarray(image).transform(
        (size, size), Image.Transform.AFFINE, coefficients, Image.Resampling.BILINEAR))


def salt_pepper(image, probability, rng):
    """Mette a 0 una frazione dei valori e a 255 una frazione uguale."""
    noise = rng.random(image.shape)
    output = image.copy()
    output[noise < probability] = 0
    output[noise > 1 - probability] = 255
    return output


def scale_colors(image, max_change, rng):
    """Moltiplica ogni canale per un fattore casuale in [1 - max_change, 1 + max_change]."""
    factors = rng.uniform(1 - max_change, 1 + max_change, size=3)
    return np.clip(np.rint(image * factors), 0, 255).astype(np.uint8)


def pca_colors(image, sigma, rng):
    """Variazione dei colori lungo le componenti principali (Krizhevsky et al., 2012)."""
    pixels = image.reshape(-1, 3) / 255.0
    values, vectors = np.linalg.eigh(np.cov(pixels, rowvar=False))
    shift = vectors @ (values * rng.normal(0, sigma, size=3))
    return np.clip(np.rint(image + 255 * shift), 0, 255).astype(np.uint8)


def rotate_translate(image, degrees, dx, dy):
    """Ruota attorno al centro e trasla di (dx, dy) pixel; i bordi scoperti sono neri."""
    return np.asarray(Image.fromarray(image).rotate(
        degrees, Image.Resampling.BILINEAR, translate=(dx, dy)))


def augment(image, rng, max_translation=0.2, max_degrees=5.0, max_color=0.1, max_noise=0.0):
    """Variazione casuale di una foto passaporto, da usare solo in training."""
    image = scale_colors(image, max_color, rng)
    image = salt_pepper(image, rng.uniform(0, max_noise), rng)
    distance, direction = rng.uniform(0, max_translation), rng.uniform(0, 2 * math.pi)
    return rotate_translate(image, rng.uniform(-max_degrees, max_degrees),
                            int(distance * image.shape[1] * math.cos(direction)),
                            int(distance * image.shape[0] * math.sin(direction)))


def _random_view(width, height, rng, max_degrees, max_zoom, max_translation):
    """Specchiature, rotazione, zoom e spostamento casuali: (matrice, spostamento) dall'uscita alla foto."""
    angle = math.radians(rng.uniform(-max_degrees, max_degrees))
    zoom = rng.uniform(1 - max_zoom, 1 + max_zoom)
    a, b = math.cos(angle) / zoom, math.sin(angle) / zoom
    flip_x, flip_y = rng.choice((-1, 1), size=2)
    matrix = np.array([[a * flip_x, b * flip_y], [-b * flip_x, a * flip_y]])
    centre = np.array([width, height]) / 2
    shift = rng.uniform(-max_translation, max_translation, size=2) * (width, height)
    return matrix, centre + shift - matrix @ centre


def _apply_view(image, matrix, offset, size):
    coefficients = (*matrix[0], offset[0], *matrix[1], offset[1])
    return np.asarray(Image.fromarray(image).transform(
        size, Image.Transform.AFFINE, coefficients, Image.Resampling.BILINEAR))


def augment_photo(image, rng, max_degrees=10.0, max_zoom=0.2, max_translation=0.1, max_color=0.3,
                  points=None):
    """Variazione casuale di una foto intera: specchiature, rotazione, zoom e colori.

    I colori variano molto perché ogni barca ha una luce diversa. Con points
    (N x 2, in pixel) restituisce anche i punti spostati insieme alla foto.
    """
    height, width = image.shape[:2]
    matrix, offset = _random_view(width, height, rng, max_degrees, max_zoom, max_translation)
    image = scale_colors(_apply_view(image, matrix, offset, (width, height)), max_color, rng)
    if points is None:
        return image
    return image, (points - offset) @ np.linalg.inv(matrix).T


def normalize_colors(image, reference=None):
    """Porta ogni canale a media 118 e deviazione 60, misurate su reference (di solito la foto intera).

    Toglie le dominanti di colore, per esempio il verde delle foto notturne.
    """
    pixels = (image if reference is None else reference).reshape(-1, 3).astype(np.float32)
    mean, deviation = pixels.mean(0), pixels.std(0) + 8  # 8: non amplifica il rumore
    return np.clip((image - mean) / deviation * 60 + 118, 0, 255).astype(np.uint8)


def fish_crop(image, points, size=(272, 136), length=1.2):
    """Pesce orizzontale, testa a destra e pinna superiore in alto, senza deformazioni.

    points contiene testa, coda, pinna superiore e pinna inferiore (4 x 2, in pixel).
    La finestra è lunga length volte la distanza tra testa e coda.
    """
    head, tail, up, low = np.asarray(points, dtype=float)
    distance = np.linalg.norm(head - tail)
    if distance == 0:
        raise ValueError("Testa e coda coincidono")
    right = (head - tail) / distance
    down = np.array([-right[1], right[0]])
    if (low - up) @ down < 0:  # con pinne ignote (NaN) il verso resta quello della foto
        down = -down
    matrix = np.column_stack((right, down)) * length * distance / size[0]
    return _apply_view(image, matrix, (head + tail) / 2 - matrix @ np.array(size) / 2, size)


def augment_crop(image, size, rng, max_degrees=12.0, max_zoom=1.25, max_translation=0.1,
                 max_color=0.3):
    """Ritaglio casuale di dimensione size da un ritaglio più largo, per il training.

    Imita gli errori del rilevatore: ritagli storti, spostati e, metà delle volte, capovolti.
    """
    centre = np.array(image.shape[1::-1]) / 2
    angle, zoom = math.radians(rng.uniform(-max_degrees, max_degrees)), rng.uniform(1 / max_zoom, max_zoom)
    matrix = zoom * np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    matrix = matrix @ np.diag((-1 if rng.random() < 0.1 else 1, rng.choice((-1, 1))))
    centre = centre + rng.uniform(-max_translation, max_translation, size=2) * size
    offset = centre - matrix @ np.array(size) / 2
    return scale_colors(_apply_view(image, matrix, offset, tuple(size)), max_color, rng)
