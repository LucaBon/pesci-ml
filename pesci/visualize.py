"""Visualizzazione di una foto annotata e della sua foto passaporto."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .annotations import Rect
from .config import POINT_CLASSES
from .dataset import read_image
from .transforms import passport

STYLES = {"fish": ("yellow", None), "non_fish": ("orange", None), "head": ("green", "o"),
          "tail": ("red", "x"), "up_fin": ("red", "^"), "low_fin": ("pink", "v")}


def figure(item, images_dir):
    image = read_image(item.path(images_dir))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    left.imshow(image)
    for shape in item.shapes:
        color, marker = STYLES[shape.name]
        if isinstance(shape, Rect):
            left.add_patch(Rectangle((shape.x, shape.y), shape.width, shape.height,
                                     fill=False, color=color, label=shape.name))
        else:
            left.scatter(shape.x, shape.y, color=color, marker=marker, label=shape.name)
    left.legend()
    left.set_title(item.key)
    if set(POINT_CLASSES) <= {shape.name for shape in item.shapes}:
        right.imshow(passport(image, item))
        right.set_title("Foto passaporto")
    else:
        right.set_title("Senza foto passaporto: pinne non annotate")
    return fig


def show(item, images_dir):
    figure(item, images_dir)
    plt.show()
