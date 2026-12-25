import numpy as np
import pytest

from pesci import transforms
from pesci.annotations import ImageAnnotation, Point, Rect
from test_annotations import make


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("horizontal,vertical", [(1, 0), (0, 1), (1, 1)])
def test_mirror_moves_annotations_with_the_pixels(horizontal, vertical):
    item = make()
    image = np.zeros((80, 100, 3), np.uint8)
    item.get("fish").crop(image)[:] = 100
    head = item.get("head")
    image[head.y, head.x] = 255

    mirrored, moved = transforms.mirror(image, item, horizontal, vertical)

    crop = moved.get("fish").crop(mirrored)
    assert crop.shape == (30, 40, 3)  # larghezza e altezza non si scambiano
    assert crop.min() == 100 and (mirrored > 0).sum() == crop.size
    assert mirrored[moved.get("head").y, moved.get("head").x, 0] == 255
    back, original = transforms.mirror(mirrored, moved, horizontal, vertical)
    assert original == item and np.array_equal(back, image)


def test_resize_scales_annotations():
    image, item = transforms.resize(np.zeros((80, 100, 3), np.uint8), make(), (200, 40))
    assert image.shape == (40, 200, 3)
    assert item.get("fish") == Rect("fish", 20, 10, 80, 15)
    assert item.get("tail") == Point("tail", 24, 15)


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("degrees", [0, 30, 90, 135, 180, 250, 315])
def test_passport_puts_head_right_and_upper_fin_up(degrees, flipped):
    angle = np.radians(degrees)
    along = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-along[1], along[0]]) * (-1 if flipped else 1)
    centre = np.array([100, 100])
    places = {"head": centre + 50 * along, "tail": centre - 50 * along,
              "up_fin": centre - 25 * across, "low_fin": centre + 25 * across}
    colors = {"head": (255, 0, 0), "tail": (0, 255, 0),
              "up_fin": (0, 0, 255), "low_fin": (255, 255, 0)}
    image = np.zeros((200, 200, 3), np.uint8)
    rows, columns = np.mgrid[:200, :200]
    for name, (x, y) in places.items():
        image[(columns - x) ** 2 + (rows - y) ** 2 <= 36] = colors[name]
    points = np.array(list(places.values()))
    low, high = points.min(0) - 8, points.max(0) + 8
    item = ImageAnnotation("ALB", "x.jpg", (
        Rect("fish", *low, *(high - low)), *(Point(n, *p) for n, p in places.items())))

    result = transforms.passport(image, item, 96)

    def position(name):
        distance = np.abs(result.astype(int) - colors[name]).sum(2)
        assert (distance < 60).any(), f"{name} è finito fuori dalla foto passaporto"
        return np.argwhere(distance < 60).mean(0)  # riga, colonna

    assert result.shape == (96, 96, 3)
    assert position("head")[1] > position("tail")[1] + 30
    assert position("head")[0] == pytest.approx(position("tail")[0], abs=2)
    assert position("up_fin")[0] < position("low_fin")[0] - 10


def test_passport_rejects_coincident_head_and_tail():
    with pytest.raises(ValueError):
        transforms.passport(np.zeros((80, 100, 3), np.uint8), make(head=Point("head", 12, 30)))


def test_noise_and_colors(rng):
    image = np.full((100, 100, 3), 128, np.uint8)
    noisy = transforms.salt_pepper(image, 0.1, rng)
    assert (noisy == 0).mean() == pytest.approx(0.1, abs=0.02)
    assert (noisy == 255).mean() == pytest.approx(0.1, abs=0.02)
    assert (image == 128).all()

    photo = rng.integers(0, 256, (50, 50, 3), dtype=np.uint8)
    changed = transforms.pca_colors(photo, 0.2, rng)
    assert changed.dtype == np.uint8 and changed.shape == photo.shape


def test_augment_keeps_brightness(rng):
    # Il codice del 2016 portava le foto di training sotto il 10% di luminosità.
    image = np.full((96, 96, 3), 128, np.uint8)
    for _ in range(20):
        result = transforms.augment(image, rng)
        assert result.shape == image.shape
        assert 114 <= np.median(result) <= 142


def test_augment_photo_keeps_most_of_the_photo_visible(rng):
    image = np.full((224, 384, 3), 128, np.uint8)
    for _ in range(20):
        result = transforms.augment_photo(image, rng)
        assert result.shape == image.shape and result.dtype == np.uint8
        assert (result.max(2) > 60).mean() > 0.6


def test_augment_photo_without_changes_is_the_photo_or_a_mirror(rng):
    image = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    mirrors = [image[::y, ::x] for x in (1, -1) for y in (1, -1)]
    for _ in range(10):
        result = transforms.augment_photo(image, rng, 0, 0, 0, 0)
        assert any(np.array_equal(result, mirror) for mirror in mirrors)


def test_augment_crop_without_changes_is_the_centre_or_a_mirror(rng):
    image = rng.integers(0, 256, (30, 60, 3), dtype=np.uint8)
    centre = image[5:25, 10:50]
    mirrors = [centre[::y, ::x] for x in (1, -1) for y in (1, -1)]
    for _ in range(10):
        result = transforms.augment_crop(image, (40, 20), rng, 0, 1, 0, 0)
        assert any(np.array_equal(result, mirror) for mirror in mirrors)
