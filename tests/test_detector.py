import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from pesci import transforms
from pesci.detector import (
    FISH, NO_FISH, UNCERTAIN, FishDataset, FishDetector, detect, detection_loss, train_detector)

POINTS = np.array([(70, 40), (30, 40), (50, 30), (50, 50)], dtype=np.float32)


def test_augmented_points_follow_the_photo():
    rng = np.random.default_rng(0)
    for _ in range(20):
        image = np.zeros((80, 100, 3), np.uint8)
        image[38:43, 58:63] = 255
        result, points = transforms.augment_photo(
            image, rng, max_degrees=25, points=np.array([[60.5, 40.5]]))
        rows, columns = np.nonzero(result.max(2) > 100)
        assert points[0] == pytest.approx((columns.mean() + 0.5, rows.mean() + 0.5), abs=1)


@pytest.mark.parametrize("mirrored", (False, True))
def test_fish_crop_puts_head_right_and_upper_fin_on_top(mirrored):
    image = np.zeros((200, 200, 3), np.uint8)
    # Pesce verticale, testa in alto: rosso sulla testa, verde sulla pinna superiore.
    points = np.array([(100, 50), (100, 150), (80, 100), (120, 100)], float)
    if mirrored:
        points[2:] = points[[3, 2]]
    for (x, y), color in zip(points[[0, 2]].astype(int), ((255, 0, 0), (0, 255, 0))):
        image[y - 4:y + 4, x - 4:x + 4] = color
    crop = transforms.fish_crop(image, points, (120, 60))
    red, green = (np.argwhere(crop[..., c] > 128).mean(0) for c in (0, 1))
    assert red == pytest.approx((30, 110), abs=1.5)
    assert green == pytest.approx((10, 60), abs=1.5)


def test_normalize_colors_removes_a_colour_cast():
    photo = np.random.default_rng(0).integers(60, 200, (50, 50, 3)).astype(np.uint8)
    green = (photo * np.array([0.5, 1, 0.5])).astype(np.uint8)
    means = transforms.normalize_colors(green).mean((0, 1))
    assert means == pytest.approx([118] * 3, abs=1)


def right_answer(*fishes):
    """Uscita perfetta della rete per i pesci indicati, su una foto 200 x 160."""
    scores, offsets = torch.full((1, 20, 25), -8.0), torch.zeros(1, 8, 20, 25)
    grid = torch.stack(torch.meshgrid(torch.arange(20), torch.arange(25), indexing="ij")[::-1])
    cells = (grid + 0.5) * 8
    distances = torch.stack([(cells - f[:2].mean(0)[:, None, None]).norm(dim=0) for f in fishes])
    scores[0, distances.amin(0) < 4.6] = 8.0
    chosen = torch.stack(fishes)[distances.argmin(0)].permute(2, 3, 0, 1)
    offsets[0] = ((chosen - cells[None]) / 8).flatten(0, 1)
    return scores, offsets


def test_loss_is_low_only_for_the_right_answer():
    points = torch.tensor(POINTS) * 2
    nothing = torch.full((1, 20, 25), -8.0), torch.zeros(1, 8, 20, 25)
    assert detection_loss(*nothing, points[None, None], torch.tensor([[NO_FISH]])) < 0.01
    missed = detection_loss(*nothing, points[None, None], torch.tensor([[FISH]]))
    assert detection_loss(*right_answer(points), points[None, None], torch.tensor([[FISH]])) < 0.1 < missed


def test_loss_with_more_fish_unknown_fins_and_uncertain_ones():
    first = torch.tensor(POINTS)
    second = first + torch.tensor([90.0, 60.0])
    second[2:] = torch.nan
    pair = torch.stack((first, second))[None]
    seen = right_answer(first, second.nan_to_num(0))
    assert detection_loss(*seen, pair, torch.tensor([[FISH, FISH]])) < 0.1
    # Un pesce vero non annotato viene punito come errore; se è segnato come incerto, no.
    assert detection_loss(*seen, pair, torch.tensor([[FISH, NO_FISH]])) > 5
    assert detection_loss(*seen, pair, torch.tensor([[FISH, UNCERTAIN]])) < 0.1


def test_loss_gradient_is_finite_with_unknown_fins():
    points = torch.tensor(POINTS)[None, None].clone()
    points[..., 2:, :] = torch.nan
    scores, offsets = torch.zeros(1, 20, 25, requires_grad=True), torch.zeros(1, 8, 20, 25, requires_grad=True)
    detection_loss(scores, offsets, points, torch.tensor([[FISH]])).backward()
    assert scores.grad.isfinite().all() and offsets.grad.isfinite().all()


def test_detect_separates_two_fish_in_the_same_photo(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (400, 320)).save(path)  # il doppio della dimensione di lavoro
    first = torch.tensor(POINTS)
    second = first + torch.tensor([90.0, 60.0])

    class Perfect(torch.nn.Conv2d):
        def forward(self, images):
            return right_answer(first, second)

    scores, points = detect(Perfect(1, 1, 1), FishDataset([path], size=(200, 160)), most=3)
    assert (scores[0] > 0.9).tolist()[:2] == [True, True] and scores[0, 2] < 0.01
    found = sorted(points[0, :2].tolist())
    assert np.allclose(found, np.stack((first, second)) * 2, atol=0.01)


def test_detector_finds_a_simple_fish(tmp_path):
    torch.manual_seed(0)
    rng, paths, points = np.random.default_rng(0), [], []
    for i in range(24):
        image = Image.new("RGB", (256, 128), (20, 30, 40))
        found = None
        if i % 4:
            x, y = int(rng.integers(70, 186)), int(rng.integers(40, 88))
            found = np.array([(x + 35, y), (x - 35, y), (x, y - 14), (x, y + 14)], np.float32)
            draw = ImageDraw.Draw(image)
            draw.ellipse((x - 35, y - 14, x + 35, y + 14), fill=(200, 200, 200))
            draw.ellipse((x + 15, y - 12, x + 35, y + 12), fill=(250, 60, 60))
        path = tmp_path / f"{i}.png"
        image.save(path)
        paths.append(path)
        points.append(found)
    model = FishDetector("resnet10t", size=(128, 64), pretrained=False)
    history = train_detector(model, FishDataset(paths, points, (128, 64), training=True),
                             epochs=25, batch_size=8, lr=3e-3, log=lambda _: None)
    assert history[-1] < history[0] / 3
    scores, found = detect(model, FishDataset(paths, size=(128, 64)))
    fish = np.array([p is not None for p in points])
    scores, found = scores[:, 0], found[:, 0]
    assert scores[fish].min() > scores[~fish].max()
    errors = [np.linalg.norm(a[:2].mean(0) - b[:2].mean(0)) for a, b in zip(found, points) if b is not None]
    assert np.median(errors) < 15
