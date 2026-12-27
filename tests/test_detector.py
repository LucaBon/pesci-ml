import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from pesci import transforms
from pesci.detector import (EMPTY, FISH, IGNORED, FishDataset, FishDetector, detect,
                            detection_loss, train_detector)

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


def perfect_output(fishes):
    """Punteggi e punti che descrivono esattamente i pesci indicati, su una foto 200 x 160."""
    scores, offsets = torch.full((1, 20, 25), -8.0), torch.zeros(1, 8, 20, 25)
    grid = torch.stack(torch.meshgrid(torch.arange(20), torch.arange(25), indexing="ij")[::-1])
    cells = (grid + 0.5) * 8
    for fish in torch.tensor(np.array(fishes), dtype=torch.float32):
        near = (cells - fish[:2].mean(0)[:, None, None]).norm(dim=0) < 8
        scores[0, near] = 8.0
        offsets[0, :, near] = ((fish[:, :, None, None] - cells[None]) / 8).flatten(0, 1)[:, near]
    return scores, offsets


def test_loss_is_low_only_for_the_right_answer():
    first, second = POINTS * 2 - 20, POINTS * 2 + (40, 60)
    points = torch.tensor(np.array([[first, second]]), dtype=torch.float32)
    both, one, none = (torch.tensor([kind]) for kind in ([FISH, FISH], [FISH, EMPTY], [EMPTY, EMPTY]))
    nothing = torch.full((1, 20, 25), -8.0), torch.zeros(1, 8, 20, 25)
    assert detection_loss(*nothing, points, none) < 0.01
    assert detection_loss(*perfect_output([first]), points, one) < 0.1
    assert detection_loss(*perfect_output([first, second]), points, both) < 0.1
    assert detection_loss(*nothing, points, one) > 0.1
    assert detection_loss(*perfect_output([first]), points, both) > 0.1
    assert detection_loss(*perfect_output([first, second]), points, one) > 0.1


def test_partly_visible_fish_neither_help_nor_hurt():
    points = torch.tensor(POINTS)[None, None] * 2
    nothing = torch.full((1, 20, 25), -8.0), torch.zeros(1, 8, 20, 25)
    for outputs in (nothing, perfect_output([POINTS * 2])):
        assert detection_loss(*outputs, points, torch.tensor([[IGNORED]])) < 0.01


def test_unknown_fins_are_not_trained():
    points = torch.tensor(POINTS)[None, None] * 2
    outputs = [value.requires_grad_() for value in perfect_output([POINTS * 2])]
    points[:, :, 2:] = torch.nan
    loss = detection_loss(*outputs, points, torch.tensor([[FISH]]))
    loss.backward()
    assert loss < 0.1 and outputs[1].grad.isfinite().all()


def test_dataset_scales_every_fish(tmp_path):
    Image.new("RGB", (200, 100)).save(tmp_path / "a.png")
    dataset = FishDataset([tmp_path / "a.png"] * 2, [[POINTS, POINTS + 10], []],
                          [[POINTS[:2]], []], size=(100, 50))
    _, points, kind = dataset[0]
    assert kind.tolist() == [FISH, FISH, IGNORED]
    assert points[1].numpy() == pytest.approx((POINTS + 10) / 2)
    assert points[2, :2].numpy() == pytest.approx(POINTS[:2] / 2)
    assert dataset[1][2].tolist() == [EMPTY] * 3


def test_detector_finds_a_simple_fish(tmp_path):
    torch.manual_seed(0)
    rng, paths, points = np.random.default_rng(0), [], []
    for i in range(24):
        image = Image.new("RGB", (256, 128), (20, 30, 40))
        found = []
        if i % 4:
            x, y = int(rng.integers(70, 186)), int(rng.integers(40, 88))
            found = [np.array([(x + 35, y), (x - 35, y), (x, y - 14), (x, y + 14)], np.float32)]
            draw = ImageDraw.Draw(image)
            draw.ellipse((x - 35, y - 14, x + 35, y + 14), fill=(200, 200, 200))
            draw.ellipse((x + 15, y - 12, x + 35, y + 12), fill=(250, 60, 60))
        path = tmp_path / f"{i}.png"
        image.save(path)
        paths.append(path)
        points.append(found)
    model = FishDetector("resnet10t", size=(128, 64), pretrained=False)
    history = train_detector(model, FishDataset(paths, points, size=(128, 64), training=True),
                             epochs=25, batch_size=8, lr=3e-3, log=lambda _: None)
    assert history[-1] < history[0] / 3
    scores, found = detect(model, FishDataset(paths, size=(128, 64)))
    fish = np.array([len(p) > 0 for p in points])
    assert scores[fish].min() > scores[~fish].max()
    errors = [np.linalg.norm(a[:2].mean(0) - b[0][:2].mean(0))
              for a, b in zip(found, points) if b]
    assert np.median(errors) < 15
