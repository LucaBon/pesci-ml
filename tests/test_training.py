import numpy as np
import pytest
import torch
from PIL import Image

from pesci import annotations, splits
from pesci.__main__ import main
from pesci.dataset import PassportDataset
from pesci.model import FishNet
from pesci.training import evaluate, train
from test_annotations import make

COLORS = {"ALB": (200, 40, 40), "LAG": (40, 40, 200)}


@pytest.fixture
def photos(tmp_path):
    """Foto finte in cui il colore del pesce indica la specie."""
    rng, items = np.random.default_rng(0), []
    for species, color in COLORS.items():
        (tmp_path / species).mkdir()
        for i in range(16):
            image = rng.integers(0, 50, (80, 100, 3), dtype=np.uint8)
            item = make(species, f"img_{i}.png")
            item.get("fish").crop(image)[:] += np.array(color, np.uint8)
            Image.fromarray(image).save(item.path(tmp_path))
            items.append(item)
    annotations.save(items, tmp_path / "a.json")
    rows = [f"{item.key},A{i % 4},{i % 4}" for i, item in enumerate(items)]
    (tmp_path / "splits.csv").write_text("\n".join(["photo,boat,fold", *rows]))
    return tmp_path, items


def test_dataset(photos):
    folder, items = photos
    image, label = PassportDataset(items, folder)[31]
    assert image.shape == (3, 96, 96) and 0 <= image.min() and image.max() <= 1
    assert label == 3


def test_model_shape_and_repeatable_evaluation():
    model = FishNet().eval()
    images = torch.rand(4, 3, 96, 96)
    scores = model(images)
    assert scores.shape == (4, 8)
    # Senza dropout, e con batch norm indipendente dalle altre foto del gruppo.
    assert torch.allclose(scores[:1], model(images[:1]), atol=1e-5)


def test_training_learns_to_separate_two_species(photos):
    folder, items = photos
    torch.manual_seed(0)
    train_items, test_items = splits.split(items, splits.load(folder / "splits.csv"), 0)
    model = FishNet()
    test_set = PassportDataset(test_items, folder)
    history = train(model, PassportDataset(train_items, folder, training=True), test_set,
                    epochs=12, batch_size=8, log=lambda _: None)
    _, accuracy, confusion = evaluate(model, test_set)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert accuracy == 1
    assert confusion.sum() == len(test_items)


def test_commands(photos, capsys):
    folder, _ = photos
    options = ["--annotations", str(folder / "a.json"), "--images", str(folder)]
    split = ["--splits", str(folder / "splits.csv")]
    assert main(["check", *options, *split]) == 0
    assert main(["sample", *options, "0.5", str(folder / "half.json")]) == 0
    assert len(annotations.load(folder / "half.json")) == 16
    assert main(["train", *options, *split, "--epochs", "1"]) == 0
    assert "Matrice di confusione" in capsys.readouterr().out
    assert main(["train", "--images", str(folder / "manca")]) == 2
