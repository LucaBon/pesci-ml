import csv

import numpy as np
import pytest
import torch
from PIL import Image

from pesci import annotations, splits
from pesci.__main__ import main
from pesci.config import CLASSES
from pesci.dataset import CropDataset, PassportDataset
from pesci.detector import fish_points
from pesci.model import FishNet
from pesci.pipeline import CALIBRATION, Pipeline, combine
from pesci.training import class_weights, evaluate, predict, train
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
    history = train(model, PassportDataset(train_items, folder, training=True),
                    epochs=12, batch_size=8, log=lambda _: None)
    probabilities = predict(model, PassportDataset(test_items, folder))
    log_loss, accuracy, confusion = evaluate(probabilities, [i.label for i in test_items])
    assert history[-1] < history[0]
    assert accuracy == 1 and log_loss < 0.5
    assert confusion.sum() == len(test_items)


def test_evaluate():
    probabilities = torch.zeros(2, 8)
    probabilities[0, 0] = 0.5
    probabilities[0, 1] = 0.5 - 1e-3
    probabilities[1, 2] = 1
    log_loss, accuracy, confusion = evaluate(probabilities, [0, 2])
    assert log_loss == pytest.approx(np.log(2) / 2, abs=1e-6)
    assert accuracy == 1 and confusion[0, 0] == confusion[2, 2] == 1


def test_class_weights_favour_rare_classes():
    labels = [0] * 16 + [3] * 4
    weights = class_weights(labels)
    assert weights[3] == pytest.approx(2 * weights[0])
    assert weights[labels].mean() == pytest.approx(1)
    assert weights[1] == 0


@pytest.mark.parametrize("training", (False, True))
def test_crop_dataset(photos, training):
    folder, items = photos
    dataset = CropDataset([items[0].path(folder)], [fish_points(items[0])], size=(64, 32),
                          training=training)
    image, label = dataset[0]
    assert image.shape == (3, 32, 64) and label == -1


def test_combine_keeps_probabilities_and_uses_the_detector_for_nof():
    species = torch.full((2, 8), 1 / 8)
    result = combine([0.9, 0.01], species, CALIBRATION)
    nof = CLASSES.index("NoF")
    assert torch.allclose(result.sum(1), torch.ones(2).double())
    assert result[0, nof] < 0.05 and result[1, nof] > 0.95


def test_saved_pipeline_gives_the_same_probabilities(photos, tmp_path):
    folder, items = photos
    model = Pipeline.create("resnet10t", pretrained=False)
    model.save(tmp_path / "m" / "model.pt")
    loaded = Pipeline.load(tmp_path / "m" / "model.pt")
    paths = [item.path(folder) for item in items[:3]]
    whole = model.predict(paths)
    assert torch.allclose(whole, loaded.predict(paths, group=2), atol=1e-5)
    assert loaded.calibration == CALIBRATION


def test_commands(photos, capsys):
    folder, _ = photos
    options = ["--annotations", str(folder / "a.json"), "--images", str(folder)]
    split = ["--splits", str(folder / "splits.csv")]
    model, output = str(folder / "model.pt"), folder / "out.csv"
    assert main(["check", *options, *split]) == 0
    assert main(["sample", *options, "0.5", str(folder / "half.json")]) == 0
    assert len(annotations.load(folder / "half.json")) == 16
    assert main(["train-passport", *options, *split, "--epochs", "1"]) == 0
    assert main(["train", *options, *split, "--epochs", "1", "--detector-epochs", "1",
                 "--backbone", "resnet10t", "--no-pretrained", "--main-only",
                 "--output", model]) == 0
    assert capsys.readouterr().out.count("Matrice di confusione") == 2

    assert main(["predict", str(folder / "ALB"), str(output), "--model", model]) == 0
    with open(output) as source:
        rows = list(csv.DictReader(source))
    assert list(rows[0]) == ["image", *CLASSES] and len(rows) == 16
    assert all(sum(float(r[c]) for c in CLASSES) == pytest.approx(1, abs=1e-4) for r in rows)

    assert main(["predict", str(folder / "LAG"), str(output), "--model", "manca.pt"]) == 2
    assert main(["train", "--images", str(folder / "manca")]) == 2
