"""Dalla foto alla specie: trova il pesce, lo raddrizza, ne corregge i colori e lo classifica."""
import torch
from torch import nn

from .config import CLASSES, LABELS
from .dataset import CropDataset
from .detector import FishDataset, FishDetector, detect, fish_points, train_detector
from .model import CropNet
from .training import class_weights, predict, train

NOF = LABELS["NoF"]

# Trasformano i punteggi in probabilità (vedi combine). Sono la media dei valori stimati nella
# validazione incrociata, su barche che i modelli non avevano visto: sulle foto di training
# i punteggi sono troppo ottimisti per poterli ricalcolare.
CALIBRATION = (-3.20, -2.01, 0.779)


def combine(fish_scores, species, calibration=CALIBRATION):
    """Unisce il punteggio del rilevatore (N) e le probabilità delle specie (N x classi)."""
    bias, slope, power = calibration
    score = torch.as_tensor(fish_scores).double().clamp(1e-6, 1 - 1e-6)
    no_fish = torch.sigmoid(bias + slope * torch.logit(score))
    result = species.double().clamp(min=1e-9) ** power
    result[:, NOF] = 0  # il classificatore vede solo pesci: NoF lo decide il rilevatore
    result *= ((1 - no_fish) / result.sum(1))[:, None]
    result[:, NOF] = no_fish
    return result


class Pipeline(nn.Module):
    """Un rilevatore e più classificatori uguali, addestrati con casualità diversa.

    Un solo classificatore cambia molto da un training all'altro: la media è più stabile e precisa.
    """

    def __init__(self, detector, classifiers, calibration=CALIBRATION):
        super().__init__()
        self.detector = detector
        self.classifiers = nn.ModuleList(classifiers)
        self.calibration = tuple(calibration)

    @classmethod
    def create(cls, backbone="resnet18d", pretrained=True, pretrained_file=None, classifiers=3):
        options = {"pretrained": pretrained, "pretrained_file": pretrained_file}
        return cls(FishDetector(backbone, **options),
                   [CropNet(backbone, **options) for _ in range(classifiers)])

    def fit(self, photos, items, images_dir, other=(), ignored=None, detector_epochs=6, epochs=5, seed=0,
            log=print):
        """Addestra tutti i modelli sulle foto indicate; items sono le annotazioni di tutte le foto.

        other contiene gli altri pesci delle stesse foto: li usa solo il rilevatore, perché la loro
        specie può essere diversa dall'etichetta della foto. ignored contiene i pesci visibili
        solo in parte (vedi annotations.load_ignored).
        """
        ignored = ignored or {}
        keys = {photo.key for photo in photos}
        items = [item for item in items if item.key in keys]
        points = {}
        for item in [*items, *(item for item in other if item.key in keys)]:
            points.setdefault(item.key, []).append(fish_points(item))
        # Una foto con un pesce non annotato insegnerebbe al rilevatore che lì non c'è nulla.
        usable = [p for p in photos if p.label == NOF or p.key in points]
        train_detector(self.detector, FishDataset(
            [images_dir / p.key for p in usable], [points.get(p.key, []) for p in usable],
            [ignored.get(p.key, []) for p in usable], self.detector.settings["size"], training=True, seed=seed), epochs=detector_epochs, log=log)

        labels = [item.label for item in items]
        crops = CropDataset([item.path(images_dir) for item in items], map(fish_points, items),
                            labels, self.classifiers[0].settings["size"], training=True, seed=seed)
        for classifier in self.classifiers:
            train(classifier, crops, epochs=epochs, lr=5e-4, weight_decay=0.02,
                  weights=class_weights(labels), label_smoothing=0.1, log=log)

    def species(self, crops):
        """Media dei classificatori sui ritagli.

        Il rilevatore confonde spesso sopra e sotto: si classificano entrambi i versi.
        """
        return torch.stack([predict(classifier, version) for classifier in self.classifiers
                            for version in (crops, _UpsideDown(crops))]).mean(0)

    def predict(self, paths, group=256):
        """Probabilità delle classi, una riga per foto. Lavora a gruppi per non riempire la memoria."""
        paths, rows = list(paths), []
        for start in range(0, len(paths), group):
            chosen = paths[start:start + group]
            scores, points = detect(
                self.detector, FishDataset(chosen, size=self.detector.settings["size"]))
            crops = CropDataset(chosen, points, size=self.classifiers[0].settings["size"])
            rows.append(combine(scores, self.species(crops), self.calibration))
        return torch.cat(rows)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"classes": list(CLASSES), "calibration": self.calibration,
                    "detector": self.detector.settings, "classifiers": [c.settings for c in self.classifiers],
                    "weights": self.state_dict()}, path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["classes"] != list(CLASSES):
            raise ValueError(f"{path}: il modello usa classi diverse da quelle attuali")
        model = cls(FishDetector(**data["detector"], pretrained=False),
                    [CropNet(**options, pretrained=False) for options in data["classifiers"]],
                    data["calibration"])
        model.load_state_dict(data["weights"])
        return model.eval()


class _UpsideDown(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image.flip(1), label
