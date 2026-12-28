"""Percorsi ed etichette: l'unico posto del progetto in cui sono definiti."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_FILE = ROOT / "annotations" / "ALL_reviewed.json"
OTHER_FISH_FILE = ROOT / "annotations" / "other_fish.json"
IGNORED_FILE = ROOT / "annotations" / "ignored.csv"

MODEL_FILE = ROOT / "models" / "pesci.pt"
SPLITS_FILE = ROOT / "annotations" / "splits.csv"

# Cartella che contiene le sottocartelle ALB, BET, ... con le foto.
IMAGES_DIR = Path(os.environ.get("PESCI_IMAGES_DIR", ROOT / "data" / "train"))

# L'indice nella tupla è l'etichetta numerica usata dai modelli.
CLASSES = ("ALB", "BET", "DOL", "LAG", "NoF", "OTHER", "SHARK", "YFT")
LABELS = {name: index for index, name in enumerate(CLASSES)}

RECT_CLASSES = ("fish", "non_fish")
FINS = ("up_fin", "low_fin")
POINT_CLASSES = ("head", "tail", *FINS)
