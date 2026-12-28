"""Comandi: python -m pesci {check,merge,sample,show,train,train-passport,predict}."""
import argparse
import sys
from collections import Counter
from pathlib import Path

from . import annotations, splits
from .config import (ANNOTATIONS_FILE, CLASSES, IGNORED_FILE, IMAGES_DIR, MODEL_FILE,
                     OTHER_FISH_FILE, SPLITS_FILE)


def check(args):
    from PIL import Image

    items = annotations.load(args.annotations)
    use_images = args.images.is_dir()
    if not use_images:
        print(f"Foto non trovate in {args.images}: controllo solo le annotazioni.")
    good, bad = [], 0
    for item in items:
        size, found = None, []
        if use_images:
            try:
                with Image.open(item.path(args.images)) as image:
                    size = image.size
            except OSError:
                found.append("foto mancante o illeggibile")
        found += annotations.problems(item, size)
        if found:
            bad += 1
            print(f"{item.key}: {'; '.join(found)}")
        else:
            good.append(item)

    if use_images:
        for photo in splits.load(args.splits):
            if not (args.images / photo.key).is_file():
                bad += 1
                print(f"{photo.key}: elencata in {args.splits.name} ma mancante")

    species = Counter(item.species for item in items)
    repeated = sum(n > 1 for n in Counter(item.key for item in items).values())
    print(f"\n{len(items)} annotazioni: {len(good)} corrette. Problemi: {bad}")
    print("Per specie: " + ", ".join(f"{name} {species[name]}" for name in CLASSES))
    print(f"Foto annotate più volte: {repeated}")
    if args.output:
        annotations.save(good, args.output)
        print(f"Annotazioni corrette salvate in {args.output}")
    return 1 if bad else 0


def merge(args):
    merged, discarded = annotations.merge(annotations.load(args.annotations))
    annotations.save(merged, args.output)
    print(f"{len(merged)} annotazioni salvate in {args.output}, {len(discarded)} doppie scartate")
    flipped = [kept.key for item, kept in discarded if annotations.fins_flipped(item, kept)]
    if flipped:
        print(f"Da rivedere, pinne scambiate tra i due annotatori ({len(flipped)}): "
              + ", ".join(flipped))


def sample(args):
    chosen = annotations.sample(annotations.load(args.annotations), args.fraction, args.seed)
    annotations.save(chosen, args.output)
    print(f"{len(chosen)} annotazioni salvate in {args.output}")


def show(args):
    from .visualize import show as show_item

    matches = [i for i in annotations.load(args.annotations) if i.key == args.photo]
    if not matches:
        raise ValueError(f"Nessuna annotazione per {args.photo}")
    for item in matches:
        show_item(item, args.images)


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _report(probabilities, labels):
    from .training import evaluate

    log_loss, accuracy, confusion = evaluate(probabilities, labels)
    print(f"\nTest: log loss {log_loss:.3f}, accuratezza {accuracy:.3f}")
    print("Matrice di confusione (righe: specie vera, colonne: prevista)")
    print("       " + "".join(f"{name:>6}" for name in CLASSES) + "  recall")
    for index, (name, row) in enumerate(zip(CLASSES, confusion.tolist())):
        recall = f"{row[index] / sum(row):>8.2f}" if sum(row) else "       -"
        print(f"{name:<7}" + "".join(f"{value:>6}" for value in row) + recall)


def train(args):
    import torch

    from .pipeline import Pipeline

    if not args.images.is_dir():
        raise FileNotFoundError(f"Cartella delle foto non trovata: {args.images}")
    torch.manual_seed(args.seed)
    photos = splits.load(args.splits)
    training, test = (photos, []) if args.all else splits.split(photos, photos, args.test_fold)
    print(f"Training: {len(training)} foto, test: {len(test)}")

    model = Pipeline.create(args.backbone, pretrained=not args.no_pretrained,
                            pretrained_file=args.pretrained_file).to(_device())
    model.fit(training, annotations.load(args.annotations), args.images,
              [] if args.main_only else annotations.load(OTHER_FISH_FILE),
              None if args.main_only else annotations.load_ignored(IGNORED_FILE),
              detector_epochs=args.detector_epochs, epochs=args.epochs, seed=args.seed)
    if args.output:
        model.save(args.output)
        print(f"Modello salvato in {args.output}")
    if test:
        _report(model.predict([args.images / photo.key for photo in test]),
                [photo.label for photo in test])


def train_passport(args):
    import torch

    from .dataset import PassportDataset
    from .model import FishNet
    from .training import predict as probabilities, train as fit

    if not args.images.is_dir():
        raise FileNotFoundError(f"Cartella delle foto non trovata: {args.images}")
    torch.manual_seed(args.seed)
    # Senza le pinne la foto passaporto non si può raddrizzare.
    items = [item for item in annotations.load(args.annotations)
             if any(shape.name == "up_fin" for shape in item.shapes)]
    training, test = splits.split(items, splits.load(args.splits), args.test_fold)
    print(f"Training: {len(training)} pesci, test: {len(test)}")
    model = FishNet().to(_device())
    fit(model, PassportDataset(training, args.images, training=True, seed=args.seed),
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    _report(probabilities(model, PassportDataset(test, args.images)), [i.label for i in test])


def predict(args):
    import csv

    from .pipeline import Pipeline

    paths = sorted(path for path in args.photos.iterdir()
                   if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not paths:
        raise ValueError(f"Nessuna foto in {args.photos}")
    rows = Pipeline.load(args.model).to(_device()).predict(paths).tolist()
    with open(args.output, "w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(("image", *CLASSES))
        for path, row in zip(paths, rows):
            writer.writerow((path.name, *(f"{value:.6f}" for value in row)))
    print(f"{len(paths)} foto classificate in {args.output}")


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--annotations", type=Path, default=ANNOTATIONS_FILE)
    common.add_argument("--images", type=Path, default=IMAGES_DIR,
                        help="cartella con ALB, BET, ... (oppure variabile PESCI_IMAGES_DIR)")
    parser = argparse.ArgumentParser(prog="python -m pesci")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("check", parents=[common], help="controlla le annotazioni")
    command.add_argument("--splits", type=Path, default=SPLITS_FILE)
    command.add_argument("--output", type=Path, help="salva qui solo quelle corrette")
    command.set_defaults(run=check)

    command = commands.add_parser("merge", parents=[common],
                                  help="tiene una sola annotazione per pesce")
    command.add_argument("output", type=Path)
    command.set_defaults(run=merge)

    command = commands.add_parser("sample", parents=[common], help="estrae un sottoinsieme")
    command.add_argument("fraction", type=float)
    command.add_argument("output", type=Path)
    command.add_argument("--seed", type=int, default=0)
    command.set_defaults(run=sample)

    command = commands.add_parser("show", parents=[common], help="mostra una foto annotata")
    command.add_argument("photo", help="per esempio ALB/img_00003.jpg")
    command.set_defaults(run=show)

    training = argparse.ArgumentParser(add_help=False)
    training.add_argument("--splits", type=Path, default=SPLITS_FILE)
    training.add_argument("--test-fold", type=int, default=0, help="parte usata come test (0-3)")
    training.add_argument("--seed", type=int, default=0)

    command = commands.add_parser("train", parents=[common, training],
                                  help="addestra rilevatore e classificatore")
    command.add_argument("--main-only", action="store_true",
                         help="non usa other_fish.json e ignored.csv: serve con annotazioni proprie")
    command.add_argument("--all", action="store_true", help="usa tutte le foto, senza test")
    command.add_argument("--output", type=Path, help="salva qui il modello, es. models/pesci.pt")
    command.add_argument("--detector-epochs", type=int, default=6)
    command.add_argument("--epochs", type=int, default=5, help="epoche del classificatore")
    command.add_argument("--backbone", default="resnet18d", help="nome di una rete timm")
    command.add_argument("--pretrained-file", type=Path, help="pesi ImageNet già scaricati")
    command.add_argument("--no-pretrained", action="store_true", help="parte da pesi casuali")
    command.set_defaults(run=train)

    command = commands.add_parser("train-passport", parents=[common, training],
                                  help="addestra la rete del 2016 sulle foto passaporto")
    command.add_argument("--batch-size", type=int, default=32)
    command.add_argument("--epochs", type=int, default=10)
    command.add_argument("--lr", type=float, default=1e-3)
    command.set_defaults(run=train_passport)

    command = commands.add_parser("predict", help="classifica le foto di una cartella in un CSV")
    command.add_argument("photos", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--model", type=Path, default=MODEL_FILE)
    command.set_defaults(run=predict)

    args = parser.parse_args(argv)
    try:
        return args.run(args) or 0
    except (OSError, ValueError) as error:
        print(f"Errore: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
