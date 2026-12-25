"""Comandi: python -m pesci {check,merge,sample,show,train}."""
import argparse
import sys
from collections import Counter
from pathlib import Path

from . import annotations, splits
from .config import ANNOTATIONS_FILE, CLASSES, IMAGES_DIR, SPLITS_FILE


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


def train(args):
    import torch

    from .dataset import PassportDataset
    from .model import FishNet
    from .training import evaluate, train as fit

    if not args.images.is_dir():
        raise FileNotFoundError(f"Cartella delle foto non trovata: {args.images}")
    torch.manual_seed(args.seed)
    train_items, test_items = splits.split(
        annotations.load(args.annotations), splits.load(args.splits), args.test_fold)
    train_set = PassportDataset(train_items, args.images, training=True, seed=args.seed)
    test_set = PassportDataset(test_items, args.images)
    print(f"Training: {len(train_set)} pesci, test: {len(test_set)} (parte {args.test_fold})")
    model = FishNet().to("cuda" if torch.cuda.is_available() else "cpu")
    fit(model, train_set, test_set, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    print("\nMatrice di confusione (righe: specie vera, colonne: prevista)")
    print("       " + "".join(f"{name:>6}" for name in CLASSES))
    for name, row in zip(CLASSES, evaluate(model, test_set)[2].tolist()):
        print(f"{name:<7}" + "".join(f"{value:>6}" for value in row))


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

    command = commands.add_parser("train", parents=[common], help="addestra il classificatore")
    command.add_argument("--splits", type=Path, default=SPLITS_FILE)
    command.add_argument("--test-fold", type=int, default=0, help="parte usata come test (0-3)")
    command.add_argument("--epochs", type=int, default=10)
    command.add_argument("--batch-size", type=int, default=32)
    command.add_argument("--lr", type=float, default=1e-3)
    command.add_argument("--seed", type=int, default=0)
    command.set_defaults(run=train)

    args = parser.parse_args(argv)
    try:
        return args.run(args) or 0
    except (OSError, ValueError) as error:
        print(f"Errore: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
