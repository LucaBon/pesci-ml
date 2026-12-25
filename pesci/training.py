"""Addestramento e valutazione del classificatore."""
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import CLASSES


@torch.no_grad()
def evaluate(model, dataset, batch_size=64):
    """Restituisce (loss media, accuratezza, matrice di confusione vera x prevista)."""
    if len(dataset) == 0:
        raise ValueError("Dataset di valutazione vuoto")
    device = next(model.parameters()).device
    model.eval()
    confusion = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    total_loss = 0.0
    for images, labels in DataLoader(dataset, batch_size=batch_size):
        scores = model(images.to(device)).cpu()
        total_loss += nn.functional.cross_entropy(scores, labels, reduction="sum").item()
        for truth, predicted in zip(labels, scores.argmax(1)):
            confusion[truth, predicted] += 1
    return total_loss / len(dataset), confusion.trace().item() / len(dataset), confusion


def train(model, train_set, test_set, epochs=10, batch_size=32, lr=1e-3,
          weight_decay=1e-4, log=print):
    """Addestra il modello e restituisce la storia, un dizionario per epoca."""
    if len(train_set) < 2:
        raise ValueError("Servono almeno 2 foto di training")
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # La batch norm non accetta un ultimo batch con una sola foto.
    drop_last = len(train_set) % batch_size == 1
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=drop_last)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, labels in loader:
            loss = nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
            seen += len(labels)
        test_loss, accuracy, _ = evaluate(model, test_set, batch_size)
        history.append({"epoch": epoch, "train_loss": total / seen,
                        "test_loss": test_loss, "test_accuracy": accuracy})
        log(f"Epoca {epoch:>3}  loss training {total / seen:.4f}  "
            f"loss test {test_loss:.4f}  accuratezza test {accuracy:.3f}")
    return history
