"""Addestramento e valutazione dei classificatori."""
from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import CLASSES


def fast_bfloat16(device):
    """Vero se il dispositivo calcola in bfloat16 più in fretta che in float32."""
    if device.type == "cuda":
        return torch.cuda.is_bf16_supported()
    return getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()


@torch.no_grad()
def predict(model, dataset, batch_size=64):
    """Probabilità delle classi, una riga per elemento del dataset."""
    device = next(model.parameters()).device
    model.eval()
    return torch.cat([model(images.to(device)).softmax(1).cpu()
                      for images, _ in DataLoader(dataset, batch_size=batch_size)])


def evaluate(probabilities, labels):
    """Restituisce (log loss, accuratezza, matrice di confusione vera x prevista)."""
    labels = torch.as_tensor(labels)
    if len(labels) == 0:
        raise ValueError("Nessun elemento da valutare")
    chosen = probabilities[torch.arange(len(labels)), labels]
    confusion = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    for truth, predicted in zip(labels, probabilities.argmax(1)):
        confusion[truth, predicted] += 1
    # Stesso limite usato da Kaggle: una previsione sbagliata e certa non vale infinito.
    log_loss = -chosen.clamp(1e-15, 1 - 1e-15).double().log().mean().item()
    return log_loss, confusion.trace().item() / len(labels), confusion


def class_weights(labels):
    """Peso maggiore alle specie rare: inverso della radice della frequenza, media 1 sulle foto."""
    counts = Counter(labels)
    weights = torch.tensor([counts[i] ** -0.5 if counts[i] else 0.0 for i in range(len(CLASSES))])
    return weights * len(labels) / sum(weights[label] for label in labels)


def train(model, dataset, epochs=10, batch_size=32, lr=1e-3, weight_decay=1e-4,
          weights=None, label_smoothing=0.0, log=print):
    """Addestra il modello e restituisce la loss media di ogni epoca."""
    if len(dataset) < 2:
        raise ValueError("Servono almeno 2 foto di training")
    device = next(model.parameters()).device
    # La batch norm non accetta un ultimo batch con una sola foto.
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        drop_last=len(dataset) % batch_size == 1)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=epochs * len(loader))
    autocast = fast_bfloat16(device)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, labels in loader:
            with torch.autocast(device.type, torch.bfloat16, enabled=autocast):
                scores = model(images.to(device))
            loss = criterion(scores.float(), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(labels)
            seen += len(labels)
        history.append(total / seen)
        log(f"Epoca {epoch:>3}  loss training {history[-1]:.4f}")
    return history
