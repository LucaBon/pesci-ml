# pesci

Pesci pesci, pesci in ogni dove.

Riconoscimento della specie dei pesci nelle foto scattate sui pescherecci, nato nel 2016
per una competizione Kaggle. Le classi sono ALB, BET, DOL, LAG, NoF (nessun pesce), OTHER, SHARK e YFT.

Da ogni foto annotata si ricava una "foto passaporto": il pesce ritagliato, orizzontale, con la
testa a destra e la pinna superiore in alto. Una rete convoluzionale ne riconosce la specie.

## Installazione

Serve Python 3.10 o successivo.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

## Foto

Le foto non sono nel repository. Vanno messe in `data/train/`, una cartella per specie
(`data/train/ALB/img_00003.jpg`), oppure altrove indicando il percorso:

```bash
export PESCI_IMAGES_DIR=/percorso/train
```

## Comandi

```bash
python -m pesci check                        # controlla le annotazioni (e le foto, se ci sono)
python -m pesci merge uniche.json            # tiene una sola annotazione per pesce
python -m pesci show ALB/img_00003.jpg       # mostra annotazioni e foto passaporto
python -m pesci sample 0.1 piccolo.json      # estrae il 10% di ogni specie
python -m pesci train --epochs 10            # addestra e stampa la matrice di confusione
```

Tutti accettano `--annotations` e `--images`.

## Struttura

| Percorso | Contenuto |
|---|---|
| `pesci/config.py` | Percorsi ed etichette |
| `pesci/annotations.py` | Lettura, controllo, campionamento e divisione delle annotazioni |
| `pesci/transforms.py` | Foto passaporto, specchiature e variazioni casuali |
| `pesci/dataset.py`, `model.py`, `training.py` | Dataset, rete e addestramento in PyTorch |
| `annotations/` | Annotazioni; il file di riferimento è `ALL_merged.json` ([dettagli](annotations/README.md)) |
| `legacy/` | Codice del 2016 non ancora riscritto |

## Limiti attuali

- La foto passaporto usa le annotazioni manuali: non si può ancora classificare una foto nuova.
- Il modello addestrato non viene salvato.
- Non ci sono annotazioni NoF, quindi quella classe non viene appresa.
- Foto della stessa barca possono stare sia in training sia in test: l'accuratezza può risultare ottimistica.
