# pesci

Pesci pesci, pesci in ogni dove.

Riconoscimento della specie dei pesci nelle foto scattate sui pescherecci, nato nel 2016
per una competizione Kaggle. Le classi sono ALB, BET, DOL, LAG, NoF (nessun pesce), OTHER, SHARK e YFT.

Ci sono due classificatori:

- **foto intera** (`train`, `predict`): una rete pre-addestrata su ImageNet che riconosce tutte le classi, NoF comprese;
- **foto passaporto** (`train-passport`): la rete del 2016, sul pesce ritagliato e raddrizzato con le annotazioni
  manuali. Non può classificare foto nuove, perché mancano le annotazioni.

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
python -m pesci train --test-fold 0          # addestra e valuta sulle barche della parte 0
python -m pesci train --all --output models/pesci.pt   # modello finale, con tutte le foto
python -m pesci predict cartella/ esito.csv  # probabilità di ogni classe, nel formato di Kaggle
```

`python -m pesci COMANDO --help` elenca le opzioni. Il primo `train` scarica i pesi ImageNet da Hugging Face;
senza accesso si può indicare un file già scaricato con `--pretrained-file`.

## Struttura

| Percorso | Contenuto |
|---|---|
| `pesci/config.py` | Percorsi ed etichette |
| `pesci/annotations.py` | Lettura, controllo, unione e campionamento delle annotazioni |
| `pesci/splits.py` | Divisione delle foto in training e test, per barca |
| `pesci/transforms.py` | Foto passaporto, specchiature e variazioni casuali |
| `pesci/dataset.py`, `model.py`, `training.py` | Dataset, rete e addestramento in PyTorch |
| `annotations/` | Annotazioni; il file di riferimento è `ALL_merged.json` ([dettagli](annotations/README.md)) |
| `legacy/` | Codice del 2016 non ancora riscritto |

## Divisione training/test

`annotations/splits.csv` elenca tutte le 3.777 foto e assegna ognuna a una di 4 parti. Le parti non hanno
barche in comune, così il test misura cosa succede su una barca mai vista. Si sceglie la parte di test con
`--test-fold`; per una stima completa si usano tutte e quattro a turno. La parte 0 contiene tutte le classi.

Le barche sono state ricostruite dallo sfondo delle foto (`python -m scripts.build_splits`) e unite a mano:
sono una stima, non un dato della competizione.

## Modelli addestrati

I file in `models/` passano da [Git LFS](https://git-lfs.com): dopo aver clonato il repository serve una volta
`git lfs install`. Le foto non vanno caricate: alcune portano la scritta "Not to be distributed without permission".

## Limiti attuali

- Quasi tutte le LAG vengono da una sola barca: con `--test-fold 1` il modello ne vede solo 4 in training.
