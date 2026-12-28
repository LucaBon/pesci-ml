# pesci

Pesci pesci, pesci in ogni dove.

Riconoscimento della specie dei pesci nelle foto scattate sui pescherecci, nato nel 2016
per una competizione Kaggle. Le classi sono ALB, BET, DOL, LAG, NoF (nessun pesce), OTHER, SHARK e YFT.

Ci sono due classificatori:

- **sequenza completa** (`train`, `predict`): classifica foto nuove, NoF comprese, in quattro passi:
  1. un rilevatore trova il pesce con testa, coda e pinne (impara da tutti i pesci di ogni foto);
  2. il pesce viene ritagliato e raddrizzato, con la testa a destra;
  3. i colori del ritaglio vengono corretti in base alla foto intera;
  4. una rete pre-addestrata su ImageNet riconosce la specie, mentre NoF dipende dal punteggio del rilevatore;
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

`train` usa anche `other_fish.json` e `ignored.csv`: con un proprio file `--annotations` va aggiunto `--main-only`.

## Struttura

| Percorso | Contenuto |
|---|---|
| `pesci/config.py` | Percorsi ed etichette |
| `pesci/annotations.py` | Lettura, controllo, unione e campionamento delle annotazioni |
| `pesci/splits.py` | Divisione delle foto in training e test, per barca |
| `pesci/transforms.py` | Foto passaporto, ritagli, correzione dei colori, specchiature e variazioni casuali |
| `pesci/detector.py` | Rilevatore del pesce |
| `pesci/pipeline.py` | Sequenza completa, dalla foto alla specie |
| `pesci/dataset.py`, `model.py`, `training.py` | Dataset, classificatori e addestramento in PyTorch |
| `annotations/` | Annotazioni; il file di riferimento è `ALL_reviewed.json` ([dettagli](annotations/README.md)) |
| `legacy/` | Codice del 2016 non ancora riscritto |

## Divisione training/test

`annotations/splits.csv` elenca tutte le 3.777 foto e assegna ognuna a una di 4 parti. Le parti non hanno
barche in comune, così il test misura cosa succede su una barca mai vista. Si sceglie la parte di test con
`--test-fold`; per una stima completa si usano tutte e quattro a turno. La parte 0 contiene tutte le classi.

Le barche sono state ricostruite dallo sfondo delle foto (`python -m scripts.build_splits`) e unite a mano:
sono una stima, non un dato della competizione.

## Risultati

Validazione sulle 4 parti, 3.777 foto, sempre su barche non viste in training:

| | Log loss | Accuratezza |
|---|---|---|
| Rete sulla foto intera (versione precedente) | 2,01 | 31,9% |
| Senza guardare la foto (frequenze delle specie / sempre ALB) | 1,77 | 45,5% |
| Sequenza completa, vecchie annotazioni (`ALL_merged.json`) | 1,54 | 50,5% |
| Sequenza completa, annotazioni riviste, un classificatore a 272x136 | 1,55 | 49,5% |
| **Sequenza attuale: specie ricontrollate, media di 3 classificatori a 400x200** | **1,49** | **50,9%** |

Foto riconosciute per specie: NoF 65%, ALB 62%, YFT 60%, DOL 30%, BET 16%, LAG 15%, OTHER 12%, SHARK 0%.

**Le differenze piccole non sono significative.** Riaddestrando solo il classificatore, con gli stessi dati e le stesse
impostazioni, la log loss è cambiata fino a 0,13. Perciò si usa la media di 3 classificatori. Prove a parità di pesci
trovati dal rilevatore, 3 training per riga:

| Classificatore | Log loss dei singoli | Media dei singoli | 3 insieme |
|---|---|---|---|
| Prima del controllo delle specie, 272x136 | 1,55 / 1,50 / 1,51 | 1,52 | 1,48 |
| Specie ricontrollate, 272x136 | 1,49 / 1,56 / 1,49 | 1,52 | 1,47 |
| Specie ricontrollate, 400x200 | 1,43 / 1,56 / 1,49 | 1,50 | 1,45 |

Il controllo delle specie toglie errori visibili ma non cambia il punteggio; il vantaggio dei ritagli più grandi è
piccolo e non dimostrato. La sequenza attuale dà 1,49 e non 1,45 perché usa anche un rilevatore riaddestrato.

`models/pesci.pt` è addestrato su tutte le foto con le annotazioni riviste.

## Modelli addestrati

I file in `models/` passano da [Git LFS](https://git-lfs.com): dopo aver clonato il repository serve una volta
`git lfs install`. Le foto non vanno caricate: alcune portano la scritta "Not to be distributed without permission".

## Limiti attuali

- Quasi tutte le LAG vengono da una sola barca: con `--test-fold 1` il modello ne vede solo 4 in training.
- BET, OTHER e SHARK vengono quasi sempre scambiate per altre specie, soprattutto ALB, anche con ritagli fatti a mano.
- Su barche mai viste il rilevatore trova il pesce in circa tre foto su quattro, e spesso confonde sopra e sotto.
- La calibrazione delle probabilità (`CALIBRATION` in `pesci/pipeline.py`) vale per le impostazioni predefinite:
  se si cambiano rete o epoche va ricalcolata.
