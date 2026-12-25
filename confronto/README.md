# Confronto tra annotazioni vecchie e nuove

Validazione sulle 4 parti di `annotations/splits.csv` (3.777 foto): ogni foto è valutata da modelli che non hanno mai
visto la sua barca. Rilevatore e classificatore sono stati addestrati separatamente e poi combinati. Annotazioni:

- **vecchie**: `ALL_merged.json`, un pesce per foto e riquadri larghi;
- **nuove**: `ALL_reviewed.json` del commit 6b4afb7, con i pesci di specie non chiara esclusi dal classificatore;
- **cartella**: come le nuove, ma nelle cartelle ALB, YFT e BET i pesci non chiari prendono la specie della cartella.
  È la versione attuale di `ALL_reviewed.json`.

"Pesci" è quanti pesci per foto si classificano. Log loss: più basso è meglio.

| Classificatore | Rilevatore | Pesci | Log loss | Accuratezza |
|---|---|---|---|---|
| vecchie | vecchie | 1 | 1,459 | 53,4% |
| vecchie | nuove | 1 | 1,460 | 53,7% |
| vecchie | nuove | fino a 3 | 1,445 | 54,0% |
| nuove | vecchie | 1 | 1,499 | 52,4% |
| nuove | nuove | 1 | 1,499 | 50,8% |
| nuove | nuove | fino a 3 | 1,457 | 51,8% |
| **cartella** | **vecchie** | **1** | **1,404** | **56,0%** |
| cartella | nuove | 1 | 1,438 | 54,0% |
| cartella | nuove | fino a 3 | 1,410 | 55,5% |

Foto riconosciute per specie:

| Classificatore | Rilevatore | Pesci | ALB | BET | DOL | LAG | NoF | OTHER | SHARK | YFT |
|---|---|---|---|---|---|---|---|---|---|---|
| vecchie | vecchie | 1 | 67% | 12% | 21% | 30% | 61% | 18% | 2% | 63% |
| vecchie | nuove | 1 | 67% | 10% | 22% | 13% | 66% | 16% | 5% | 64% |
| vecchie | nuove | fino a 3 | 72% | 8% | 26% | 19% | 66% | 10% | 5% | 54% |
| nuove | vecchie | 1 | 60% | 23% | 26% | 48% | 64% | 9% | 0% | 70% |
| nuove | nuove | 1 | 57% | 24% | 21% | 30% | 65% | 11% | 1% | 69% |
| nuove | nuove | fino a 3 | 64% | 19% | 14% | 49% | 64% | 7% | 0% | 61% |
| **cartella** | **vecchie** | **1** | 69% | 14% | 31% | 40% | 61% | 9% | 0% | 71% |
| cartella | nuove | 1 | 66% | 12% | 21% | 18% | 66% | 9% | 1% | 69% |
| cartella | nuove | fino a 3 | 74% | 7% | 15% | 28% | 63% | 6% | 1% | 62% |

Log loss per gruppo di barche:

| Classificatore | Rilevatore | Pesci | fold 0 | fold 1 | fold 2 | fold 3 |
|---|---|---|---|---|---|---|
| vecchie | vecchie | 1 | 1,41 | 1,57 | 1,39 | 1,40 |
| vecchie | nuove | 1 | 1,43 | 1,60 | 1,38 | 1,34 |
| vecchie | nuove | fino a 3 | 1,55 | 1,45 | 1,45 | 1,31 |
| nuove | vecchie | 1 | 1,36 | 1,76 | 1,38 | 1,34 |
| nuove | nuove | 1 | 1,39 | 1,75 | 1,37 | 1,34 |
| nuove | nuove | fino a 3 | 1,45 | 1,56 | 1,44 | 1,30 |
| **cartella** | **vecchie** | **1** | 1,32 | 1,51 | 1,41 | 1,30 |
| cartella | nuove | 1 | 1,41 | 1,57 | 1,37 | 1,31 |
| cartella | nuove | fino a 3 | 1,50 | 1,44 | 1,43 | 1,23 |

Rilevatore, misurato sulle annotazioni nuove:

| Addestrato con | Primo punto su un pesce vero | Testa e coda entro un quarto della lunghezza | Foto con/senza pesci (AUC) |
|---|---|---|---|
| vecchie | 83,5% | 63,4% | 0,907 |
| nuove | 83,2% | 62,5% | 0,928 |

## Cautele

- Ogni modello è stato addestrato una volta sola: differenze di pochi centesimi possono essere dovute al caso.
- La versione migliore è stata scelta sulle stesse foto su cui è misurata, quindi il guadagno reale può essere minore.
- `python -m pesci train` usa le annotazioni attuali per entrambi i modelli e un pesce per foto: corrisponde a
  cartella / nuove / 1, non alla riga migliore.

## File

- `previsioni.csv`: probabilità di ogni classe per ogni foto e versione (classificatore/rilevatore/pesci).
- `../models/migliore_foldN.pt`: la versione migliore, completa; si carica con `Pipeline.load`. Il modello `foldN` non ha
  visto le barche della parte N. Per foto nuove si può fare la media dei quattro.
- `../models/confronto/`: solo i pesi degli altri modelli del confronto.
