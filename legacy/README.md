# Codice storico (2016)

Esperimenti in Python 2 e TensorFlow precedente alla 1.0, conservati come riferimento.
**Non funzionano** con le versioni attuali e il pacchetto `pesci` non li usa.

| File | Contenuto |
|---|---|
| `cnn_network_fish.py`, `DetectionDatabase_from_json.py` | Prima rete per prevedere le coordinate del pesce |
| `FishDetection.py`, `fishListPrepare.py`, `Fish.py` | Rete per prevedere la fascia orizzontale della testa |
| `Build_Data_Matrix.py` | Export HDF5 di foto e coordinate ridimensionate |
| `Script_iterate_network.py`, `Visualization.py` | Prove su dropout e regolarizzazione, e tabelle dei risultati |

Difetti noti, da non copiare:

- `cnn_network_fish.py` calcola le convoluzioni 3-5 ma le ignora e usa una softmax per prevedere coordinate.
- `fishListPrepare.py` crea copie modificate di ogni foto; `FishDetection.py` può metterle sia in training sia in test.
- `Build_Data_Matrix.py` scambia larghezza e altezza nei rettangoli specchiati e usa etichette numeriche diverse da `pesci/config.py`.

Gli altri script del 2016 sono stati riscritti in `pesci/`; gli originali restano nella storia di git (commit `da65fa7`).
