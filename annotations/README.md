# Annotazioni

Il file usato dal progetto è `ALL_reviewed.json`: la revisione di `ALL_merged.json`, con i riquadri `fish` stretti
attorno al pesce, gli orientamenti sbagliati corretti e la specie del singolo pesce quando non è quella della cartella.
Contiene 5.046 pesci in 3.342 foto. Rispetto all'originale:

- riquadri ristretti: l'area mediana è il 34% di prima;
- 1.740 pesci aggiunti, di cui 433 dubbi: molte foto ne contenevano diversi ma ne era annotato uno solo;
- 5 annotazioni che non erano sul pesce tolte e 18 spostate su quello giusto;
- 83 pesci con pinna superiore e inferiore scambiate, 12 con testa e coda scambiate;
- 14 specie corrette.

I pesci aggiunti hanno solo riquadro, testa e coda, senza pinne. La revisione è stata fatta guardando le foto, non da un
biologo: per i pesci aggiunti la specie è una stima.
Se non era chiara, nelle cartelle ALB, YFT e BET vale quella della cartella (577 pesci); nelle altre vale `UNKNOWN`, perché
lì accanto al pesce principale ci sono spesso tonni. Il classificatore va meglio così che scartando quei 577 pesci. Può mancare ancora qualche
pesce piccolo o molto coperto. I pesci visti in foto della cartella NoF sono segnati come dubbi.

Oltre ai campi originali una voce può avere:

- `"species"`: la specie di quel pesce, oppure `"UNKNOWN"` se non si distingue (serve solo al rilevatore);
- `"uncertain": true`: forse non è un pesce utilizzabile; il rilevatore ignora quella zona e il classificatore la salta.

`ALL_merged.json` contiene le annotazioni originali, una per pesce: 3.311 pesci in 3.306 foto. Si rigenera con

```bash
python -m pesci merge --annotations annotations/ALL_clean_definitive.json annotations/ALL_merged.json
```

`ALL_clean_definitive.json`, da cui deriva, conteneva due annotazioni per 213 foto YFT:

- in 208 foto descrivono lo stesso pesce: resta la seconda, coerente con le altre foto YFT;
- in 5 foto descrivono due pesci diversi: restano entrambe, come voci separate con la stessa foto
  (YFT img_02199, img_02934, img_03136, img_03313, img_04021).

`splits.csv` elenca tutte le foto di training, comprese 465 NoF e 6 senza annotazioni, con barca stimata
e parte (`fold`) per la divisione training/test.

Gli altri file sono versioni precedenti (`ALL.json`, `ALL_clean.json`), le annotazioni dei singoli
autori (`sparse annotations/`) e gli elenchi di errori del 2016 (`badlists/`).

La scelta è stata controllata sulle foto: le 5 foto contengono davvero due pesci, mentre nelle 18
elencate sotto le due annotazioni riguardano lo stesso pesce.

## Da rivedere

- **Pinna superiore e inferiore scambiate** tra i due annotatori. Entrambi indicano le stesse due pinne,
  ma serve qualcuno che conosca i tonni per dire quale sia la dorsale:
  YFT/img_02165.jpg, YFT/img_02262.jpg, YFT/img_02365.jpg, YFT/img_02457.jpg, YFT/img_02652.jpg, YFT/img_02905.jpg, YFT/img_02918.jpg, YFT/img_02919.jpg, YFT/img_02976.jpg, YFT/img_02986.jpg, YFT/img_03101.jpg, YFT/img_03253.jpg, YFT/img_03396.jpg, YFT/img_03607.jpg, YFT/img_03675.jpg, YFT/img_03787.jpg, YFT/img_03911.jpg, YFT/img_04364.jpg.
- **Specie incerta**, da far vedere a un esperto:
  - forse ALB e non BET: BET/img_01943, 03881, 05346, 02168, 03565;
  - forse OTHER e non SHARK: SHARK/img_02271, 04131, 05685, 05942;
  - forse YFT e non ALB: ALB/img_00381, 01374;
  - non è chiaro quale dei pesci sia il BET: BET/img_00435, 02742, 03846, 06636.
- **Nessun pesce visibile** in ALB/img_00568.jpg, che però è nella cartella ALB.
- **Pesci visibili in foto NoF**: per esempio NoF/img_02302, 06266, 01989, 04052, 06478.
- **Manca il riquadro `non_fish`** in YFT/img_03313.jpg: entrambi quelli esistenti coprivano l'altro pesce.
