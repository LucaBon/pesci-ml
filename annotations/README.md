# Annotazioni

Il file usato dal progetto è `ALL_merged.json`: 3.311 pesci in 3.306 foto. Si rigenera con

```bash
python -m pesci merge --annotations annotations/ALL_clean_definitive.json annotations/ALL_merged.json
```

`ALL_clean_definitive.json`, da cui deriva, conteneva due annotazioni per 213 foto YFT:

- in 208 foto descrivono lo stesso pesce: resta la seconda, coerente con le altre foto YFT;
- in 5 foto descrivono due pesci diversi: restano entrambe, come voci separate con la stessa foto
  (YFT img_02199, img_02934, img_03136, img_03313, img_04021).

Gli altri file sono versioni precedenti (`ALL.json`, `ALL_clean.json`), le annotazioni dei singoli
autori (`sparse annotations/`) e gli elenchi di errori del 2016 (`badlists/`).

## Da rivedere guardando le foto

- **Pinna superiore e inferiore scambiate** tra i due annotatori, quindi una delle due versioni è sbagliata:
  YFT/img_02165.jpg, YFT/img_02262.jpg, YFT/img_02365.jpg, YFT/img_02457.jpg, YFT/img_02652.jpg, YFT/img_02905.jpg, YFT/img_02918.jpg, YFT/img_02919.jpg, YFT/img_02976.jpg, YFT/img_02986.jpg, YFT/img_03101.jpg, YFT/img_03253.jpg, YFT/img_03396.jpg, YFT/img_03607.jpg, YFT/img_03675.jpg, YFT/img_03787.jpg, YFT/img_03911.jpg, YFT/img_04364.jpg.
- **Manca il riquadro `non_fish`** in YFT/img_03313.jpg: entrambi quelli esistenti coprivano l'altro pesce.
