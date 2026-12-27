# Annotazioni

| File | Contenuto | Chi lo usa |
|---|---|---|
| `ALL_reviewed.json` | Il pesce principale di ogni foto (3.289 pesci) | rilevatore e classificatore |
| `other_fish.json` | Altri 982 pesci interi, in 740 foto | solo il rilevatore |
| `ignored.csv` | 671 pesci visibili solo in parte: testa e coda, in pixel | rilevatore, come zone né giuste né sbagliate |
| `review.json` | Registro della revisione: cosa è cambiato, dove e perché | `scripts/apply_review.py` |
| `splits.csv` | Tutte le foto di training con barca stimata e parte (`fold`) | divisione training/test |

I primi tre si rigenerano da `ALL_merged.json` con `python -m scripts.apply_review`.
Per correggere un'annotazione si modifica `review.json` e si rilancia il comando.

## Revisione del dicembre 2026

Claude ha riguardato a vista ogni pesce annotato, raddrizzato e ingrandito, e ogni foto intera, NoF comprese.
Le correzioni di testa, coda e lato e i pesci aggiunti sono stati ridisegnati e controllati una seconda volta
(degli squali corretti, uno ogni quattro). Non è il giudizio di un biologo.

- **Punti spostati (297)**: soprattutto teste segnate sull'occhio invece che sulla punta del muso, quasi sempre negli squali.
- **Dorso e ventre scambiati (82)** e **testa e coda scambiate (5)**, più alcune inversioni corrette spostando i punti.
- **Tolte (7)**: 3 univano la testa di un pesce alla coda di un altro, 4 non erano su un pesce riconoscibile.
- **Pesci non annotati**: per il rilevatore contavano come sfondo. Ora sono in `other_fish.json` o in `ignored.csv`.
  Non insegnano la specie, perché può essere diversa dall'etichetta della foto. Se dorso e ventre non si
  distinguono, mancano `up_fin` e `low_fin`.
- Le segnalazioni con `"conf": "low"` restano nel registro ma non vengono applicate.

### Specie dubbie

In queste foto il pesce annotato sembra di una specie diversa dall'etichetta. L'etichetta della competizione non è
stata cambiata, ma il pesce è in `other_fish.json`, così non confonde il classificatore:

- sembra ALB: OTHER/img_00485, 02099, 04880, 05425, 06111, 06149, 06463, 07751 e SHARK/img_06082;
- sembra LAG: OTHER/img_01452;
- sembra YFT: ALB/img_02086;
- non sembra un tonno, forse un pesce spada: ALB/img_00136, 00248, 01363, 07195.

In 31 foto NoF si vede almeno una parte di un pesce: sono in `ignored.csv`. Le più chiare sono
NoF/img_01989, 02302, 02325, 04052, 06266, 06478 e 07847.

## Origine

`ALL_merged.json` contiene 3.311 pesci in 3.306 foto. Si rigenera con

```bash
python -m pesci merge --annotations annotations/ALL_clean_definitive.json annotations/ALL_merged.json
```

`ALL_clean_definitive.json`, da cui deriva, conteneva due annotazioni per 213 foto YFT:

- in 208 foto descrivono lo stesso pesce: resta la seconda, coerente con le altre foto YFT;
- in 5 foto descrivono due pesci diversi: restano entrambe, come voci separate con la stessa foto
  (YFT img_02199, img_02934, img_03136, img_03313, img_04021).

Gli altri file sono versioni precedenti (`ALL.json`, `ALL_clean.json`), le annotazioni dei singoli
autori (`sparse annotations/`) e gli elenchi di errori del 2016 (`badlists/`).

La scelta è stata controllata sulle foto: le 5 foto contengono davvero due pesci, mentre in
altre 18 le due annotazioni riguardano lo stesso pesce con le pinne scambiate: riviste una a una, in 4 il lato è stato corretto.
