# Annotazioni

| File | Contenuto | Chi lo usa |
|---|---|---|
| `ALL_reviewed.json` | I pesci della specie indicata dall'etichetta: 3.612, in 3.254 foto | rilevatore e classificatore |
| `other_fish.json` | Altri 659 pesci interi: specie diversa, dubbia o non riconoscibile | solo il rilevatore |
| `ignored.csv` | 679 pesci visibili solo in parte: testa e coda, in pixel | rilevatore, come zone né giuste né sbagliate |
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
  Se dorso e ventre non si distinguono, mancano `up_fin` e `low_fin`.
- Le segnalazioni con `"conf": "low"` restano nel registro ma non vengono applicate.

### Specie, riviste alla cieca

Tutti i pesci sono stati poi identificati una seconda volta senza vedere l'etichetta, su ritagli ingranditi dai pixel
originali, e confrontati con l'etichetta della competizione. Fanno eccezione 42 pesci, non ricontrollati. Accordo
sui pesci principali: 97,8% quando i caratteri si vedono bene, 86,7% quando la specie è solo probabile, 62% quando si
va quasi a caso. Gran parte dei disaccordi è tra ALB e BET, spesso indistinguibili in queste foto: da soli non
bastano per dire che l'etichetta è sbagliata.

- **Pesci in più per il classificatore (372)**: altri pesci riconosciuti, senza vedere l'etichetta, proprio come la
  specie dell'etichetta (`species_ok` in `review.json`).
- **Tolti dal classificatore (49)**: la specie visibile non corrisponde (38) o il pesce non è riconoscibile (11). Restano
  per il rilevatore. Motivo e specie apparente sono in `visible_species` e `note`.
- Per esempio in OTHER/img_03395 era annotato un tonno sul tavolo, mentre il pesce dell'etichetta è il wahoo sul ponte.
- I 382 punti in cui il rilevatore vedeva un pesce senza annotazione sono stati riguardati: 8 erano pesci, tutti
  parziali, ora in `ignored.csv`.

### Specie dubbie della prima revisione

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
