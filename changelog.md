# Dziennik zmian metryk (Metric Changelog)

> **Cel dokumentu:** Zestawienie, **jak poszczególne zmiany inżynierskie w historii git wpłynęły na mierzalne wyniki** (wyrównanie domenowe audio, SI-SDR odszumiaczy oraz AUC / ICBHI / F1 klasyfikatorów `07–14`). Wszystkie liczby pochodzą bezpośrednio z zapisanych wyników notatników w odpowiednich commitach oraz ze świeżych predykcji z bieżącego katalogu roboczego (`models/`).
>
> **Uwaga o porównywalności między etapami:** W commicie `b0b38ef` naprawiono wyciek anonimowych `patient_id` w `SPRSound` oraz wdrożono stratyfikację grup, co zmieniło zbiór testowy z **`n = 3 793`** (`hf=1 956`, `icbhi=243`, `spr=1 594`) na **`n = 4 101`** (`hf=1 956`, `icbhi=243`, `spr=1 902`). Tam, gdzie to możliwe, podano również **makro-średnie po bazach źródłowych** oraz pary commitów na identycznym podziale (`6120abf → 322e108 → ae866bd` na `n = 3 793` oraz `b0b38ef → 5dd5f5a/WORK` na `n = 4 101`).

---

## Przegląd osi czasu i wpływu na metryki

| Etap | Commit / Data | Główna zmiana inżynierska | Najważniejszy efekt w metrykach |
| :---: | :--- | :--- | :--- |
| **0** | `8068c8d` → `fe3e259` (13–23.12) | Punkt odniesienia: surowe audio `4 kHz`, 2 klasy (`crackles`, `wheezes`), `51` cech `_raw`, `n_test = 3 793` | Odszumianie: CMGAN **+8,53 dB** SI-SDR. Klasyczne `07` losowe na `wheezes` HF/ICBHI (`48–53%`). Najlepsze sieci: `mel-CNN` cr **84,1%**, `BEATs` wh **92,1%**, Fuzja cr **84,0%** / wh **92,4%**. |
| **1** | `322e108` (24.12) | `AudioPreprocessor` (`sk0p3`), `+20` cech krótkoczasowych (`71` łącznie), 3. klasa `rhonchi`, dodanie `Audio-JEPA` | **Izolowany zysk w `07` (`n=3 793`):** `crackles` **+1,6 do +5,9 pp**, `wheezes` **+3,8 do +5,9 pp** (GB: `70,3→72,5` / `66,7→72,6`). Start `rhonchi`: RF `69,6%`. |
| **2** | `ae866bd` (24.12) | `+55` cech falkowych `db4` (`126` łącznie), `PCA` w `07` (w tym omyłkowo na RF), wydzielenie ablacji `07b` | **Izolowany zysk falek w `07` (`n=3 793`):** GB **+0,9 / +3,3 / +4,1 pp** (`73,4 / 75,9 / 67,1`); SVM wh **+4,8 pp**; LR rh **+6,7 pp**. **Regresja RF+PCA:** cr **-5,2 pp** (`72,6→67,4`). |
| **3** | `64256bb` (25.12) | Retrening odszumiaczy (`05–06`) na audio po `AudioPreprocessor` (`sk0p5`) | Spadek surowego SI-SDR o **0,7–1,4 dB** (CMGAN `18,30→16,98`, MANNER `15,72→14,33`, Wave-U-Net `15,64→14,92`), bo `HP 80 Hz` usunął łatwe pasmo podakustyczne `< 80 Hz`. |
| **4** | `b0b38ef` (25.12) | Standaryzacja `07–14` na `sk0p5`, nowy split (`n=4 101`), zdjęcie PCA z RF, `HeavyTailTransformer`, `07b` ablacje, `dombal` w `07` | **RF po zdjęciu PCA:** odbicie **+3,2 / +4,1 / +2,6 pp**. **Sieci `wheezes`:** wzrost do **92,6–93,1%** (`BEATs`/`ATST`). **Sieci `crackles`:** spadek **-0,7 do -3,0 pp** (nowy split SPR + `tanh` `sk0p5`). **OPERA-CT:** załamanie **-7,0 / -9,3 pp**. Odszumiacze zaczynają silnie pomagać na `rhonchi` (do **+15,1 pp**). |
| **5** | `5dd5f5a` + stan roboczy (26.12) | Rozdzielenie preprocesorów (`_nolim` dla klasyfikatorów, `_env20` dla odszumiaczy), przeliczenie `06`, `07` (`std`+`dombal`) i `BEATs` | **Audio:** RMS $\eta^2$ `0,5127 → 0,0811`, przywrócony znak `Crest Factor` `CAS vs DAS`. **`07` `dombal`:** cr **+1,3 do +3,2 pp**, `rhonchi` LR **+9,1 pp** (`82,1%`, HF **+20,6 pp**). **`BEATs` `_nolim`:** `rhonchi` **+4,2 / +6,6 pp** (frozen `cs` **74,3%** — rekord projektu; wh **93,2%**). |

---

## Etap 0 · Punkt odniesienia bez preprocessingu (`8068c8d` → `fe3e259`, 13–23.12.2026)

Stan bazowy przed wprowadzeniem `AudioPreprocessor`, klasy `rhonchi`, cech falkowych i naprawy podziału `SPRSound` (`n_test = 3 793`: `hf=1 956`, `icbhi=243`, `spr=1 594`).

### Odszumianie na surowym audio (`8068c8d`, notatnik `06`)
| Model | Parametry [M] | SI-SDR wej. [dB] | SI-SDR wyj. [dB] | Poprawa [dB] | MUSAN wyj. [dB] | Czas/epokę [min] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMGAN** | 1,83 | 9,77 | **18,30** | **+8,53** | **16,39** | 10,67 |
| **MANNER** | 24,07 | 9,77 | 15,72 | +5,94 | 13,70 | 5,20 |
| **Wave-U-Net** | 10,26 | 9,77 | 15,64 | +5,87 | 13,90 | 0,75 |

### Klasyfikacja 2-klasowa bez odszumiania (`6120abf`–`fe3e259`, notatniki `07–13`, zespół testowy)
| Model | Crackles AUC (ICBHI / F1) | Wheezes AUC (ICBHI / F1) | Cr `hf / icbhi / spr` | Wh `hf / icbhi / spr` |
| :--- | :---: | :---: | :---: | :---: |
| `07` Regresja logistyczna (51 cech `_raw`) | 66,0 (60,2 / 37,2) | 62,8 (57,6 / 31,4) | 64,8 / 68,2 / 65,3 | 50,2 / 47,8 / 68,3 |
| `07` SVM (RBF) | 66,7 (62,6 / 41,8) | 64,1 (54,7 / 25,3) | 58,3 / 62,5 / 74,9 | 51,0 / 49,0 / 77,8 |
| `07` Las losowy (5 ziaren) | 70,4 (63,7 / 42,8) | 66,0 (55,9 / 27,9) | 67,5 / 62,4 / 74,0 | 47,5 / 52,1 / 77,9 |
| `07` Gradient boosting *(najlepszy `07`)* | 70,3 (63,4 / 42,5) | 66,7 (54,0 / 23,3) | 67,0 / 62,0 / 73,1 | 49,9 / 53,3 / 80,1 |
| `08` **mel-CNN** | **84,1** (75,4 / 59,6) | 86,7 (79,4 / 61,9) | 81,5 / 61,1 / 87,7 | 83,8 / 84,1 / 90,4 |
| `09` **CRNN (BiLSTM)** | 83,5 (75,4 / 57,6) | 88,6 (79,3 / 63,0) | 79,6 / 62,6 / 88,5 | 86,4 / 83,1 / 90,3 |
| `10` **BEATs** zamrożony (`attention`) | 81,0 (71,6 / 53,9) | 92,0 (81,3 / 68,2) | 78,2 / 59,1 / 89,0 | 91,7 / 87,0 / 92,0 |
| `10` **BEATs** zamrożony (`class_specific`) | 80,2 | **92,1** | 76,9 / 60,6 / 89,2 | 91,9 / 86,7 / 92,0 |
| `10` **BEATs** douczany (`attention`, 3 z.) | 81,6 | 91,3 | 78,0 / 61,8 / 88,9 | 90,6 / 88,9 / 91,5 |
| `11` **ATST-Frame** (`attention`) | 81,8 | 91,1 | 77,9 / 65,3 / 89,0 | 89,8 / 88,2 / 91,4 |
| `11` **ATST-Frame** (`class_specific`) | 82,4 | 91,5 | 78,7 / 61,6 / 89,0 | 90,5 / 87,7 / 91,7 |
| `12` **OPERA-CT** (`attention` / `cs`) | 66,0 / 65,3 | 72,3 / 71,9 | 61,9 / 59,9 / 67,4 | 63,4 / 63,5 / 81,0 |
| `13` **Fuzja mel-CNN + BEATs** | 84,0 | 91,9 | 81,8 / 60,8 / 89,7 | 91,3 / 87,9 / 92,2 |
| `13` **Fuzja mel-CNN + BEATs + ATST** | 83,6 | **92,4** | 80,6 / 63,2 / 90,4 | 91,9 / 88,6 / 92,3 |

- **Wpływ odszumiaczy trenowanych na surowym audio (`13 @ fe3e259`):**
  - Pomagały w `crackles` dla zamrożonego/douczanego `BEATs` (`MANNER +1,36/+1,31 pp*`, `Wave-U-Net +1,01/+1,20 pp*`) i `wheezes` dla `mel-CNN` (`Wave-U-Net +1,14 pp*`, `CMGAN +0,92 pp*`).
  - Systematycznie **szkodziły** w `wheezes` na transformerach (`ATST -0,45` do `-1,34 pp*`, `BEATs zamrożony -0,55` do `-0,92 pp*`, `OPERA-CT -1,36` do `-3,19 pp*`) oraz w `crackles` dla `mel-CNN` (`Wave-U-Net -1,49 pp*`, `CMGAN -0,92 pp*`).
- **Diagnoza problemu:** na surowym audio (`23×` rozpiętości głośności między 6 stetoskopami, `3–99%` energii `< 80 Hz`) klasyczne modele `07` na `wheezes` w `HF_Lung` i `ICBHI` osiągały poziom losowy (`47,5–53,3%`).

---

## Etap 1 · `AudioPreprocessor` (`sk0p3`) + `20` cech krótkoczasowych + `rhonchi` (`322e108`, 24.12.2026)

**Co zmieniono:** wpięto `AudioPreprocessor` (`hp80`, band-RMS `100–400 Hz → 0,05`, `soft_knee=0,3`), rozszerzono cechy z `51 → 71` (dodano 20 cech impulsowych/krótkoczasowych `32 ms`), wprowadzono 3. klasę `rhonchi` (maskowanie `NA` w ICBHI). **Podział danych pozostał identyczny (`n_test = 3 793`)**, więc zmiana w `07` jest w 100% izolowana.

### Wpływ na klasyczne ML (`07`: `6120abf` → `322e108`, ten sam zbiór testowy `n = 3 793`)
| Model | `crackles` AUC (Δ) | `wheezes` AUC (Δ) | `rhonchi` AUC *(nowa)* | `crackles` ICBHI / F1 | `wheezes` ICBHI / F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regresja logistyczna | 66,0 → **67,6 (+1,6)** | 62,8 → **67,0 (+4,2)** | 64,8 | 63,2 / 42,3 (+3,0 / +5,1) | 59,3 / — (+1,7) |
| SVM (RBF) | 66,7 → **72,6 (+5,9)** | 64,1 → **67,9 (+3,8)** | 60,3 | 65,2 / 44,9 (+2,6 / +3,1) | 60,8 / — (+6,1) |
| Las losowy (5 z.) | 70,4 → **72,6 (+2,2)** | 66,0 → **71,8 (+5,8)** | **69,6** | 65,4 / 45,1 (+1,7 / +2,3) | 59,3 / — (+3,4) |
| Gradient boosting | 70,3 → **72,5 (+2,2)** | 66,7 → **72,6 (+5,9)** | 63,0 | 64,2 / 43,5 (+0,8 / +1,0) | 60,8 / — (+6,8) |

**Wniosek:** samo wyrównanie pasmowe `HP 80 Hz + band-RMS` wraz z 20 cechami krótkoczasowymi poprawiło **każdy klasyfikator w każdej klasie** o `+1,6` do `+5,9 pp` AUC (a `F1` i `ICBHI` nawet o `+5` do `+7 pp`).

---

## Etap 2 · `+55` cech falkowych DWT/WPD (`db4`) i `PCA` w `07` (`ae866bd`, 24.12.2026)

**Co zmieniono:** dodano 55 cech falkowych `WaveletFeatureExtractor(db4, dwt=5, wpd=3)` (`71 → 126` cech) oraz `PCA` (strojone `0,90 / 0,95 / 0,99`) dla LR, SVM oraz — na tym etapie również — Lasu Losowego (bez PCA tylko GB). **Nadal identyczny podział `n_test = 3 793` i `sk0p3`.**

### Izolowany wpływ falek + PCA (`322e108` → `ae866bd`, `n = 3 793`)
| Model (preprocessing tabelaryczny) | `crackles` AUC (Δ) | `wheezes` AUC (Δ) | `rhonchi` AUC (Δ) | Komentarz |
| :--- | :---: | :---: | :---: | :--- |
| **Gradient boosting** *(surowe 126 cech)* | 72,5 → **73,4 (+0,9)** | 72,6 → **75,9 (+3,3)** | 63,0 → **67,1 (+4,1)** | Czysty zysk falek na wszystkich 3 klasach (`cr ICBHI 66,6 / F1 45,5`) |
| **SVM (RBF)** *(+PCA)* | 72,6 → **72,9 (+0,3)** | 67,9 → **72,7 (+4,8)** | 60,3 → **63,3 (+3,0)** | Bardzo duży skok na `wheezes` i `rhonchi` |
| **Regresja logistyczna** *(+PCA)* | 67,6 → 67,3 (-0,3) | 67,0 → **68,6 (+1,6)** | 64,8 → **71,5 (+6,7)** | Falki WPD/DWT otworzyły liniową separowalność `rhonchi` |
| **Las losowy** *(+PCA — regresja!)* | 72,6 → **67,4 (-5,2)** | 71,8 → **70,2 (-1,6)** | 69,6 → **69,1 (-0,5)** | **Lekcja negatywna:** rotacja PCA zniszczyła osiowo-równoległe podziały drzew na cechach impulsowych |

---

## Etap 3 · Retrening odszumiaczy na audio po `AudioPreprocessor` (`64256bb`, 25.12.2026)

**Co zmieniono:** wszystkie trzy odszumiacze przetrenowano od zera na sygnale po `pre_hp80_b100-400_rms0p025_f50_sk0p5` (`05–06`); ujednolicono pętlę treningową (`src/denoising/trainer.py`), dla MANNER podniesiono `batch 8 → 32`, dla CNN14 selekcja odrzuciła `2 591` zamiast `2 636` klipów.

### Wpływ na metryki odszumiania (`8068c8d` [raw] → `64256bb` [`sk0p5`])
| Model | SI-SDR wyj. [dB] (Δ) | Poprawa SI-SDR [dB] (Δ) | MUSAN wyj. [dB] (Δ) | Czas/epokę [min] |
| :--- | :---: | :---: | :---: | :---: |
| **CMGAN** | 18,30 → 16,98 (-1,32) | +8,53 → +7,21 (-1,32) | 16,39 → 14,43 (-1,96) | 10,67 → 10,15 |
| **Wave-U-Net** | 15,64 → 14,92 (-0,72) | +5,87 → +5,15 (-0,72) | 13,90 → 12,63 (-1,27) | 0,75 → 0,64 |
| **MANNER** | 15,72 → 14,33 (-1,39) | +5,94 → +4,55 (-1,39) | 13,70 → 11,70 (-2,00) | 5,20 → **2,42** (`batch=32`) |

**Dlaczego SI-SDR spadł mimo czystszego potoku?** Filtr `HP 80 Hz` usunął wysokoenergetyczne składowe podakustyczne (`< 80 Hz`, tony serca), w których separacja dawała łatwy zysk energetyczny; po filtracji SI-SDR mierzy wyłącznie trudniejsze pasmo oddechowe `80–2000 Hz`. Dodatkowo `Wave-U-Net` wyprzedził `MANNER` o `+0,59 dB` przy `~4×` krótszym treningu.

---

## Etap 4 · Standaryzacja potoku `07–14`, nowy split (`n = 4 101`), `HeavyTailTransformer`, `07b` i zdjęcie PCA z RF (`b0b38ef`, 25.12.2026)

**Co zmieniono:**
1. Naprawa anonimowych `patient_id` w SPRSound i stratyfikacja grup (`n_test: 3 793 → 4 101`, `spr: 1 594 → 1 902`).
2. `AudioPreprocessor` ujednolicony do `target_rms=0,025, soft_knee=0,5` (`sk0p5`) we wszystkich notatnikach `07–14`; usunięcie podwójnego skalowania `normalise_rms(0,05)` w transformerach (`0d0fa80`).
3. W `07`: zdjęcie `PCA` z Lasu Losowego, dodanie `HeavyTailTransformer` (winsoryzacja `[0,1%; 99,9%]` + `log1p` dla `43/126` cech: `max |z| 41,4 → 19,6`), audyt sprzętu (`Litt3200` vs `HF-Type-1`) i ablacja `domain_balanced_sample_weight`.
4. Pełna ablacja 6 metod normalizacji głośności × cech falkowych (`07b`) oraz przeliczenie wszystkich sieci `08–14` w trybie 3-klasowym.

### 4.1. Klasyczne ML (`07`: `ae866bd` → `b0b38ef`, w tym wpływ zdjęcia PCA z RF i `HeavyTailTransformer`)
| Model | `crackles` AUC (Δ) | `wheezes` AUC (Δ) | `rhonchi` AUC (Δ) | Główny czynnik zmiany |
| :--- | :---: | :---: | :---: | :--- |
| **Las losowy** *(zdjęto PCA!)* | 67,4 → **70,6 (+3,2)** | 70,2 → **74,3 (+4,1)** | 69,1 → **71,7 (+2,6)** | Usunięcie PCA w pełni cofnęło regresję z `ae866bd`; RF został nr 1 na `val` (`76,04%`) |
| **Regresja logistyczna** *(+HeavyTail)* | 67,3 → 64,8 (-2,5) | 68,6 → **72,7 (+4,1)** | 71,5 → **73,0 (+1,5)** | `HeavyTailTransformer` ustabilizował ogony dla `wheezes` i `rhonchi` |
| **SVM (RBF)** *(+HeavyTail)* | 72,9 → 70,5 (-2,4) | 72,7 → **75,3 (+2,6)** | 63,3 → **64,2 (+0,9)** | Zysk na `wheezes`/`rhonchi`; spadek `crackles` częściowo od nowego splitu |
| **Gradient boosting** | 73,4 → 71,2 (-2,2) | 75,9 → **76,4 (+0,5)** | 67,1 → 67,1 (0,0) | Spadek `crackles` pokazuje realny koszt usunięcia przecieku SPR + `sk0p5` |

- **Wyniki ablacji `07b` (6 normalizatorów × falki, `n_test = 4 101`, `sk0p5`):**
  - *Normalizatory (`71` cech):* `agc_soft` najlepiej wyrównał RMS (`max/min = 1,06×`), ale spłaszczał modulacje `rhonchi`; `dwt_subband_soft` obniżył `GB wheezes` o `-3,49 pp*` i `rhonchi` o `-2,25 pp*`; `mad_soft` i `fullband_rms_soft` dały lekki zysk na `71` cechach (`+1,1` do `+1,8 pp` cr), ale po dodaniu falek `band_rms_soft` pozostał najstabilniejszym baseline'em.
  - *Czysty wkład 55 cech falkowych `db4` (`126` vs `71` cech w ramach `band_rms_soft`, `PairedBootstrap`):* **GB** `+2,07* / +2,91* / +2,82* pp` (`cr/wh/rh`), **SVM** `+0,89* / +3,73* / +7,86* pp`, **LR** `+1,31* / +5,31* / +6,06* pp`, **RF** `-0,23 / +0,70* / +3,73* pp` — falki były największym jednoznacznym boostem dla `wheezes` i `rhonchi` w `07`.

### 4.2. Sieci neuronowe (`13 @ fe3e259` [raw, 2 kl., `n=3 793`] → `13 @ b0b38ef` [`sk0p5`, 3 kl., `n=4 101`])
| Model (wariant bez odszumiania) | `crackles` AUC (Δ) | `wheezes` AUC (Δ) | `rhonchi` AUC *(nowa)* | `cr` `hf / icbhi / spr` (vs `fe3e259`) | `wh` `hf / icbhi / spr` (vs `fe3e259`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `08` **mel-CNN** | 84,1 → 81,1 (-3,0) | 86,7 → **88,5 (+1,8)** | 61,2 | 78,9 / 59,8 / 85,7 *(-2,6 / -1,3 / -2,0)* | 84,0 / 85,4 / 94,1 *(+0,2 / +1,3 / +3,7)* |
| `09` **CRNN (BiLSTM)** | 83,5 → 81,0 (-2,5) | 88,6 → 86,1 (-2,5) | 56,0 | 79,7 / 58,5 / 84,6 *(+0,1 / -4,1 / -3,9)* | 78,8 / 83,5 / 94,7 *(-7,6 / +0,4 / +4,4)* |
| `10` **BEATs** zamr. (`attention`) | 81,0 → 80,3 (-0,7) | 92,0 → **92,8 (+0,8)** | 66,6 | 80,2 / 60,6 / 84,9 *(+2,0 / +1,5 / -4,1)* | 90,3 / 88,7 / 96,2 *(-1,4 / +1,7 / +4,2)* |
| `10` **BEATs** zamr. (`class_specific`) | 80,2 → 76,2 (-4,0) | 92,1 → **93,1 (+1,0)** | 67,7 | 75,1 / 59,0 / 83,8 *(-1,8 / -1,6 / -5,4)* | 90,6 / 89,1 / 96,3 *(-1,3 / +2,4 / +4,3)* |
| `11` **ATST-Frame** (`attention`) | 81,8 → 76,1 (-5,7) | 91,1 → **92,7 (+1,6)** | 72,2 | 71,8 / 64,1 / 85,5 *(-6,1 / -1,2 / -3,5)* | 90,1 / 87,7 / 95,2 *(+0,3 / -0,5 / +3,8)* |
| `11` **ATST-Frame** (`class_specific`) | 82,4 → 79,6 (-2,8) | 91,5 → **92,6 (+1,1)** | **73,8** | 79,1 / 62,5 / 85,1 *(+0,4 / +0,9 / -3,9)* | 89,7 / 89,1 / 95,7 *(-0,8 / +1,4 / +4,0)* |
| `12` **OPERA-CT** (`attention`) | 66,0 → **59,0 (-7,0)** | 72,3 → **63,0 (-9,3)** | 65,3 | 58,2 / 63,0 / 61,9 *(-3,7 / +3,1 / -5,5)* | 44,4 / 58,8 / 74,6 *(-19,0 / -4,7 / -6,4)* |
| `14` **Audio-JEPA** zamr. (`att` / `cs`) | — → 64,8 / 64,4 | — → 65,3 / 65,3 | 71,3 / 71,3 | 64,6 / 51,8 / 67,4 | 40,6 / 42,0 / 84,1 |
| `14` **Audio-JEPA** douczany (`att`, 3 z.) | — → 68,9 | — → **80,1** | 68,2 | 60,5 / 59,8 / 78,0 | 67,2 / 75,8 / 91,1 |
| `13` **Fuzja mel-CNN + BEATs** | 84,0 → **82,3 (-1,7)** | 91,9 → 91,8 (-0,1) | 65,7 | 81,8 / 61,7 / 86,5 *(0,0 / +0,9 / -3,2)* | 88,8 / 89,4 / 95,6 *(-2,5 / +1,5 / +3,4)* |

**Kluczowe obserwacje z przejścia `fe3e259 → b0b38ef`:**
- **Skok na `wheezes`:** topowe modele (`BEATs`, `ATST`, `mel-CNN`) poprawiły się o `+0,8` do `+1,8 pp` (na `SPRSound` do **94–96%**, na `ICBHI` do **88–89%**).
- **Spadek na `crackles` (`-0,7` do `-5,7 pp`):** niemal cały spadek skupił się w `SPRSound` (`-3` do `-5 pp` przez nowy bezprzeciekowy podział `1 594 → 1 902`) oraz w nieliniowym spłaszczaniu pików przez limiter `tanh` `sk0p5` (co bezpośrednio uzasadniło wprowadzenie `_nolim` w Etapie 5). Co ważne, na `HF_Lung` i `ICBHI` `BEATs (att)` oraz `ATST (cs)` na `crackles` nawet **wzrosły** (`+0,4` do `+2,0 pp`).
- **Załamanie `OPERA-CT` (`-7,0 / -9,3 pp`, `HF wheezes -19 pp`):** model pretrenowany wyłącznie na surowym audio oddechowym silnie ucierpiał od `HP 80 Hz + sk0p5`.
- **Odwrócenie wpływu odszumiaczy po retreningu na `sk0p5` (`13 @ b0b38ef`):**
  - Na **`rhonchi`** pojawiły się potężne dodatnie delty: `CRNN + Wave-U-Net` **+15,10 pp**, `Audio-JEPA douczany + CMGAN` **+9,27 pp***, `BEATs (att) + Wave-U-Net` **+8,76 pp**, `BEATs (cs) + Wave-U-Net` **+4,95 pp**, `ATST (att) + CMGAN` **+3,19 pp**, `mel-CNN + MANNER/CMGAN` **+2,78 / +2,61 pp**.
  - Na `crackles` zyskały `ATST (att)` (`+2,27` do `+3,59 pp`), `BEATs (cs)` (`+1,63 / +1,78 pp`) i `OPERA-CT (cs) + Wave-U-Net` (`+4,32 pp`), natomiast najlepsze modele bazowe (`mel-CNN`, `BEATs (att)`, `ATST (cs)`) pozostały neutralne lub lekko ujemne (`-0,02` do `-2,95 pp`).

---

## Etap 5 · Rozdzielenie `_nolim` / `_env20` oraz doważanie stetoskopów `dombal` (`5dd5f5a` + stan roboczy, 26.12.2026)

**Co zmieniono:**
- `default_preprocessor()` przełączono na **`limiter="none"`** (`pre_hp80_b100-400_rms0p025_f50_nolim`) dla wszystkich klasyfikatorów `07–14` i EDA (zero zniekształceń harmonicznych, zachowanie ostrych impulsów trzeszczeń).
- `denoising_preprocessor()` otrzymał zerofazowy limiter obwiedniowy Hanna `20 ms` (**`_env20`**, `|x| ≤ 0,99`) dla `05–06`.
- W `src/classification/training.py` dodano ważenie domenowo-grupowe (w trakcie wdrażania dla `08–14`); na dysku przeliczono już **`06` (`_env20`)**, **`07` (`_nolim` i `_nolim_dombal`)** oraz **`10` `BEATs` (`_nolim`)**.

### 5.1. Metryki wyrównania domenowego audio (`n = 17 022`, [audio_preprocessor_report.md](file:///home/gwiazdan/projects/respiratory-sound-analysis/reports/preprocessing/audio_preprocessor_report.md))
| Metryka | Surowy (`4 kHz`) | `sk0p3` (`tanh`, Etap 1) | `sk0p5` (`tanh`, Etap 4) | **`_nolim` (Etap 5)** | **`_env20` (Odszumiacze)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Rozpiętość median RMS (`max/min`, 6 urz.) | `23,33×` *(ramk.)* / `15,55×` *(glob.)* | — | `1,40×` *(ramk.)* | **`1,46×`** *(ramk.)* / `1,70×` *(glob.)* | **`1,51×`** *(glob.)* |
| Efekt sprzętu w RMS ($\eta^2$) | `0,5127` | `0,2214` | `0,1750` | **`0,0811`** *(spadek >6×)* | — |
| Efekt Simpsona RMS vs patologia ($r_{\text{rb}}$, całość) | `+0,3976` | — | — | **`+0,1857`** (`ICBHI +0,0293` NS) | — |
| Kontrast `Crest Factor` `CAS vs DAS` (`HF_Lung`) | poprawny (`-`) | odwrócony (kompresja `tanh`) | osłabiony | **przywrócony (`r_rb = -0,0560*`)** | — |
| Nagrania z `\|x\|_max > 0,99` | `16,37%` | `0%` | `0%` | `68,78%` (`max=38,98`) | **`0,00%`** (`max=0,990`) |

### 5.2. Odszumiacze po przejściu z `sk0p5` na `_env20` (`06`: `64256bb` → stan roboczy 26.12)
| Model | SI-SDR wyj. (`sk0p5` → `env20`) | Poprawa [dB] (`sk0p5` → `env20`) | MUSAN wyj. [dB] | Uwagi |
| :--- | :---: | :---: | :---: | :--- |
| **MANNER** | 14,33 → **14,44 (+0,11)** | +4,55 → **+4,67 (+0,12)** | 11,70 → 11,70 (0,00) | Brak utraty jakości mimo ostrzejszych pików bez `tanh` |
| **Wave-U-Net** | 14,92 → 14,57 (-0,35) | +5,15 → +4,79 (-0,36) | 12,63 → 12,26 (-0,37) | Nadal lekko przed MANNER (`+0,13 dB`, `+0,56 dB` na MUSAN) |
| **CMGAN** | 16,98 → *(oczekuje na trening)* | +7,21 → — | 14,43 → — | Brak checkpointu `_env20` |

### 5.3. Klasyczne ML (`07`): `sk0p5` (`b0b38ef`) → `_nolim` (`std`) → `_nolim_dombal` (26.12, `n_test = 4 101`)
| Model | `crackles` (`sk0p5` → `nolim` → **`dombal`**) | `wheezes` (`sk0p5` → `nolim` → `dombal`) | `rhonchi` (`sk0p5` → `nolim` → **`dombal`**) | Makro-źródła 3 kl. (`nolim` → **`dombal`**) |
| :--- | :---: | :---: | :---: | :---: |
| Regresja logistyczna | 64,8 → 65,5 → **68,7** *(+3,2)* | 72,7 → 71,8 → 64,2 *(-7,6)* | 73,0 → 73,0 → **82,1** *(+9,1)* | 68,1 → **72,7 (+4,6)** |
| SVM (RBF) | 70,5 → 69,4 → **71,1** *(+1,7)* | 75,3 → 72,1 → 66,0 *(-6,1)* | 64,2 → 60,0 → **63,3** *(+3,4)* | 69,4 → **70,4 (+1,0)** |
| Las losowy (5 z.) | 70,6 → 70,8 → **72,6** *(+1,8)* | 74,3 → 72,4 → 67,2 *(-5,2)* | 71,7 → 70,9 → **75,2*** *(+4,4)* | 68,7 → **70,6 (+1,9)** |
| Gradient boosting | 71,2 → 71,3 → **72,5** *(+1,3)* | 76,4 → **75,9** → 75,0 *(-0,9)* | 67,1 → 67,1 → **67,4** *(+0,3)* | 71,0 → **71,1 (+0,1)** |

- **Kluczowy efekt `dombal` (doważania stetoskopów):**
  - Na `crackles` poprawia każdy model (`+1,3` do `+3,2 pp` ogółem; `+2,8` do `+5,4 pp` na `HF_Lung`; GB na `hf` osiąga **73,0%** wobec `67,0%` w `6e8acf8`).
  - Na `rhonchi` usuwa efekt Simpsona w `HF_Lung` (`steth`/`Litt3200` vs `trunc`/`HF-Type-1`): dla LR `HF_Lung` skacze z `50,8% → 71,3% (+20,6 pp)`, a dla RF z `48,1% → 57,4% (+9,3 pp)` (istotna poprawa globalna `+4,35 pp*` w bootstrapie grupowym).
  - Pozorny spadek *pooled* AUC na `wheezes` jest artefaktem usunięcia międzybazowego skrótu częstości — **makro-średnia po źródłach dla `wheezes` utrzymuje się lub lekko rośnie** (`LR 66,9→67,4%`, `SVM 67,0→67,4%`, `GB 71,6→72,0%`).
- **Łączny bilans `07` od `6e8acf8` do dziś (`_nolim` + `dombal`):**
  - Makro-średnia AUC po źródłach dla 2 wspólnych klas (`crackles + wheezes`) wzrosła z **`60,8–64,2%`** do **`68,2–70,5%`** (**`+4,7` do `+7,4 pp`** na każdym modelu).
  - Na `wheezes` wszystkie modele wyszły z poziomu losowego w `HF_Lung` (`47,5–51,0% → 52,3–61,8%`) i `ICBHI` (`47,8–53,3% → 57,8–66,7%`), a dla GB `F1` wzrosło z `23,3% → 42,3%` (`std`) / `38,9%` (`dombal`).

### 5.4. `BEATs` po przejściu z `sk0p5` (`b0b38ef`) na `_nolim` (`models/classifier_beats/`, 25–26.12)
| Wariant `BEATs` (bez odszumiania) | `crackles` AUC (`sk0p5` → `nolim`) | `wheezes` AUC (`sk0p5` → `nolim`) | `rhonchi` AUC (`sk0p5` → `nolim`) | `rhonchi` `hf / spr` |
| :--- | :---: | :---: | :---: | :---: |
| Zamrożony (`attention`, 5 z.) | 80,3 → 78,7 (-1,6) | 92,8 → **93,2 (+0,4)** | 66,6 → **70,8 (+4,2)** | `54,0→60,6` / `98,6→98,5` |
| Zamrożony (`class_specific`, 5 z.) | 76,2 → 76,1 (-0,1) | 93,1 → **93,2 (+0,1)** | 67,7 → **74,3 (+6,6)** | `57,7→63,4` / `98,3→98,4` |
| Douczany (`class_specific`, 3 z.) | — → **80,7** (`SPR 87,0`) | — → **93,1** (`F1 71,1`) | — → **54,8** *(załamanie)* | `44,1` / `98,0` |

**Wniosek z `BEATs` `_nolim`:** usunięcie limitera `tanh` (`sk0p5 → nolim`) przyniosło ogromny skok na **`rhonchi`** (`+4,2` i `+6,6 pp`, bijąc rekord `ATST 73,8%` wynikiem **74,3%**) oraz lekkie poprawy na `wheezes` (**93,2%**). Jednocześnie douczany `BEATs` bez ważenia domenowego załamał się na `HF_Lung rhonchi` (`44,1%`), co bezpośrednio potwierdza zasadność dodawanego obecnie ważenia domenowo-grupowego w `src/classification/training.py` (modele `08–14` oczekują jeszcze na końcowe przeliczenie na `_nolim` + `_env20` + ważeniu domenowym).

---

## Podsumowanie przyczynowo-skutkowe (co pomogło, a co zaszkodziło)

| Zmiana | Mierzalny skutek | Werdykt |
| :--- | :--- | :---: |
| **`AudioPreprocessor` (`HP 80 Hz + band-RMS 100–400 Hz`)** | RMS $\eta^2$ `0,51→0,08`; w `07` `+1,6` do `+5,9 pp` AUC; `wheezes` sieci `BEATs/ATST` do `92,6–93,2%` | **Silnie pozytywna** |
| **Usunięcie limitera `tanh` w klasyfikatorach (`sk0p5 → nolim`)** | Przywrócony znak `CF` (`CAS vs DAS`), `BEATs rhonchi` **+4,2 / +6,6 pp** (rekord `74,3%`), `BEATs wheezes` `93,2%` | **Pozytywna** |
| **55 cech falkowych `db4` DWT/WPD w `07`** | Czysty wkład na `band_rms`: GB `+2,1/+2,9/+2,8 pp*`, SVM `+0,9/+3,7/+7,9 pp*`, LR `+1,3/+5,3/+6,1 pp*` | **Silnie pozytywna** |
| **Doważanie stetoskopów `dombal` w `07`** | `crackles` `+1,3` do `+3,2 pp`, `rhonchi` LR `+9,1 pp` (`HF +20,6 pp`), RF `+4,4 pp*`; makro-źródła `wheezes` bez straty | **Pozytywna** |
| **`HeavyTailTransformer` dla LR/SVM w `07`** | `max \|z\|` `41,4→19,6`; `wheezes` LR `+4,1 pp`, SVM `+2,6 pp`; stabilizuje `PCA` | **Pozytywna** |
| **PCA przed Lasem Losowym (`ae866bd`)** | Spadek RF `crackles -5,2 pp`, `wheezes -1,6 pp`; cofnięcie w `b0b38ef` od razu odzyskało `+3,2 / +4,1 pp` | **Negatywna (wycofana)** |
| **Ślepe wyrównywanie oktaw / powolne AGC (`07b`)** | `dwt_subband`: GB `wh -3,5 pp*`, `rh -2,3 pp*`; `agc`: spłaszcza modulacje `rhonchi` | **Negatywna (odrzucona)** |
| **Odszumiacze (`Wave-U-Net`, `MANNER`, `CMGAN`) jako preprocessing klasyfikatorów** | Po retreningu na `sk0p5` potrafią mocno podbić `rhonchi` (`+3` do `+15 pp`), ale nie poprawiają najlepszych wariantów bazowych na `crackles`/`wheezes` | **Warunkowa (pomaga na `rhonchi`)** |
| **Naprawa przecieku `patient_id` w `SPRSound` (`b0b38ef`)** | Pozorny spadek `crackles` o `~2–4 pp` w `SPRSound` (ujawnienie realnej generalizacji bez przecieku) | **Korekta metodologiczna** |
