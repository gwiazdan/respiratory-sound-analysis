# Zbiorczy raport · Modele klasyfikacji szmerów oddechowych (notatniki 07–13)

> **Własność SSOT w pracy inżynierskiej (`ownership-matrix.md`):** Rozdział 4 (`ch:modele`, `tekst/modele/modele.tex`) — dobór i uzasadnienie architektur, formalne definicje metryk, protokół treningu/strojenia, zestawienie eksperymentów i ablacji (w tym wpływ odszumiania z `\ref{sec:odszumianie}`), analiza domenowa i porównanie z SOTA (`\ref{tab:sota_models_with_volumes}`).  
> **Granice SSOT (czego NIE powtarzać w Rozdz. 4):** opisy surowych baz (`\ref{ch:zbiory}`), harmonizacja etykiet (`\ref{sec:ujednolicenie}`), strategia podziału danych (`\ref{sec:podzial}`), algorytm normalizacji pasmowej (`\ref{sec:normalizacja}`), EDA ujednoliconego korpusu (`\ref{sec:eda_jednolity}`), ekstrakcja 51 cech (`\ref{sec:cechy}`), architektury i trening odszumiaczy (`\ref{sec:odszumianie}`).  
> **Źródła kodu i eksperymentów:** [`src/classification/`](../../src/classification/), [`src/wavelets.py`](../../src/wavelets.py), [`notebooks/07_classical_classification.ipynb`](../../notebooks/07_classical_classification.ipynb), [`notebooks/07b_normalization_wavelets_experiment.ipynb`](../../notebooks/07b_normalization_wavelets_experiment.ipynb) – [`notebooks/14_audio_jepa_classification.ipynb`](../../notebooks/14_audio_jepa_classification.ipynb).
>
> **Status przed fazą końcową (2026-12-26):** Poniższe tabele przedstawiają zweryfikowany benchmark historyczny na podziale `11 866 train / 1 363 val / 3 793 test` (sprzed naprawy anonimowych `patient_id` w `SPRSound`, rozdzielenia preprocesorów `_nolim` / `_env20` oraz wdrożenia ważenia domenowo-grupowego w `src/classification/training.py`). Po zakończeniu finalnych treningów na aktualnym podziale **`11 610 train / 1 311 val / 4 101 test`** oraz 3 klasach (`crackles`, `wheezes`, `rhonchi`) niniejszy raport zostanie zaktualizowany wynikami fazy końcowej.

---

## 1. Wspólny protokół ewaluacyjny (`src/classification/evaluation.py`)

Wszystkie klasyfikatory w notatnikach `07–13` oceniono na **identycznym podziale nagrań**, tych samych etykietach i za pomocą jednej biblioteki ewaluacyjnej:

- **Zadanie:** wieloetykietowa klasyfikacja na poziomie całego nagrania — wykrywanie obecności **trzeszczeń (`crackles`)**, **świstów ze świstem krtaniowym (`wheezes`)** oraz (w zaktualizowanym potoku `07 / 07b / 14`) **furczeń (`rhonchi`**, ze strukturalnym brakiem `NA` w `ICBHI` maskowanym w funkcji straty i ewaluacji). Historyczny przebieg sieci `08–12` oceniano dla dwóch klas (`crackles`, `wheezes`).
- **Podział zbioru (`n = 17 022` nagrań, rozłączny względem pacjentów / sesji wg `\ref{sec:podzial}`):**

| Baza źródłowa | `train` ($n$) | `val` ($n$) | `test` ($n$) | `crackles` (`train / val / test`) | `wheezes` (`train / val / test`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HF\_Lung\_V1** | 7 035 | 774 | 1 956 | `39,3% / 40,1% / 18,8%` | `31,2% / 28,0% / 21,2%` |
| **ICBHI 2017** | 623 | 54 | 243 | `53,5% / 37,0% / 60,1%` | `38,2% / 35,2% / 32,5%` |
| **SPRSound** | 4 208 | 535 | 1 594 | `19,8% / 28,8% / 18,5%` | `9,5% / 18,9% / 10,4%` |
| **Razem** | **11 866** | **1 363** | **3 793** | — | — |

- **Wielokrotne uruchomienia i zespoły (*ensembles*):** 5 ziaren (`0–4`) dla sieci neuronowych i lasu losowego, 3 ziarna (`0–2`) dla douczanego `BEATs`, 1 uruchomienie dla deterministycznych modeli klasycznych (LR, SVM, Gradient Boosting). Raportowana jest **średnia ± SD po ziarnach** oraz **zespół** (uśrednione prawdopodobieństwa z ziaren).
- **Metryki i brak przecieku do testu:**
  - **Główna metryka:** **AUROC (AUC [%])** — niezależna od progu decyzyjnego i odporna na dryf częstości klas w zbiorze testowym.
  - **Metryki progowe:** czułość ($S_e$), swoistość ($S_p$), **wynik ICBHI** $AS = (S_e + S_p)/2$ oraz **$F_1$** klasy pozytywnej — wyznaczane dla progu maksymalizującego statystykę Youdena ($S_e + S_p - 1$) **wyłącznie na zbiorze walidacyjnym `val`**.
  - Wybór najlepszej epoki, hiperparametrów, liczby warstw ATST, głowicy do douczania oraz wag późnej fuzji odbywa się **wyłącznie na `val`**.
- **Testy istotności:** **bootstrap parowany** (`N = 2 000` losowań nagrań testowych ze zwracaniem), $\Delta\text{AUC}$ w punktach procentowych (`pp`) z 95% przedziałem ufności (istotna, gdy `0` leży poza 95% CI). *Ograniczenie:* losowane są nagrania, a nie pacjenci, więc przedziały mogą być nieznacznie za wąskie.

---

## 2. Przegląd architektur i konfiguracji treningowych

| Notatnik | Model / Rodzina | Parametry | Wejście i normalizacja | Rozdzielczość czasowa | Głowica / agregacja | Trening i strojenie |
| :---: | :--- | :---: | :--- | :---: | :--- | :--- |
| **07** | **Klasyczne ML** (LR+PCA, SVM RBF+PCA, RF+PCA, HistGradientBoosting) | — | **126 cech** z `4 kHz` po `AudioPreprocessor` (`soft band rms`): `51` globalnych + `20` krótkoczasowych `32 ms` + **`55` falkowych DWT/WPD (`db4`)**; `StandardScaler + PCA (0,90/0,95/0,99)` dla LR/SVM/RF, surowe 126 dla GB | całe nagranie (globalne + krótkoczasowe + wielorozdzielcze falki) | osobny klasyfikator binarny / klasę (`crackles`, `wheezes`, `rhonchi`) | siatka na `val`: LR `C=10/0,1`, `pca=0,99` (`69` PC); SVM `C=3`, `pca=0,99`; RF `leaf=1`, `pca=0,90/0,99`; GB `max_leaf_nodes=63/63/15` |
| **08** | **mel-CNN** (CNN od zera) | **1,17 M** (`1 173 668`) | `4 kHz`, 48-pasmowy log-Mel (`50–2000 Hz`, okno `64 ms`, hop `10 ms`), Z-score per nagranie + `SpecAugment` | `10 ms` wej. → **`80 ms`** po 3× `AvgPool(2,2)` | per-class `attention` pooling (`Conv1d`) | 4 bloki VGG (`32→64→128→256`), dropout `0,3`, `30` epok, batch `32`, AdamW + OneCycle (`lr=1e-3`), wycinki `15 s`, ok. `10 min/ziarno` |
| **09** | **CRNN (BiLSTM)** (CNN od zera + kontekst) | **1,57 M** (`1 568 932`) | jak `mel-CNN` | **`80 ms`** + kontekst całego nagrania (`BiLSTM`, 1 warstwa, `128` hidden/kier.) | per-class `attention` pooling | jak `mel-CNN`, ok. `13,5 min/ziarno` (najlepsze epoki późne: `22–30`) |
| **10** | **BEATs** (transformer AudioSet-2M, SSL) | **90,3 M** | `4→16 kHz`, `normalise_rms(0,05)`, 128-pasm. Kaldi fbank, fragmenty `10 s`, łaty `16×16` | **`160 ms`** (`768-d`) | zamrożony: `attention` i `class_specific` (Top-K 10% dla crackles); douczany: `attention` (`val` `90,12` vs `89,92`) | zamrożony: MLP `768→256`, `30` epok, `lr=1e-3`; douczany: `15` epok, batch `16`, enkoder `lr=5e-5`, głowica `1e-3`, `SpecAugment`, 3 ziarna |
| **11** | **ATST-Frame** (transformer AudioSet, ramkowy SSL) | **85,4 M** | `4→16 kHz`, `normalise_rms(0,05)`, 64-pasm. log-Mel (`60–7800 Hz`, `top_db=80`), fragmenty `10 s` | **`40 ms`** (`768-d`, średnia z **12 bloków** wybrana na `val`: `89,74` vs `88,71` dla 1 bloku) | zamrożony: `attention` i `class_specific` (Top-K 10%) | jak zamrożony `BEATs` (`30` epok, wycinki `15 s` = `375` wektorów) |
| **12** | **OPERA-CT** (HTS-AT, kontrastowy na `~400 h` audio oddechowego) | **27,5 M** | `4→16 kHz`, `normalise_rms(0,05)`, 64-pasm. log-Mel (`50–8000 Hz`, `top_db=80`, `[0,1]`), fragmenty `8 s` | **`250 ms`** (`768-d`, 32 kroki/8 s) | zamrożony: `attention` i `class_specific` + kontrolna sonda liniowa | jak zamrożony `BEATs` (`30` epok, `60` wektorów / `15 s`) |
| **11–13** | **Późna fuzja logitów** | suma składników | ważona średnia logitów składników (siatka `0,05` na sympleksie dobrana na `val`) | — | osobne wagi per klasa | `mel-CNN + BEATs`: crackles `0,40 / 0,60`, wheezes `0,35 / 0,65`; 3 modele (`+ATST`): crackles `0,15 / 0,45 / 0,40`, wheezes `0,25 / 0,55 / 0,20` |

---

## 3. Zbiorcze wyniki na zbiorze testowym (nagrania oryginalne, $n = 3\,793$)

### 3.1. Zestawienie główne wszystkich modeli (`13_classification_summary` + pozostałe klasyczne z `07`)

| Model | Rodzina | Ziarna | Crackles AUC śr. ± SD | **Crackles zesp. AUC** | Crackles Se / Sp | Crackles ICBHI / F1 | Wheezes AUC śr. ± SD | **Wheezes zesp. AUC** | Wheezes Se / Sp | Wheezes ICBHI / F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Regresja logistyczna + PCA (07, 126 cech, `db4`) | klasyczny ML | 1 | 67,3 | 67,3 | 62,1 / 63,7 | 62,9 / 41,9 | 68,6 | 68,6 | 30,2 / 85,5 | 57,8 / 30,3 |
| SVM (RBF) + PCA (07, 126 cech, `db4`) | klasyczny ML | 1 | 72,9 | 72,9 | 60,2 / 70,9 | 65,6 / 45,0 | 72,7 | 72,7 | 44,4 / 84,5 | 64,5 / 40,7 |
| Las losowy + PCA (07, 126 cech, `db4`) | klasyczny ML | 5 | 67,2 ± 0,1 | 67,4 | 55,9 / 68,1 | 62,0 / 40,8 | 70,1 ± 0,2 | 70,2 | 40,4 / 80,7 | 60,6 / 34,8 |
| **Gradient boosting** (07, 126 cech `db4`, bez PCA; najlepszy na `val`: `85,2`) | klasyczny ML | 1 | **73,4** | **73,4** | 76,0 / 57,1 | **66,6 / 45,5** | **75,9** | **75,9** | 32,1 / 91,0 | 61,5 / 36,6 |
| *Historyczny baseline 07: GB (51 cech `_raw`, bez falek/preproc.)* | *klasyczny ML* | *1* | *70,3* | *70,3* | *53,4 / 73,4* | *63,4 / 42,5* | *66,7* | *66,7* | *21,9 / 86,2* | *54,0 / 23,3* |
| **mel-CNN** (08) | CNN od zera | 5 | 82,5 ± 0,6 | **84,1** | 65,5 / 85,3 | **75,4** / **59,6** | 85,2 ± 0,6 | 86,7 | 71,0 / 87,8 | 79,4 / 61,9 |
| **CRNN (BiLSTM)** (09) | CNN od zera | 5 | 82,3 ± 0,5 | 83,5 | 71,6 / 79,2 | **75,4** / 57,6 | 87,1 ± 1,3 | 88,6 | 69,1 / 89,4 | 79,3 / 63,0 |
| BEATs zamrożony (`attention`, 10) | AudioSet SSL | 5 | 79,9 ± 1,2 | 81,0 | 60,7 / 82,5 | 71,6 / 53,9 | 91,4 ± 0,4 | 92,0 | 70,1 / 92,6 | 81,3 / 68,2 |
| **BEATs zamrożony (`class_specific`, 10)** | AudioSet SSL | 5 | 79,2 ± 0,6 | 80,2 | 72,7 / 69,3 | 71,0 / 50,8 | 91,4 ± 0,3 | **92,1** | 70,5 / 92,6 | 81,6 / 68,5 |
| BEATs douczany (`attention`, 10) | AudioSet SSL | 3 | 80,4 ± 1,5 | 81,6 | 55,7 / 86,8 | 71,3 / 54,5 | 90,5 ± 1,1 | 91,3 | 74,9 / 92,1 | 83,5 / **70,5** |
| ATST-Frame L12 (`attention`, 11) | AudioSet SSL | 5 | 81,1 ± 0,3 | 81,8 | 75,4 / 72,7 | 74,1 / 54,6 | 90,4 ± 0,7 | 91,1 | 77,1 / 90,0 | 83,5 / 68,6 |
| ATST-Frame L12 (`class_specific`, 11) | AudioSet SSL | 5 | 81,1 ± 1,3 | 82,4 | 75,0 / 73,0 | 74,0 / 54,6 | 90,7 ± 0,5 | 91,5 | 76,7 / 90,4 | **83,6** / 69,0 |
| OPERA-CT (`attention`, 12) | oddechowy SSL | 5 | 65,4 ± 1,1 | 66,0 | 48,1 / 73,9 | 61,0 / 39,4 | 71,5 ± 2,3 | 72,3 | 30,4 / 87,9 | 59,2 / 32,4 |
| OPERA-CT (`class_specific`, 12) | oddechowy SSL | 5 | 64,8 ± 0,8 | 65,3 | 46,4 / 74,6 | 60,5 / 38,6 | 71,4 ± 1,9 | 71,9 | 54,0 / 73,8 | 63,9 / 38,7 |
| **Fuzja mel-CNN + BEATs** | fuzja logitów | 5 | 83,1 ± 1,0 | **84,0** | 65,4 / 83,5 | 74,5 / 57,8 | 91,5 ± 0,5 | **91,9** | 73,4 / 91,5 | 82,4 / 68,6 |
| Fuzja mel-CNN + BEATs + ATST | fuzja logitów | 5 | 83,0 ± 0,8 | 83,6 | 81,2 / 68,5 | 74,9 / 54,6 | 92,0 ± 0,3 | **92,4** | 70,2 / 93,0 | 81,6 / 69,1 |

*Uwaga dodatkowa (notatnik 11–12):* `Fuzja mel-CNN + ATST` osiągnęła `83,9 / 90,7`, natomiast `Fuzja mel-CNN + BEATs + OPERA` `83,8 / 91,9` (waga OPERA na `val` wynosiła jedynie `0,05` dla trzeszczeń i `0,00` dla świstów).

### 3.1a. Ewolucja i ablacja modeli klasycznych (`07` i `07b`: cechy, falki DWT/WPD, PCA i `rhonchi`)

W notatnikach [`07_classical_classification.ipynb`](../../notebooks/07_classical_classification.ipynb) oraz [`07b_normalization_wavelets_experiment.ipynb`](../../notebooks/07b_normalization_wavelets_experiment.ipynb) przeprowadzono pełną ablację reprezentacji klasycznej na wszystkich 3 klasach (`crackles`, `wheezes`, `rhonchi` — maskowane `NA` dla `ICBHI`):

| Wariant klasyczny (`band_rms_soft`) | Model | `crackles` AUC | `wheezes` AUC | `rhonchi` AUC | Śr. test AUC | Śr. ICBHI | Uwaga |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Historyczne `51` cech `_raw` | Gradient boosting | 70,3 | 66,7 | — | — | — | Stary punkt odniesienia (`HF wheezes` `49,9%`) |
| `71` cech (`+20` krótkoczasowych `32 ms`) | Las losowy / GB | 72,6 / 72,5 | 71,8 / 72,6 | 69,6 / 63,0 | 71,34 / 69,35 | 60,6 / 61,6 | Znaczna poprawa `wheezes` (`+5,9 pp` w GB) |
| `55` cech wyłącznie falkowych (`db4`) | RF / Regresja log. | 67,1 / 63,3 | 69,3 / 71,3 | **74,4 / 74,9** | 70,23 / 69,86 | 61,1 / 62,1 | Najwyższe `rhonchi`, 2× mniejsza luka `val→test` |
| `126` cech (`71 + 55 db4`) bez PCA | **Las losowy** / GB / SVM | 72,5 / 73,4 / **73,7** | 72,4 / **75,9** / 74,3 | **72,8** / 67,1 / 62,5 | **72,54** / 72,11 / 70,15 | 61,2 / 62,4 / 63,4 | Istotny zysk falek w każdym modelu (`+1,2` do `+4,1 pp`) |
| `126` cech (`71 + 55 sym5`) bez PCA | Gradient boosting | **73,8** | 75,0 | 67,5 | 72,09 | **64,0** | Potwierdzona niezależność od wyboru falki matki |
| **Kanoniczny `07` (`126` cech `db4`, PCA dla LR/SVM/RF, bez PCA dla GB)** | **GB** / SVM+PCA / LR+PCA / RF+PCA | **73,4** / 72,9 / 67,3 / 67,4 | **75,9** / 72,7 / 68,6 / 70,2 | 67,1 / 63,3 / **71,5** / 69,1 | **72,11** / 69,62 / 69,11 / 68,90 | **62,4** / **63,6** / 60,2 / 60,3 | **GB wygrywa zarówno na `val` (`85,2%`), jak i na `test` (`72,1%`)** |

**Kluczowe wnioski z `07 / 07b`:**
- **Cechy falkowe (`WaveletFeatureExtractor`, `db4`/`sym5`)** istotnie podniosły jakość wszystkich 4 modeli klasycznych względem 71 cech (`GB`: `wheezes +3,26 pp*`, `rhonchi +4,11 pp*`; `SVM`: wszystkie 3 klasy istotnie na plus; `LR`: `rhonchi +6,66 pp*`) oraz wyprowadziły detekcję świstów w `HF_Lung` daleko ponad poziom losowy (`49,9%` na 51 cechach → `59,3%` na 71 cechach → **`65,5%`** w `GB` na 126 cechach; z `agc_soft` i `SVM` aż `68,0%`).
- **Wpływ PCA:** dla `LR` i `SVM` redukcja `126 → 69` składowych (`99%` wariancji) lekko poprawiła `rhonchi` (`+0,42` / `+0,78 pp*`) kosztem `-0,6` do `-1,6 pp` na `crackles`/`wheezes`, natomiast dla `Lasu losowego` ortogonalny obrót PCA wyraźnie zaszkodził (`-2,2` do `-5,1 pp*` względem RF bez PCA `72,54%`), bo niszczy ostre progi podziału na pojedynczych detektorach impulsowych.

### 3.2. Wyniki w rozbiciu na bazy źródłowe (AUC zespołu [%], nagrania oryginalne)

| Model | Crackles `HF_Lung` ($n=1956$) | Crackles `ICBHI` ($n=243$) | Crackles `SPRSound` ($n=1594$) | Wheezes `HF_Lung` ($n=1956$) | Wheezes `ICBHI` ($n=243$) | Wheezes `SPRSound` ($n=1594$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cechy ręczne + falki + Gradient boosting (07, 126 cech) | 70,1 | 58,8 | 77,7 | 65,5 | 74,0 | 83,7 |
| *Historyczny baseline 07: GB (51 cech `_raw`)* | *67,0* | *62,0* | *73,1* | *49,9* | *53,3* | *80,1* |
| **mel-CNN** | **81,5** | 61,1 | 87,7 | 83,8 | 84,1 | 90,4 |
| CRNN (BiLSTM) | 79,6 | 62,6 | 88,5 | 86,4 | 83,1 | 90,3 |
| BEATs zamrożony (`attention`) | 78,2 | 59,1 | 89,0 | 91,7 | 87,0 | 92,0 |
| BEATs zamrożony (`class_specific`) | 76,9 | 60,6 | 89,2 | **91,9** | 86,7 | 92,0 |
| BEATs douczany (`attention`) | 78,0 | 61,8 | 88,9 | 90,6 | **88,9** | 91,5 |
| ATST-Frame L12 (`attention`) | 77,9 | **65,3** | 89,0 | 89,8 | 88,2 | 91,4 |
| ATST-Frame L12 (`class_specific`) | 78,7 | 61,6 | 89,0 | 90,5 | 87,7 | 91,7 |
| OPERA-CT (`attention`) | 61,9 | 59,9 | 67,4 | 63,4 | 63,5 | 81,0 |
| OPERA-CT (`class_specific`) | 62,4 | 60,6 | 65,9 | 62,3 | 64,8 | 81,2 |
| **Fuzja mel-CNN + BEATs** | **81,8** | 60,8 | 89,7 | 91,3 | 87,9 | 92,2 |
| Fuzja mel-CNN + BEATs + ATST | 80,6 | 63,2 | **90,4** | **91,9** | 88,6 | **92,3** |

**Obserwacje domenowe:**
- **Ekstremalny spadek generalizacji cech globalnych na HF\_Lung i ICBHI:** dla Gradient Boostingu AUC spada z `val` na `test` dramatycznie w `HF_Lung` (świsty `78,3 → 49,9`, czyli poziom losowy!; trzeszczenia `80,5 → 67,0`) i w `ICBHI` (`71,0 → 53,3` dla świstów), podczas gdy na jednorodnym sprzętowo `SPRSound` wynik rośnie (`76,2 → 80,1`). Wynika to z dryfu czasowo-sprzętowego w `HF_Lung` i braku reprezentacji czasowo-częstotliwościowej.
- **Trzeszczenia w `ICBHI` (`59–65%` AUC)** są najtrudniejsze dla wszystkich architektur (mała próba testowa `n = 243`, silna heterogeniczność 4 przetworników, wysokie przesterowanie).
- **Największa przewaga transformerów AudioSet** występuje w świstach na `HF_Lung` (**`91,9%` vs `83,8%`** dla `mel-CNN`, tj. `+8,1 pp`).
- **Kontrola przecieku dla OPERA-CT:** mimo że OPERA-CT mogła widzieć bez etykiet fragmenty `ICBHI` i `HF_Lung` podczas uczenia wstępnego, na całkowicie czystym zbiorze `SPRSound` (`67,4 / 81,0`) wypada równie słabo względem `BEATs` (`89,0 / 92,0`) i `mel-CNN` (`87,7 / 90,4`). Potwierdza to dodatkowo **sonda liniowa** (regresja logistyczna `C = 0,05` na średniej i SD wektorów po czasie, `n_train = 5000`): OPERA-CT `61,4 / 69,5` (SPR: `68,6 / 75,4`) wobec BEATs `72,4 / 86,1` (SPR: `83,6 / 87,8`) i ATST-Frame `74,6 / 81,5` (SPR: `83,0 / 87,3`) — słabość leży w samej reprezentacji kontrastowej (uczenie niezmienniczości między fragmentami nagrania usuwa wrażliwość na lokalne epizody szmerów).

---

## 4. Istotność statystyczna różnic (bootstrap parowany, $N = 2\,000$, 95% CI)

| Model | $\Delta\text{AUC}$ Crackles vs `mel-CNN` (`84,1`) [pp] | 95% CI | Istotna? | $\Delta\text{AUC}$ Wheezes vs `BEATs zamr. class_specific` (`92,1`) [pp] | 95% CI | Istotna? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cechy ręczne + Gradient boosting | `-13,82` | `[-15,87; -11,85]` | **tak** | `-25,39` | `[-27,26; -23,41]` | **tak** |
| mel-CNN | `0,00` *(ref.)* | — | — | `-5,39` | `[-6,59; -4,17]` | **tak** |
| CRNN (BiLSTM) | `-0,58` | `[-1,29; +0,12]` | **nie** | `-3,52` | `[-4,51; -2,57]` | **tak** |
| BEATs zamrożony (`attention`) | `-3,09` | `[-4,59; -1,66]` | **tak** | `-0,10` | `[-0,32; +0,13]` | **nie** |
| BEATs zamrożony (`class_specific`) | `-3,93` | `[-5,43; -2,42]` | **tak** | `0,00` *(ref.)* | — | — |
| BEATs douczany (`attention`) | `-2,53` | `[-3,89; -1,18]` | **tak** | `-0,78` | `[-1,52; -0,06]` | **tak** |
| ATST-Frame L12 (`attention`) | `-2,24` | `[-3,65; -0,91]` | **tak** | `-1,04` | `[-1,75; -0,30]` | **tak** |
| ATST-Frame L12 (`class_specific`) | `-1,67` | `[-2,94; -0,39]` | **tak** | `-0,61` | `[-1,30; +0,13]` | **nie** |
| OPERA-CT (`attention`) | `-18,14` | `[-20,25; -16,11]` | **tak** | `-19,80` | `[-21,69; -17,87]` | **tak** |
| OPERA-CT (`class_specific`) | `-18,82` | `[-20,88; -16,80]` | **tak** | `-20,21` | `[-22,07; -18,22]` | **tak** |
| **Fuzja mel-CNN + BEATs** | **`-0,09`** | `[-1,08; +0,84]` | **nie** | **`-0,18`** | `[-0,54; +0,19]` | **nie** |
| Fuzja mel-CNN + BEATs + ATST | `-0,49` | `[-1,67; +0,63]` | **nie** | `+0,22` | `[-0,11; +0,59]` | **nie** |

*Dodatkowe porównania parowe:*
- `CRNN` vs `mel-CNN` (bez odszumiania): świsty **`+1,87 pp`** (`[+0,92; +2,76]`, **istotna**, 4/5 ziaren dodatnie); trzeszczenia `-0,58 pp` (nieistotna).
- `ATST-Frame (class_specific, 40 ms)` vs `BEATs zamr. (attention, 160 ms)`: trzeszczenia **`+1,43 pp`** (`[+0,21; +2,71]`, **istotna** — 4× gęstsza ramka częściowo domyka lukę, ale nie dogania `mel-CNN`); świsty `-0,51 pp` (nieistotna).

---

## 5. Ablacja wpływu neuronowego odszumiania (`ΔAUC [pp]` = odszumione − oryginalne)

Odszumiacze trenowane wyłącznie na zbiorze uczącym (szczegóły w [`../preprocessing/audio_preprocessing_summary.md`](../preprocessing/audio_preprocessing_summary.md)). Gwiazdka `*` oznacza różnicę istotną statystycznie (95% CI z bootstrapu parowanego nie zawiera zera).

| Model | `crackles` Wave-U-Net | `crackles` MANNER | `crackles` CMGAN | `wheezes` Wave-U-Net | `wheezes` MANNER | `wheezes` CMGAN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **mel-CNN** | `-1,49*` | `-0,28` | `-0,92*` | `+1,14*` | `+0,63` | `+0,92*` |
| **CRNN (BiLSTM)** | `-0,84*` | `-0,15` | `+0,70*` | `+0,50` | `-0,76*` | `-0,33` |
| **BEATs zamr. (`attention`)** | `-0,33` | `+1,36*` | `+0,50` | `-0,70*` | `-0,55*` | `-0,58*` |
| **BEATs zamr. (`class_specific`)** | `+1,20*` | `+1,31*` | `+0,61*` | `-0,92*` | `-0,84*` | `-0,62*` |
| **BEATs douczany (`attention`)** | **`+1,01*`** | `+0,62` | `+0,43` | **`+0,80*`** | `+0,39` | `-0,18` |
| **ATST-Frame (`attention`)** | `-0,72` | `-0,37` | `-0,03` | `-1,34*` | `-0,45` | `-0,57*` |
| **ATST-Frame (`class_specific`)** | `+0,33` | `-0,04` | `+0,49*` | `-1,17*` | `-0,98*` | `-0,88*` |
| **OPERA-CT (`attention`)** | `+1,83*` | `+0,06` | `+0,62` | `-3,19*` | `-1,41*` | `-2,38*` |
| **OPERA-CT (`class_specific`)** | `+1,25` | `-0,18` | `-0,00` | `-2,46*` | `-1,36*` | `-1,77*` |

**Kluczowa interpretacja ablacji odszumiania:**
1. **Efekt o rząd wielkości mniejszy niż dobór architektury:** poza słabym OPERA-CT zmiany mieszczą się w przedziale **`±1,5 pp`**, podczas gdy wybór architektury zmienia AUC o `5–25 pp`.
2. **Brak przełożenia SI-SDR → AUC:** CMGAN wyraźnie wygrał metrykę SI-SDR (`+8,53 dB` vs `+5,87 dB` dla Wave-U-Net), ale w zadaniu klasyfikacji nie jest systematycznie lepszy od Wave-U-Net ani MANNER.
3. **Przeciwstawny wpływ w zależności od architektury i klasy:**
   - W `mel-CNN` odszumianie wygładza krótkie impulsy trzeszczeń (strata do `-1,49 pp`), ale odsłania tonalne świsty (zysk do `+1,14 pp`).
   - W zamrożonych transformerach AudioSet (`BEATs`, `ATST-Frame`) modyfikacja widma przez odszumiacz powoduje systematyczną stratę na świstach (`-0,45` do `-1,34 pp`, istotną w 11 z 12 kombinacji).
   - **Wyjątek pozytywny — `BEATs` douczany na audio odszumionym:** adaptacja wag enkodera eliminuje stratę i z `Wave-U-Net` poprawia obie klasy jednocześnie (`+1,01 pp` crackles → `82,6%` oraz `+0,80 pp` wheezes → `92,1%`, oba istotne).

---

## 6. Synteza wniosków badawczych i ograniczeń (wsad do Rozdz. 4 `ch:modele` i Rozdz. 5 `ch:podsumowanie`)

1. **Konieczność reprezentacji czasowo-częstotliwościowej (mimo istotnego postępu cech falkowych):** wzbogacenie cech klasycznych o 20 deskryptorów krótkoczasowych i 55 cech falkowych DWT/WPD podniosło najlepszy model klasyczny (`Gradient boosting` na 126 cechach) z `70,3 / 66,7%` aż do **`73,4 / 75,9%` AUC** (`rhonchi`: `67,1%` w GB, `71,5%` w LR+PCA) i wyprowadziło `HF_Lung wheezes` z poziomu losowego (`49,9% → 65,5%`). Nadal jednak traci on **`10,7 pp`** do `mel-CNN` na trzeszczeniach (`84,1%`) i **`16,2 pp`** do `BEATs` na świstach (`92,1%`), ponieważ agregacja po 15–20 s nagrania nie zastępuje lokalizacji czasowo-częstotliwościowej w spektrogramie.
2. **Komplementarność architektur według charakteru fizycznego szmeru:**
   - **Trzeszczenia (impulsowe, krótkie):** wygrywają lekkie sieci splotowe uczone od zera na `4 kHz` (`mel-CNN` `84,1%`, `CRNN` `83,5%` — nieodróżnialne statystycznie); wszystkie transformery AudioSet przegrywają istotnie o `1,7–3,9 pp`, choć 4× gęstsza ramka (`ATST-Frame` `40 ms` + głowica Top-K) częściowo zmniejsza stratę.
   - **Świsty (tonalne, długotrwałe):** wygrywają wielkoskalowe transformery z AudioSet (`BEATs` `92,1%`, `ATST-Frame` `91,5%`, o `4,4–5,4 pp` lepiej od `mel-CNN`). Dodanie warstwy `BiLSTM` w `CRNN` daje `+1,9 pp` względem `mel-CNN`, ale nie domyka luki do transformerów.
3. **Cel uczenia wstępnego i skala ważniejsze niż sama zgodność domeny:** kontrastowy model oddechowy `OPERA-CT` (`27,5 M`, `~400 h`) przegrywa o `15–20 pp` z modelami AudioSet (`85–90 M`, `~5000 h`) z celem maskowanego odtwarzania/predykcji lokalnych fragmentów.
4. **Rekomendowany system docelowy:** prosta **fuzja `mel-CNN + BEATs` (`84,0%` trzeszczenia / `91,9%` świsty)** jako jedyny dwuskładnikowy system jest statystycznie nieodróżnialna od najlepszego pojedynczego modelu w **obu klasach jednocześnie** (`-0,09 pp` i `-0,18 pp`, obie nieistotne).
5. **Główne ograniczenia do jawnego wskazania w pracy:**
   - etykiety wyłącznie na poziomie całego nagrania (brak lokalizacji czasowej zdarzeń i pominięcie klasy `rhonchi` w treningu `07–12` z powodu strukturalnego braku w ICBHI),
   - brak ablacji `AudioPreprocessor` (HP `80 Hz` + pasmo `100–400 Hz`) wewnątrz klasyfikatorów `07–12` (szczegóły w [`../preprocessing/audio_preprocessing_summary.md`](../preprocessing/audio_preprocessing_summary.md)),
   - nadpróbkowanie `4 → 16 kHz` dla transformerów pozostawia puste pasmo `2–8 kHz`,
   - wspólny zbiór walidacyjny do wyboru epok, progów Youdena i wag fuzji oraz bootstrap na poziomie nagrań (a nie pacjentów).
