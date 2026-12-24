# Esencja EDA 04 · Zbiór zintegrowany (ICBHI 2017 · HF_Lung_V1 · SPRSound)

> **Własność SSOT (`ownership-matrix.md`):** **Rozdział 3 (`ch:preprocessing`)** — `tekst/preprocessing/05_synteza_jednolitego.tex` (`sec:eda_jednolity`) oraz ewaluacja normalizacji dla `tekst/preprocessing/04_normalizacja.tex` (`sec:normalizacja`). **Nie powtarzać w Rozdziale 2 (`ch:zbiory`)**, który opisuje wyłącznie surowe bazy osobno (`01–03`).  
> **Powiązane raporty zbiorcze:** [`../preprocessing/audio_preprocessing_summary.md`](../preprocessing/audio_preprocessing_summary.md) (pełny raport „podgłaszania” i odszumiania), [`../models/classification_models_summary.md`](../models/classification_models_summary.md) (klasyfikatory — Rozdz. 4).  
> **Źródło analizy:** [`notebooks/04_merge_datasets.ipynb`](../../notebooks/04_merge_datasets.ipynb)  
> **Eksport figur PDF:** `reports/figures/04_merged/` (21 plików wektorowych PDF, fonty Type 42)  
> **Jednostka analizy:** Całe nagrania osłuchowe ($n = 17\,022$ nagrań, $66{,}35\text{ h}$ audio) — **świadoma rezygnacja z segmentacji na cykle oddechowe**  
> **Częstotliwość referencyjna i standaryzacja:** $4\,000\text{ Hz}$ (`resample_poly`) oraz kanoniczny `AudioPreprocessor` — **`soft band rms`** (`f_hp=80`, `f_low=100`, `f_high=400`, `target_rms=0.05`, gładki limiter $C^1$ `tanh` `soft_knee=0.3 → ceiling=0.99`)  
> **Status i reprodukowalność:** Analiza eksploracyjna i walidacja potoku integracji (`src/dataset.py`, `src/data_pipeline.py`, `src/audio.py`; surowe dane *read-only*, `seed = 42`, rewizja Git `a693c86`, Python `3.12.16`, `numpy==2.5.2`, `pandas==3.0.5`, `scipy==1.18.1`, `statsmodels==0.15.0`)

---

## Synteza merytoryczna (do rozdziału o integracji i wstępnym przetwarzaniu danych w pracy inżynierskiej)

Zintegrowany zbiór projektowy łączy trzy otwarte, komplementarne korpusy dźwięków oddechowych w jednorodny zasób liczący **17 022 pełnych nagrań osłuchowych** (**`66,35 h`** dźwięku mono): szpitalny korpus dorosłych **`HF_Lung_V1`** (`9 765` nagrań, `57,37%` liczebności / `40,69 h`, `61,33%` czasu audio), pediatryczny **`SPRSound 2022–2025`** (`6 337` nagrań, `37,23%` / `20,17 h`, `30,40%` czasu) oraz kliniczny **`ICBHI 2017`** (`920` nagrań, `5,40%` / `5,49 h`, `8,27%` czasu). Różnica między udziałem w liczbie plików a udziałem w czasie trwania wynika z trzech rozłącznych reżimów czasowych: stałych okien `15,00 s` w `HF_Lung_V1`, bimodalnych nagrań `9,22 s` i `15,36 s` w `SPRSound` (`2,34–15,36 s`) oraz długich nagrań `ICBHI` (mediana `20,00 s`, ogon do `86,20 s`, średnia całego korpusu $14{,}03 \pm 3{,}63\text{ s}$). Przy modelowaniu okienkowym (np. stałe okna `4–5 s`) rzeczywisty wkład baz odpowiada więc ich udziałowi **czasowemu**, a nie liczbie plików.

**Audyt integralności technicznej i fizyczne uzasadnienie potoku `4 kHz + HP 80 Hz`:** Wszystkie `17 022` pliki są jednokanałowe (`16 230 PCM_16`, `792 PCM_24`), wolne od nagrań bliskich ciszy (`0 / 17 022`) oraz **pozbawione duplikatów binarnych SHA-256 między bazami** (jedyny dokładny duplikat w całym korpusie występuje wewnątrz `SPRSound`). Przesterowanie (`|x| ≥ 0,99`) obejmuje `2 793` nagrania (`16,41%`: `56,74%` w `ICBHI`, `21,15%` w `6 337` zaadnotowanych plikach `SPRSound` — wobec `20,80%` przy uwzględnieniu `230` plików `Poor Quality` w `03_sprsound_summary.md` — oraz `9,53%` w `HF_Lung_V1`) i jest silnie związane ze sprzętem ($V = 0{,}332$, $p_{\text{FDR}} < 0{,}001$), lecz nie wykazuje globalnego skrótu z etykietą `Any anomaly` ($V = 0{,}006$, $p_{\text{FDR}} = 0{,}4315$). Składowa stała `|DC| > 0,01` dotyczy wyłącznie `29` nagrań z `ICBHI` (maks. `0,1901`). Analiza gęstości widmowej mocy (Welch PSD na natywnym próbkowaniu `4 / 8 / 10 / 44,1 kHz`) dostarcza dwóch kluczowych dowodów inżynierskich:
1. **Bezstratność przepróbkowania do `4 000 Hz`:** We wszystkich 6 urządzeniach (w tym `AKG C417L` i `Meditron` nagrywanych w `44,1 kHz`) powyżej częstotliwości Nyquista `2 000 Hz` leży medianowo **`≤ 0,01%` energii**.
2. **Konieczność filtracji górnoprzepustowej `f_hp = 80 Hz`:** Udział energii `< 80 Hz` różni się **34-krotnie** między przetwornikami — od **`2,87%`** w `Yunting Model II` (wbudowany filtr HP) i **`17,45%`** w `3M Littmann 3200`, przez **`60,61%`** w `HF-Type-1`, aż po **`93,40%–98,61%`** w `AKGC417L`, `LittC2SE` i `Meditronie`.

**Kluczowe ujednolicenia schematu w `src/dataset.py` i `src/data_pipeline.py`:**
1. **Zachowanie strukturalnych braków `rhonchi` (`pd.NA` $\neq 0$):** Ponieważ w `ICBHI 2017` furczenia (*rhonchi*) nie były adnotowane (mimo `86,2%` udziału nagrań POChP), zastępowanie braków zerem wprowadzało do **`920` niezweryfikowanych fałszywych negatywów**, zaniżając częstość `rhonchi` z **`8,18%` (`1 317 / 16 102`, `pos_weight = 11,23`)** do pozornych `7,74%` (`pos_weight = 11,92`). W zaktualizowanym potoku wszystkie kolumny etykiet przechowywane są w typie nullable `boolean` (`True` / `False` / `<NA>`), zachowywanym także podczas serializacji Parquet — w treningu wieloetykietowym składowa `rhonchi` funkcji straty (`BCEWithLogitsLoss`) powinna być maskowana dla rekordów z `pd.NA`.
2. **Poprawna standaryzacja sprzętu i lokalizacji osłuchu:** W `transform_hf` kod `steth` zmapowano zgodnie z dokumentacją `HF_Lung_V1` na **`Litt3200`** (*3M Littmann 3200*), dzięki czemu jest to jedyny przetwornik łączący dwie bazy (`4 504` nagrania `HF_Lung_V1` + `60` nagrań `ICBHI` = `4 564`, `26,81%`), przy `0` brakach w `recording_equipment`. W `chest_location` zachowano `4 504` strukturalnych braków (`26,46%`, 100% `Litt3200` z `HF_Lung_V1`), zmapowano punkty `L1–L8` i `p1–p4` na wspólne rejony anatomiczne (z wyraźną symetrią lewo–prawo) oraz wydzielono rzadkie `p5–p8` (`57` nagrań, `0,33%`) jako `Other`.
3. **Zestawienie szmerów dodatkowych ciągłych (`CAS`) i nieciągłych (`DAS`):** Zgodnie z taksonomią Bohadana i in. (*N. Engl. J. Med.* 2014 [1]) potok wyznacza kolumny **`das`** (`crackles`) oraz **`cas`** (`wheezes | rhonchi`) w **logice trójwartościowej Kleene'a** (`True | <NA> = True` dla `336` nagrań ICBHI ze świstami; `False | <NA> = <NA>` dla `584` nagrań ICBHI bez świstów).

**Profil klasyfikacji (binarnej, wieloetykietowej i CAS/DAS):** Fuzja trzech silnie niezbalansowanych baz (`ICBHI` `68,8%`, `HF_Lung` `61,0%`, `SPRSound` `28,3%`) daje w zadaniu **binarnym (`Normal` vs `Abnormal`)** niemal idealny balans **`49,25%`** (`8 383 / 17 022`, `pos_weight = 1,03`). W taksonomii **`CAS / DAS`** obie klasy nadrzędne są również niemal równo zbalansowane (**`DAS = 30,69%`**, `pw = 2,26`; **`CAS = 29,05%`**, `pw = 2,44` wśród `16 438` rozstrzygniętych) i statystycznie niemal ortogonalne (`CAS & DAS = 8,78%`, `Jaccard = 0,183`, $\varphi = +0{,}034$ w podzbiorze `HF_Lung + SPRSound`). Co kluczowe, **aż `21,36%` nagrań `CAS` (`948 / 4 439`) stanowią wyłącznie furczenia bez towarzyszących świstów** (`70,33%` same świsty, `8,31%` współwystępowanie), co empirycznie dowodzi, że pomijanie lub zerowanie `rhonchi` traci ponad piątą część szmerów ciągłych. Dodatkowo populacja dorosłych (`HF_Lung_V1`: `CAS 37,88% > DAS 35,27%`) wyraźnie kontrastuje z pediatrią (`SPRSound`: `DAS 20,21% > CAS 11,68%`, $V = 0{,}286$ dla `CAS` vs $V = 0{,}161$ dla `DAS`). Po kontroli domeny nagrania `Tylko CAS` wykazują w obu bazach istotnie wyższe `ZCR`, środek ciężkości i `Rolloff` ($p_{\text{FDR}} < 0{,}001$), a w `SPRSound` niższy `Crest Factor` ($r_{\text{rb}} = -0{,}258$, zgodny z ciągłą obwiednią świstów wobec impulsowych trzeszczeń).

**Ilościowa ewaluacja `AudioPreprocessor` (`soft band rms`), splątanie domenowe i audyt podziału `train/test`:** W połączonym zbiorze występuje niemal 1:1 splątanie `baza × sprzęt` ($V = 0{,}982$, $p_{\text{FDR}} < 0{,}001$), a na surowych danych generuje ono **efekt Simpsona w głośności (`RMS`)**: globalnie nagrania patologiczne wydają się niemal dwukrotnie głośniejsze (`0,0195` vs `0,0107`, $r_{\text{rb}} = +0{,}384$), choć jest to w dużej mierze artefakt 21,6-krotnej różnicy głośności między `AKGC417L` (`0,1812`) a `Yunting` (`0,0084`). Zastosowanie kanonicznego `AudioPreprocessor` (`soft band rms`: HP `80 Hz` + wyrównanie `P30–P85` RMS w paśmie `100–400 Hz` do `target_rms = 0,05` + gładki limiter $C^1$ `tanh` z kolanem `soft_knee = 0,3` do `0,99` zamiast twardego `clip`):
- **kompresuje rozpiętość median RMS między 6 urządzeniami z `21,57×` do `1,33×`** (`0,0760–0,1011`, mediana korpusu `0,0891`), silnie redukuje efekt sprzętu dla RMS ($\eta^2: 0{,}5109 \to 0{,}2214$, $\varepsilon^2: 0{,}3436 \to 0{,}2934$) oraz zachowuje dynamikę impulsów trzeszczeń (`Crest Factor` mediana `10,45`, outliery spadają z `5,3%` do **`0,1%`** przy skośności **`+0,09`**, $\varepsilon^2$ sprzętu `0,5444 → 0,3661`),
- **znosi zależność RMS od patologii w `ICBHI`** ($r_{\text{rb}}: +0{,}184 \to +0{,}026$, $p = 0{,}532$), redukuje ją **3,6-krotnie w `SPRSound`** (`+0,203 → +0,056`) oraz wyraźnie w `HF_Lung_V1` (`+0,278 → +0,175`) i w całym korpusie (`+0,384 → +0,272`),
- **ujawnia jednocześnie granice samej normalizacji głośności:** po usunięciu wspólnego artefaktu `< 80 Hz` cechy widmowe zachowują silną sygnaturę przetwornika ($\varepsilon^2 \approx 0{,}71\text{--}0{,}74$), wynikającą m.in. ze sprzętowego tłumienia `> 400 Hz` w `Yunting Model II`. Równocześnie domyślny podział `train/test` (`13 229 / 3 793`) wykazuje dryf etykiet (`Any anomaly`: `51,65% → 40,86%`, `DAS`: `33,37% → 21,33%`, $V = 0{,}090\text{--}0{,}109$).

---

## Zestawienie kluczowych statystyk i testów

### A. Struktura źródeł i audyt integralności technicznej WAV ($n = 17\,022$)

| Baza źródłowa | Nagrania ($n$) | Udział nagrań | Czas audio [h] | Udział czasu | Mediana (zakres) [s] | Natywne SR [Hz] | Przesterowanie | `\|DC\| > 0,01` | Med. `< 80 Hz` | Med. `> 2 kHz` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HF_Lung_V1`** | 9 765 | 57,37% | 40,69 | 61,33% | 15,00 (`15,00–15,00`) | `4 000` | 9,53% | 0 | 37,71% | 0,0000% |
| **`SPRSound`** | 6 337 | 37,23% | 20,17 | 30,40% | 9,22 (`2,34–15,36`) | `8 000` | 21,15% | 0 | 2,87% | 0,0001% |
| **`ICBHI 2017`** | 920 | 5,40% | 5,49 | 8,27% | 20,00 (`7,86–86,20`) | `4k / 10k / 44,1k` | 56,74% | 29 | 94,32% | 0,0037% |
| **Razem** | **17 022** | **100,0%** | **66,35** | **100,0%** | **15,00 (`2,34–86,20`)** | `4k–44,1k` | **16,41%** (`2 793`) | **29** | — | **`≤ 0,01%`** |

### B. Profil celu ML — klasyfikacja binarna, wieloetykietowa i taksonomia CAS/DAS

| Zadanie / Etykieta | Pozytywne ($k$) | Mianownik ($n$) | Braki (`NA`) | Udział [%] | 95% CI Wilsona | `pos_weight` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Binarne: `Any observed anomaly`** | **8 383** | 17 022 | 0 | **49,25%** | `[48,50%; 50,00%]` | **1,03** |
| Multi-label: `Trzeszczenia` (`crackles`) | 5 224 | 17 022 | 0 | **30,69%** | `[30,00%; 31,39%]` | **2,26** |
| Multi-label: `Świsty + stridor` (`wheezes`) | 3 827 | 17 022 | 0 | **22,48%** | `[21,86%; 23,12%]` | **3,45** |
| Multi-label: `Furczenia` (`rhonchi`) | 1 317 | **16 102** | **920** (ICBHI) | **8,18%** | `[7,77%; 8,61%]` | **11,23** |
| Multi-label: Współwystępowanie ($\ge 2$ z 3) | 1 916 | 17 022 | 0 | 11,26% | `[10,79%; 11,74%]` | 7,88 |
| **Taksonomia: `DAS` (nieciągłe)** | **5 224** | 17 022 | 0 | **30,69%** | `[30,00%; 31,39%]` | **2,26** |
| **Taksonomia: `CAS` (ciągłe, logika Kleene'a)** | **4 775** | **16 438** | **584** (ICBHI) | **29,05%** | `[28,36%; 29,75%]` | **2,44** |
| Taksonomia (`HF_Lung + SPR`, $n = 16\,102$): `CAS & DAS` | 1 414 | 16 102 | 0 | 8,78% | `[8,35%; 9,23%]` | 10,39 |

- **Współwystępowanie par (na parach bez `NA`):** `crackles × wheezes`: $k = 1\,384$ (`8,13%`, `Jaccard = 0,1805`, $\varphi = +0{,}0639$); `wheezes × rhonchi`: $k = 369$ (`2,29%`, `Jaccard = 0,0831`, $\varphi = +0{,}0459$); `crackles × rhonchi`: $k = 301$ (`1,87%`, `Jaccard = 0,0524`, $\varphi = -0{,}0425$); `DAS × CAS` (`n = 16 102`): $k = 1\,414$ (`8,78%`, `Jaccard = 0,1825`, $\varphi = +0{,}0340$).
- **Struktura 4-klasowa (`HF_Lung + SPRSound`, $n = 16\,102$):** `Normal` `8 352` (`51,87%`), `Tylko DAS` `3 311` (`20,56%`), `Tylko CAS` `3 025` (`18,79%`), `CAS & DAS` `1 414` (`8,78%`). Wśród `4 439` nagrań `CAS`: `Tylko świsty` `3 122` (`70,33%`), **`Tylko furczenia` `948` (`21,36%`)**, `Świsty + furczenia` `369` (`8,31%`).

### C. Cechy akustyczne (4 kHz) — przed vs po `AudioPreprocessor` (`soft band rms`) oraz redukcja efektu sprzętu ($n = 17\,022$)

| Cecha akustyczna | Mediana (IQR) PRZED | Outliery IQR PRZED | Mediana (IQR) PO | Outliery IQR PO | Skośność (`przed → po`) | $\eta^2$ sprzęt (`przed → po`) | $\varepsilon^2$ sprzęt (`przed → po`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wartość skuteczna RMS** | 0,0145 (0,0204) | 1 768 (10,4%) | **0,0891 (0,0309)** | **552 (3,2%)** | `5,10 → 1,82` | **`0,5109 → 0,2214`** | **`0,3436 → 0,2934`** |
| Współczynnik ZCR | 0,0830 (0,0503) | 1 275 (7,5%) | 0,1441 (0,1218) | 316 (1,9%) | `2,18 → 1,25` | `0,3575 → 0,5641` | `0,4042 → 0,7098` |
| Współczynnik szczytu (CF) | 22,49 (31,96) | 895 (5,3%) | **10,45 (3,61)** | **14 (0,1%)** | **`1,85 → +0,09`** | `0,3766 → 0,3611` | **`0,5444 → 0,3661`** |
| Centroid widmowy [Hz] | 249,17 (217,80) | 214 (1,3%) | 420,05 (318,61) | 20 (0,1%) | `1,05 → 0,48` | `0,5526 → 0,7042` | `0,6181 → 0,7336` |
| Szerokość pasma [Hz] | 317,62 (272,48) | 0 (0,0%) | 363,32 (271,77) | 0 (0,0%) | `0,05 → -0,22` | `0,7980 → 0,8407` | `0,7408 → 0,7191` |
| Częstotliwość spadkowa [Hz] | 490,95 (558,01) | 0 (0,0%) | 758,85 (673,85) | 0 (0,0%) | `0,69 → 0,23` | `0,6323 → 0,7530` | `0,6810 → 0,7337` |
| Płaskość widma (SFM) | 0,0048 (0,0320) | 1 492 (8,8%) | 0,0259 (0,0635) | 617 (3,6%) | `2,54 → 1,82` | `0,3886 → 0,4438` | `0,7442 → 0,7351` |

### D. Mediana RMS według sprzętu nagrywającego i redukcja efektu Simpsona (`soft band rms`)

| Urządzenie (`recording_equipment`) | $n$ | Udział [%] | Mediana `< 80 Hz` | Mediana RMS PRZED (IQR) | Mediana RMS PO (IQR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `AKG C417L Microphone` (ICBHI) | 646 | 3,80% | 93,40% | 0,1812 (0,1814) | 0,0776 (0,0183) |
| `WelchAllyn Meditron` (ICBHI) | 127 | 0,75% | 98,61% | 0,0766 (0,2002) | 0,0951 (0,0209) |
| `3M Littmann Classic II SE` (ICBHI) | 87 | 0,51% | 98,57% | 0,0764 (0,1019) | 0,0760 (0,0154) |
| `HF-Type-1 Device` (HF_Lung) | 5 261 | 30,91% | 60,61% | 0,0256 (0,0307) | 0,1011 (0,0333) |
| `3M Littmann 3200` (HF_Lung + ICBHI) | 4 564 | 26,81% | 17,45% | 0,0138 (0,0126) | 0,0997 (0,0313) |
| `Yunting Model II` (SPRSound) | 6 337 | 37,23% | 2,87% | 0,0084 (0,0105) | 0,0773 (0,0176) |
| **Rozpiętość median (max / min)** | — | — | **34,4×** | **21,57×** | **1,33×** |

### E. Kluczowe testy kontyngencji i audyt podziału `train/test` (`13 229` vs `3 793`)

| Zależność | $n$ | $\chi^2$ | $df$ | $p_{\text{FDR}}$ | V Craméra | Interpretacja |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baza źródłowa × Sprzęt nagrywający** | 17 022 | 32 845,25 | 10 | $< 0{,}001$ | **0,982** | Niemal 1:1 splątanie (tylko `Litt3200` wspólne) |
| **Sprzęt nagrywający × Lokalizacja** | 17 022 | 29 551,40 | 40 | $< 0{,}001$ | **0,589** | 100% `Brak` z `Litt3200` (`HF_Lung`), `Tc` z `ICBHI` |
| Przesterowanie (`\|x\|≥0,99`) × Sprzęt | 17 022 | 1 877,06 | 5 | $< 0{,}001$ | **0,332** | Silny efekt sprzętowy, brak skrótu z `Any` ($V = 0{,}006$) |
| Baza (`HF_Lung` vs `SPRSound`) × `CAS` | 16 102 | 1 320,09 | 1 | $< 0{,}001$ | **0,286** | Dorośli `37,9%` vs dzieci `11,7%` (silniejsze niż `DAS`: `0,161`) |
| Split (`train`/`test`) × `Any anomaly` | 17 022 | 136,80 | 1 | $< 0{,}001$ | **0,090** | Dryf `51,65%` (`train`) → `40,86%` (`test`) |
| Split (`train`/`test`) × `DAS` (`crackles`) | 17 022 | 200,49 | 1 | $< 0{,}001$ | **0,109** | Dryf `33,37%` (`train`) → `21,33%` (`test`) |
| Split (`train`/`test`) × `Furczenia` (bez NA) | 16 102 | 3,54 | 1 | `0,0597` | 0,015 | Brak istotnego dryfu (`7,96%` vs `8,96%`) |

---

## Rekomendacje inżynierskie i ograniczenia analizy

1. **Funkcja straty i maskowanie `pd.NA`:** W treningu wieloetykietowym (`crackles`, `wheezes`, `rhonchi`) oraz wariancie `DAS/CAS` należy stosować `BCEWithLogitsLoss(reduction="none")` przemnożoną przez binarną maskę `~y.isna()` oraz rekomendowane wagi `pos_weight` (`2,26` / `3,45` / `11,23`, lub `2,26` / `2,44` dla `DAS` / `CAS`).
2. **Przeciwdziałanie skrótom widmowym (*domain shortcut*):** Ponieważ `AudioPreprocessor` wyrównuje poziom głośności (`21,57× → 1,33×`), ale nie usuwa charakterystyki częstotliwościowej przetworników powyżej `80 Hz` ($\varepsilon^2 \approx 0{,}71\text{--}0{,}73$), sieć operująca na Mel-spektrogramach powinna stosować dodatkowo **normalizację per nagranie (CMVN / instance norm)** oraz augmentacje częstotliwościowe (`SpecAugment`, losowe filtry korekcyjne).
3. **Protokół ewaluacji wobec dryfu `train/test`:** Ze względu na `10,8`-punktowy spadek częstości anomalii w zbiorze testowym oraz obecność `387` nagrań `SPRSound` bez `patient_id` i `76` sesji `HF-Type-1`, wyniki modeli należy raportować **zarówno globalnie, jak i osobno dla każdej z trzech baz** (metryki niezależne od bazowej częstości: *AUROC*, *PR-AUC*, *macro-F1*).

---

## Rekomendowane figury PDF do pracy (`reports/figures/04_merged/`)

1. `dataset_source_composition.pdf` — udział 3 baz w liczbie nagrań (`17 022`) vs łącznym czasie audio (`66,35 h`).
2. `band_energy_by_equipment.pdf` — profil energetyczny 6 przetworników (twardy dowód na `4 kHz` oraz `HP 80 Hz`).
3. `recording_duration_merged.pdf` — trzy rozłączne reżimy długości nagrań (histogram + ECDF).
4. `pathology_combinations_and_phi.pdf` — kombinacje 3 etykiet (`n = 16 102`) i macierz korelacji $\varphi$ (bez braków `NA`).
5. `cas_das_overview.pdf` oraz `cas_das_by_source_and_location.pdf` — taksonomia 4-klasowa CAS/DAS, rola izolowanych furczeń (`21,4%` CAS) i porównanie dorosłych vs pediatrii (95% CI Wilsona).
6. `confounding_source_equipment_location.pdf` oraz `equipment_pathology_rates.pdf` — splątanie domeny ze sprzętem ($V = 0{,}982$) i częstości patologii wg przetwornika.
7. `rms_by_equipment_raw.pdf`, `rms_by_equipment_preprocessed.pdf`, `domain_shift_before_after.pdf`, `waveform_mel_before_after.pdf`, `spectral_flatness_preprocessed.pdf`, `spearman_corr_preprocessed.pdf`, `psd_equipment_raw_vs_preprocessed.pdf`, `psd_cas_das_preprocessed.pdf`, `simpson_paradox_rms_raw.pdf` oraz `rms_vs_pathology_before_after.pdf` — kompletna ewaluacja `AudioPreprocessor`.

## Literatura
- [1] A. Bohadana, G. Izbicki, S. S. Kraman, "Fundamentals of lung auscultation," *N. Engl. J. Med.*, vol. 370, no. 8, pp. 744–751, Feb. 2014, doi: [10.1056/NEJMra1302901](https://doi.org/10.1056/NEJMra1302901).
- [2] B. M. Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms," *Physiol. Meas.*, vol. 40, no. 3, 035001, Mar. 2019, doi: [10.1088/1361-6579/ab03ea](https://doi.org/10.1088/1361-6579/ab03ea).
- [3] F.-S. Hsu et al., "Benchmarking of eight recurrent neural network variants for breath phase and adventitious sound detection on a self-developed open-access lung sound database — HF_Lung_V1," *PLoS ONE*, vol. 16, no. 7, e0254134, Jul. 2021, doi: [10.1371/journal.pone.0254134](https://doi.org/10.1371/journal.pone.0254134).
- [4] Q. Zhang et al., "SPRSound: Open-Source SJTU Paediatric Respiratory Sound Database," *IEEE Trans. Biomed. Circuits Syst.*, vol. 16, no. 5, pp. 867–881, Oct. 2022, doi: [10.1109/TBCAS.2022.3222797](https://doi.org/10.1109/TBCAS.2022.3222797).
