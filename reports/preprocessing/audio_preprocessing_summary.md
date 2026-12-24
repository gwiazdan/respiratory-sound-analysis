# Zbiorczy raport · Preprocessing audio („podgłaszanie”) i neuronowe odszumianie nagrań

> **Własność SSOT w pracy inżynierskiej (`ownership-matrix.md`):** Rozdział 3 (`ch:preprocessing`, `tekst/03_preprocessing.tex`) — w szczególności `sec:normalizacja` (`04_normalizacja.tex`), `sec:eda_jednolity` (`05_synteza_jednolitego.tex`) oraz `sec:odszumianie` (`08_odszumianie.tex`).  
> **Źródła kodu i eksperymentów:** [`src/audio.py`](../../src/audio.py), [`src/wavelets.py`](../../src/wavelets.py), [`src/data_pipeline.py`](../../src/data_pipeline.py), [`src/denoising/`](../../src/denoising/), [`notebooks/04_merge_datasets.ipynb`](../../notebooks/04_merge_datasets.ipynb), [`notebooks/05_denoising_training.ipynb`](../../notebooks/05_denoising_training.ipynb), [`notebooks/06_denoising_evaluation.ipynb`](../../notebooks/06_denoising_evaluation.ipynb), [`notebooks/07b_normalization_wavelets_experiment.ipynb`](../../notebooks/07b_normalization_wavelets_experiment.ipynb).  
> **Powiązane raporty:** [`../eda/00_cross_dataset_comparison.md`](../eda/00_cross_dataset_comparison.md) (surowe bazy — Rozdz. 2), [`../eda/04_merged_summary.md`](../eda/04_merged_summary.md) (EDA zbioru ujednoliconego — Rozdz. 3), [`../models/classification_models_summary.md`](../models/classification_models_summary.md) (klasyfikatory i wpływ odszumiania — Rozdz. 4).

---

## 1. Przepróbkowanie, filtracja HP 80 Hz i normalizacja pasmowa („podgłaszanie” — `AudioPreprocessor`)

### 1.1. Empiryczne przesłanki z surowego korpusu ($n = 17\,022$)

Szczegółowa diagnoza surowych zbiorów należy do Rozdziału 2 (`ch:zbiory`: `sec:icbhi`, `sec:hflung`, `sec:sprsound`). Na poziomie połączonego korpusu (`17 022` nagrań, `66,35 h`, 6 przetworników) kluczowe przesłanki dla wstępnego przetwarzania audio są następujące:

1. **Przepróbkowanie do `4 000 Hz` (`resample_poly`) jest praktycznie bezstratne:** we wszystkich 6 urządzeniach (w tym `44,1 kHz` w ICBHI i `8 kHz` w SPRSound) powyżej częstotliwości Nyquista `2 000 Hz` leży medianowo **`≤ 0,01%` energii** (`0,0000%` w HF_Lung, `0,0001%` w SPRSound, `0,0037%` w ICBHI).
2. **34-krotna rozbieżność energii podakustycznej `< 80 Hz`:** od **`2,87%`** w `Yunting Model II` (wbudowany filtr sprzętowy) i **`17,45%`** w `3M Littmann 3200`, przez **`60,61%`** w `HF-Type-1`, aż po **`93,40%–98,61%`** w przetwornikach ICBHI (`AKG C417L`, `Littmann Classic II SE`, `Meditron`). W ICBHI dodatkowo `29` nagrań ma istotną składową stałą (`|DC| > 0,01`, maks. `0,1901`).
3. **21,6-krotna rozpiętość surowego RMS i wysoka impulsowość:** mediana surowego RMS waha się od `0,0084` (`Yunting Model II`) do `0,1812` (`AKG C417L`). Jednocześnie `16,41%` nagrań (`2 793 / 17 022`, w tym `56,74%` ICBHI i `100%` `Litt3200` w ICBHI) zawiera przesterowanie (`|x| ≥ 0,99`), a SPRSound ma bardzo wysoki współczynnik szczytu (mediana `CF = 47,82`). Wyklucza to naiwną normalizację szczytową (*peak normalization*) oraz pełnopasmową normalizację RMS.

### 1.2. Algorytm estymacji wzmocnienia w ograniczonym paśmie i gładkiego limitowania (`soft band rms`)

Zaimplementowany w [`src/audio.py`](../../src/audio.py) kanoniczny moduł `default_preprocessor()` (`AudioPreprocessor(sr=4000, f_hp=80.0, f_low=100.0, f_high=400.0, target_rms=0.05, frame_ms=50.0, soft_knee=0.3, ceiling=0.99, max_gain=1e4)`) wykonuje kolejno:

1. **Filtracja górnoprzepustowa (bez przesunięcia fazowego):** dwukierunkowy filtr Butterwortha 4. rzędu (`sosfiltfilt`) przy $f_{\text{hp}} = 80\text{ Hz}$ → sygnał oczyszczony $x_{\text{hp}}$ (usuwa składową stałą, tony serca i artefakty ruchowe).
2. **Ekstrakcja pasma referencyjnego szmeru pęcherzykowego:** filtr pasmowoprzepustowy Butterwortha 4. rzędu (`sosfiltfilt`) w zakresie **`100–400 Hz`** → sygnał pomocniczy $x_{\text{band}}$.
3. **Odporna estymacja poziomu bazowego w ramkach `50 ms` (`200` próbek):** dla każdej niepokrywającej się ramki wyznaczane jest $\text{RMS}_m$, a referencyjny poziom $\text{RMS}_{\text{band}}$ to średnia z ramek leżących wyłącznie między **30. a 85. percentylem** ($P_{30} \le \text{RMS}_m \le P_{85}$), co odrzuca zarówno pauzy ciszy, jak i krótkotrwałe artefakty impulsowe.
4. **Skalowanie do `target_rms = 0,05` i gładki limiter $C^1$ `tanh` (`soft_knee = 0,3 → ceiling = 0,99`) zamiast twardego obcinania (`clip`):**
   $$g = \min\!\left(\frac{0{,}05}{\text{RMS}_{\text{band}} + 10^{-12}},\; 10^{4}\right), \qquad u_n = g \cdot x_{\text{hp}, n},$$
   $$\tilde{x}_n = \begin{cases} u_n, & |u_n| \le 0{,}3, \\[4pt] \operatorname{sgn}(u_n)\!\left(0{,}3 + 0{,}69\,\tanh\!\left(\dfrac{|u_n| - 0{,}3}{0{,}69}\right)\right), & |u_n| > 0{,}3. \end{cases}$$
   Obniżenie poziomu roboczego z historycznego `0,1` do `0,05` oraz zastąpienie twardego obcinania (`clip`) gładką kompresją `tanh` powyżej kolana `0,3` daje ponad `15 dB` liniowego zapasu i zachowuje monotoniczną amplitudę krótkich impulsów trzeszczeń (*fine / coarse crackles*) bez ostrych zniekształceń harmonicznych.

### 1.3. Ilościowa ewaluacja `soft band rms` przed vs po (`n = 17 022`)

#### A. Wyrównanie wartości skutecznej RMS między przetwornikami

| Przetwornik (`recording_equipment`) | $n$ | Udział | Mediana `< 80 Hz` | Mediana RMS PRZED (IQR) | Mediana RMS PO (IQR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `AKG C417L Microphone` (ICBHI) | 646 | 3,80% | 93,40% | 0,1812 (0,1814) | 0,0776 (0,0183) |
| `Welch Allyn Meditron` (ICBHI) | 127 | 0,75% | 98,61% | 0,0766 (0,2002) | 0,0951 (0,0209) |
| `3M Littmann Classic II SE` (ICBHI) | 87 | 0,51% | 98,57% | 0,0764 (0,1019) | 0,0760 (0,0154) |
| `HF-Type-1 Device` (HF_Lung_V1) | 5 261 | 30,91% | 60,61% | 0,0256 (0,0307) | 0,1011 (0,0333) |
| `3M Littmann 3200` (HF_Lung + ICBHI) | 4 564 | 26,81% | 17,45% | 0,0138 (0,0126) | 0,0997 (0,0313) |
| `Yunting Model II` (SPRSound) | 6 337 | 37,23% | 2,87% | 0,0084 (0,0105) | 0,0773 (0,0176) |
| **Rozpiętość median ($\max / \min$)** | — | — | **34,4×** | **21,57×** | **1,33×** |

Na profilach gęstości widmowej mocy (PSD) w paśmie `100–400 Hz` rozrzut między urządzeniami (ponad **`30 dB`** na surowym sygnale między `AKG C417L` a `Yunting Model II`) ulega zbieżności po `AudioPreprocessor`, przy zachowaniu struktury widmowej powyżej `400 Hz` (`reports/figures/04_merged/psd_equipment_raw_vs_preprocessed.pdf`, `waveform_mel_before_after.pdf`).

#### B. Wpływ na rozkłady deskryptorów i siłę efektu sprzętu (przesunięcie domenowe)

| Deskryptor (4 kHz, $n = 17\,022$) | Mediana PRZED (IQR) | Mediana PO (IQR) | Odstające IQR (`przed → po`) | Skośność (`przed → po`) | $\eta^2$ sprzęt (`przed → po`) | $\varepsilon^2$ sprzęt (`przed → po`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wartość skuteczna (RMS)** | 0,0145 (0,0204) | **0,0891 (0,0309)** | `10,4% → 3,2%` | `5,10 → 1,82` | **`0,5109 → 0,2214`** | **`0,3436 → 0,2934`** |
| **Współczynnik szczytu (CF)** | 22,49 (31,96) | **10,45 (3,61)** | `5,3% → 0,1%` | **`1,85 → +0,09`** | `0,3766 → 0,3611` | **`0,5444 → 0,3661`** |
| Wskaźnik przejść przez zero (ZCR) | 0,0830 (0,0503) | 0,1441 (0,1218) | `7,5% → 1,9%` | `2,18 → 1,25` | `0,3575 → 0,5641` | `0,4042 → 0,7098` |
| Centroid widmowy [Hz] | 249,17 (217,80) | 420,05 (318,61) | `1,3% → 0,1%` | `1,05 → 0,48` | `0,5526 → 0,7042` | `0,6181 → 0,7336` |
| Szerokość pasma [Hz] | 317,62 (272,48) | 363,32 (271,77) | `0,0% → 0,0%` | `0,05 → -0,22` | `0,7980 → 0,8407` | `0,7408 → 0,7191` |
| Spadek widmowy 85% [Hz] | 490,95 (558,01) | 758,85 (673,85) | `0,0% → 0,0%` | `0,69 → 0,23` | `0,6323 → 0,7530` | `0,6810 → 0,7337` |
| Płaskość widma (SFM) | 0,0048 (0,0320) | 0,0259 (0,0635) | `8,8% → 3,6%` | `2,54 → 1,82` | `0,3886 → 0,4438` | `0,7442 → 0,7351` |

#### C. Redukcja efektu Simpsona (zależność RMS od patologii przed vs po `soft band rms`)

| Zakres analizy | $r_{\text{rb}}$ PRZED | $p$ PRZED | $r_{\text{rb}}$ PO `soft band rms` | 95% CI PO | $p$ PO | Efekt |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Cały zbiór scalony (`n = 17 022`) | +0,3844 | `< 0,001` | **+0,2723** | `[+0,256; +0,289]` | `< 0,001` | Wyraźna redukcja (resztkowy efekt miksu baz) |
| Tylko **ICBHI 2017** (`n = 920`) | +0,1841 | `< 0,001` | **+0,0257** | `[-0,060; +0,112]` | **0,5318** | **Całkowite zniesienie skrótu głośnościowego** |
| Tylko **HF_Lung_V1** (`n = 9 765`) | +0,2778 | `< 0,001` | **+0,1748** | `[+0,152; +0,198]` | `< 0,001` | Redukcja o ~37% |
| Tylko **SPRSound** (`n = 6 337`) | +0,2027 | `< 0,001` | **+0,0563** | `[+0,024; +0,088]` | `< 0,001` | **Redukcja 3,6-krotna** |

#### D. Granice normalizacji głośności i ablacja 6 metod per-nagranie (`07b_normalization_wavelets_experiment.ipynb`)

Usunięcie wspólnego artefaktu `< 80 Hz` odsłania **resztkową sygnaturę częstotliwościową przetworników powyżej `80 Hz`** ($\varepsilon^2 \in [0{,}710;\; 0{,}735]$ dla cech widmowych i ZCR) — wynikającą m.in. ze sprzętowego tłumienia składowych `> 400 Hz` w stetoskopie `Yunting Model II`.

W notatniku eksperymentalnym [`07b_normalization_wavelets_experiment.ipynb`](../../notebooks/07b_normalization_wavelets_experiment.ipynb) porównano 6 ślepych metod normalizacji głośności (wspólny HP `80 Hz`, `target_rms = 0,05`, `soft_knee = 0,3`) zarówno na audycie stetoskopów ($n = 17\,022$), jak i w klasyfikacji klasycznej (`71` cech, `3 793` nagrań testowych):

| Metoda ([`src/audio.py`](../../src/audio.py)) | RMS max/min | RMS $\eta^2$ | RMS $\varepsilon^2$ | Centroid $\varepsilon^2$ | RF śr. test AUC [%] | GB śr. test AUC [%] | Obserwacja |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`band_rms_soft` (kanoniczny)** | 1,330 | 0,2214 | 0,2934 | 0,7336 | **71,34** | **69,35** | Najlepsza średnia po 3 klasach; chroni `rhonchi` |
| `fullband_rms_soft` (`80–2000 Hz`) | 1,268 | **0,0319** | **0,0570** | 0,7332 | 70,87 | 69,05 | 7× niższe $\eta^2$ RMS, lecz brak zysku AUC |
| `mad_soft` (`1,4826 × MAD`) | 1,463 | 0,0360 | 0,0793 | 0,7331 | 71,24 | 68,42 | Bardzo zbliżona do baseline w RF (`-0,10 pp`) |
| `gated_lufs_soft` (ITU-R BS.1770) | 1,374 | 0,0517 | 0,0611 | 0,7348 | 70,49 | 67,28 | Lekko lepsze `crackles` (`73,4%` GB), strata na `rhonchi` (`-4,7 pp*`) |
| `agc_soft` (wolna obwiednia `1 s`) | **1,062** | 0,0462 | 0,0623 | 0,7352 | 70,45 | 67,99 | Najrówniejszy RMS (`1,06×`), zysk w `crackles`/`wheezes`, ale strata na `rhonchi` (`-5,5 pp*`) |
| `dwt_subband_soft` (DWT `db4`, `±9 dB`) | 1,275 | 0,0345 | 0,0643 | **0,7209** | 70,09 | 67,63 | Ślepe wyrównywanie oktaw tłumi kontrast patologii (`-1,1` do `-2,8 pp*`) |

**Wniosek:** silniejsze wyrównanie całkowitego RMS (5–7× mniejsze $\eta^2$) nie przekłada się automatycznie na wyższe średnie AUC dla wszystkich trzech klas, ponieważ metody dynamiczne (`agc_soft`, `gated_lufs_soft`) spłaszczają ciągłe modulacje `rhonchi`, a wyrównanie podpasm DWT osłabia fizjologiczny kontrast widmowy. **Kanoniczny `band_rms_soft` (`default_preprocessor()`) pozostaje więc domyślnym preprocesorem projektu.**

---

## 2. Audyt spójności: konfiguracja normalizacji w notatnikach `04–14`

> **Aktualizacja spójności kodu (stan bieżący repozytorium):** Kanoniczny `default_preprocessor()` (`band_rms_soft`: HP `80 Hz`, pasmo `100–400 Hz` `P30–P85` → `target_rms = 0,05`, limiter `tanh` `0,3 → 0,99`) został spójnie wpięty jako opcjonalny/domyślny preprocesor (`USE_PREPROCESSOR = True`) we wszystkich notatnikach `04–14`. Poniższa tabela rozróżnia konfigurację w kodzie od tego, które eksperymenty zostały już przeliczone w nowym wariancie:

| Etap / Notatnik | Wejściowe próbkowanie | `default_preprocessor()` (`soft band rms`) | Dodatkowa normalizacja / cechy | Status przeliczenia |
| :--- | :---: | :---: | :--- | :---: |
| **04** (`04_merge_datasets.ipynb`) | `4 000 Hz` | **TAK** (`target_rms=0,05`, `soft_knee=0,3`) | Pełna ewaluacja przed vs po na `17 022` nagraniach | **Przeliczony** |
| **05–06** (odszumiacze: Wave-U-Net, MANNER, CMGAN) | `4 000 Hz` | Wpięty w kodzie (`USE_PREPROCESSOR = True`) | Wewnętrzna normalizacja w `enhance()`, generator szumu `min_freq_hz=80` | Checkpointy historyczne bez `AudioPreprocessor` (opisane w Sekcji 3) |
| **07 / 07b** (klasyczne ML) | `4 000 Hz` | **TAK** (`band_rms_soft`) + ablacja 6 metod w `07b` | **126 cech** (`71` bazowych + `55` falkowych DWT/WPD `db4`), `StandardScaler + PCA` dla LR/SVM/RF, surowe 126 dla GB | **Przeliczony** |
| **08–09** (`mel-CNN`, `CRNN`) | `4 000 Hz` | Wpięty w kodzie (`USE_PREPROCESSOR = True`) | Log-Mel (`48` pasm, `f_min=80 Hz`), Z-score per nagranie + `SpecAugment` | Wyniki w Rozdz. 4 z poprzedniego przebiegu (bez `AudioPreprocessor`) |
| **10–12, 14** (`BEATs`, `ATST-Frame`, `OPERA-CT`, `Audio-JEPA`) | `4 000 → 16 000 Hz` | Wpięty w kodzie (`USE_PREPROCESSOR = True`) | `normalise_rms(audio, target=0.05)` + natywne front-endy | `10–12` z poprzedniego przebiegu; `14` w wariancie nowym |

---

## 3. Neuronowe odszumianie nagrań (`05_denoising_training` · `06_denoising_evaluation`)

### 3.1. Protokół danych i brak przecieku

- **Podział:** odszumiacze trenowano wyłącznie na części uczącej klasyfikatora (**`11 866` nagrań**); żaden z `3 793` plików testowych nie był użyty w treningu ani walidacji denoisera. Walidację stanowi **`1 363` nagrań** (`10%` pacjentów / w HF_Lung nagrań), z których wycięto **`512` stałych segmentów po `4 s`**.
- **Selekcja czystych nagrań (CNN14 / PANNs, próg `≥ 0,5`):** z `11 866` nagrań treningowych odrzucono **`2 636`** zawierających zakłócenia z listy Tzeng i in. (*Speech*, *Music*, *Fire*, *Animal*, *Cat*, *Domestic animals, pets*), pozostawiając **`9 230` nagrań** jako wzorce czyste.
- **Źródła zakłóceń i mieszanie:**
  - *Szum syntetyczny* (tarcie stetoskopu, otoczenie: szum kolorowy, `50/60 Hz` z harmonicznymi, sygnały monitora `700–1500 Hz`, gwar; artefakty pacjenta: kaszel, głos, stuknięcia) — rozłączne generatory dla treningu i walidacji.
  - *Korpus MUSAN* (`50%` mowa, `20%` muzyka, `30%` szumy; `222` rozłączne pliki walidacyjne), filtrowany dolnoprzepustowo `500–1500 Hz` (przybliżenie tłumienia głowicy stetoskopu) i górnoprzepustowo `20 Hz`.
  - Poziomy SNR: trening `{15, 10, 5, 0} dB`, walidacja `{17,5; 12,5; 7,5; 2,5} dB` (średni wejściowy SI-SDR = **`9,77 dB`**).
- **Inferencja na pełnych nagraniach (`enhance_signal`):** segmenty `4 s` z zakładką `0,5 s`, liniowe przejście (*cross-fade*), zapis jednorazowy do `.npy` (`4 kHz`, `float16`).

### 3.2. Zestawienie przebiegów treningowych (wartości odczytane z checkpointów `best.pt`)

| Model | Dziedzina | Parametry [M] | Batch | Optymalizator / LR | Epoki (najlepsza) | Udział MUSAN | Czas epoki [min] | SI-SDR synt. [dB] ($\Delta$) | SI-SDR MUSAN [dB] ($\Delta$) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Wejście zaszumione** | — | — | — | — | — | — | — | 9,77 (—) | 9,77 (—) |
| **Wave-U-Net** (`models/wave_u_net`) | czasowa | 10,26 | 64 | Adam, `1e-4` | 50 (47) | 50% | **0,75** | 15,64 (+5,87) | 13,90 (+4,13) |
| **MANNER** (`models/manner`) | czasowa | 24,07 | **8** | Adam + OneCycle, `1e-3` | 50 (49) | 50% | 5,20 | 15,72 (+5,94) | 13,70 (+3,93) |
| **CMGAN** (`models/cmgan`) | czasowo-częst. (zesp. STFT) | **1,83** | 8 | AdamW, `5e-4` ($\times 0{,}5$ co 1/4) | 50 (40) | **30%** | 10,67 | **18,30 (+8,53)** | **16,39 (+6,62)** |

> **UWAGA DO WERYFIKACJI W `tekst/preprocessing/08_odszumianie.tex`:** w obecnej wersji `08_odszumianie.tex` (linia 26 i tabela `tab:uczenie_odszumiaczy`, linia 71) podano dla MANNER `Batch = 32` oraz ogólny udział MUSAN `50%` dla wszystkich modeli. Faktyczne checkpointy oceniane w `06_denoising_evaluation.ipynb` i użyte później w klasyfikatorach `08–12` miały: **`MANNER` — `batch = 8`** (wariant `models/manner`) oraz **`CMGAN` — `MUSAN = 30%`**. Warto ujednolicić te dwie liczby w tabeli `tab:uczenie_odszumiaczy`.

### 3.3. Jakość odszumiania SI-SDR [dB] w podziale na poziom SNR wejściowego

#### A. Szum syntetyczny (512 segmentów walidacyjnych)

| SNR wejściowy | Wejście (przed) | Wave-U-Net po ($\Delta$) | MANNER po ($\Delta$) | CMGAN po ($\Delta$) |
| :---: | :---: | :---: | :---: | :---: |
| **2,5 dB** (silny) | 2,50 | 12,42 (+9,92) | 12,00 (+9,50) | **14,24 (+11,74)** |
| **7,5 dB** | 7,50 | 14,77 (+7,28) | 14,84 (+7,35) | **17,27 (+9,77)** |
| **12,5 dB** | 12,50 | 17,03 (+4,52) | 17,18 (+4,68) | **19,64 (+7,14)** |
| **17,5 dB** (słaby) | 17,49 | 18,72 (+1,23) | 19,25 (+1,75) | **22,54 (+5,04)** |
| **Średnio** | **9,77** | **15,64 (+5,87)** | **15,72 (+5,94)** | **18,30 (+8,53)** |

#### B. Prawdziwe zakłócenia z korpusu MUSAN (512 segmentów walidacyjnych)

| SNR wejściowy | Wejście (przed) | Wave-U-Net po ($\Delta$) | MANNER po ($\Delta$) | CMGAN po ($\Delta$) |
| :---: | :---: | :---: | :---: | :---: |
| **2,5 dB** (silny) | 2,49 | 9,64 (+7,16) | 9,54 (+7,05) | **12,02 (+9,54)** |
| **7,5 dB** | 7,50 | 12,69 (+5,19) | 12,31 (+4,81) | **14,93 (+7,43)** |
| **12,5 dB** | 12,50 | 15,86 (+3,37) | 15,66 (+3,16) | **18,58 (+6,09)** |
| **17,5 dB** (słaby) | 17,49 | 17,91 (+0,41) | 17,81 (+0,31) | **20,54 (+3,05)** |
| **Średnio** | **9,77** | **13,90 (+4,13)** | **13,70 (+3,93)** | **16,39 (+6,62)** |

### 3.4. Zachowanie na prawdziwych nagraniach i kluczowe wnioski

1. **Przewaga dziedziny czasowo-częstotliwościowej (CMGAN):** mimo najmniejszej liczby parametrów (`1,83 M` vs `10,26 M` i `24,07 M`), CMGAN przewyższa modele falowe o **`+2,6 dB`** na szumie syntetycznym i **`+2,5 dB`** na MUSAN w całym zakresie SNR — kosztem najdłuższego treningu (`10,7 min/epokę` wobec `0,75 min` dla Wave-U-Net).
2. **Trudniejsze uogólnienie na rzeczywiste zakłócenia:** na szumie MUSAN poprawa SI-SDR jest o `1,7–2,0 dB` mniejsza niż na szumie syntetycznym, a przy słabym szumie (`17,5 dB`) Wave-U-Net i MANNER dodają już tylko `+0,3–0,4 dB` (CMGAN nadal `+3,05 dB`). Żaden model nie pogarsza jednak sygnału na żadnym z testowanych poziomów SNR.
3. **Konserwatywność na prawdziwych nagraniach i ryzyko dla trzeszczeń:** w audycie realnych nagrań treningowych z najczystszych plików usuwane jest jedynie `0,2%–0,3%` energii, a z nagrań odrzuconych przez CNN14 (`Speech`/`Music`) średnio tylko **`5,0%`** (Wave-U-Net), **`4,6%`** (MANNER) i **`1,3%`** (CMGAN). Analiza różnicy spektrogramów prawdziwego nagrania ze szmerami ujawnia ponadto częściowe tłumienie krótkich impulsów w odcinkach z adnotacją trzeszczeń — co tłumaczy, dlaczego wysoki SI-SDR w Rozdziale 3 nie przekłada się wprost na poprawę klasyfikacji w Rozdziale 4 (szczegóły w [`../models/classification_models_summary.md`](../models/classification_models_summary.md)).

---

## 4. Rekomendowane materiały i odwołania dla Rozdziału 3

- **Figury `AudioPreprocessor` (`reports/figures/04_merged/`):** `band_energy_by_equipment.pdf`, `waveform_mel_before_after.pdf`, `psd_equipment_raw_vs_preprocessed.pdf`, `rms_by_equipment_raw.pdf`, `rms_by_equipment_preprocessed.pdf`, `rms_vs_pathology_before_after.pdf`, `domain_shift_before_after.pdf`, `simpson_paradox_rms_raw.pdf`.
- **Figury odszumiania (w repozytorium pracy `thesis/`):** `preprocessing/si_sdr_curves.pdf`, `preprocessing/przyklad_czysty.jpg`, `preprocessing/przyklad_zaszumiony.jpg`, `preprocessing/przyklad_cmgan.jpg`.
