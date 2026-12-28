# Zbiorczy raport · Preprocessing audio („podgłaszanie”) i neuronowe odszumianie nagrań

> **Własność SSOT w pracy inżynierskiej (`ownership-matrix.md`):** Rozdział 3 (`ch:preprocessing`, `tekst/03_preprocessing.tex`) — w szczególności `sec:normalizacja` (`04_normalizacja.tex`), `sec:eda_jednolity` (`05_synteza_jednolitego.tex`) oraz `sec:odszumianie` (`08_odszumianie.tex`).  
> **Źródła kodu i eksperymentów:** [`src/audio.py`](../../src/audio.py), [`src/wavelets.py`](../../src/wavelets.py), [`src/data_pipeline.py`](../../src/data_pipeline.py), [`src/denoising/`](../../src/denoising/), [`notebooks/04_merge_datasets.ipynb`](../../notebooks/04_merge_datasets.ipynb), [`notebooks/05_denoising_training.ipynb`](../../notebooks/05_denoising_training.ipynb), [`notebooks/06_denoising_evaluation.ipynb`](../../notebooks/06_denoising_evaluation.ipynb), [`notebooks/07b_normalization_wavelets_experiment.ipynb`](../../notebooks/07b_normalization_wavelets_experiment.ipynb).  
> **Powiązane raporty:** [`./audio_preprocessor_report.md`](./audio_preprocessor_report.md) (szczegółowy raport techniczny działania `AudioPreprocessor` `_nolim`/`_env20`), [`../eda/00_cross_dataset_comparison.md`](../eda/00_cross_dataset_comparison.md) (surowe bazy — Rozdz. 2), [`../eda/04_merged_summary.md`](../eda/04_merged_summary.md) (EDA zbioru ujednoliconego — Rozdz. 3), [`../models/classification_models_summary.md`](../models/classification_models_summary.md) (klasyfikatory i wpływ odszumiania — Rozdz. 4).

---

## 1. Przepróbkowanie, filtracja HP 80 Hz i normalizacja pasmowa („podgłaszanie” — `AudioPreprocessor`)

### 1.1. Empiryczne przesłanki z surowego korpusu ($n = 17\,022$)

Szczegółowa diagnoza surowych zbiorów należy do Rozdziału 2 (`ch:zbiory`: `sec:icbhi`, `sec:hflung`, `sec:sprsound`). Na poziomie połączonego korpusu (`17 022` nagrań, `66,35 h`, 6 przetworników) kluczowe przesłanki dla wstępnego przetwarzania audio są następujące:

1. **Przepróbkowanie do `4 000 Hz` (`resample_poly`) jest praktycznie bezstratne:** we wszystkich 6 urządzeniach (w tym `44,1 kHz` w ICBHI i `8 kHz` w SPRSound) powyżej częstotliwości Nyquista `2 000 Hz` leży medianowo **`≤ 0,01%` energii** (`0,0000%` w HF_Lung, `0,0001%` w SPRSound, `0,0037%` w ICBHI).
2. **34-krotna rozbieżność energii podakustycznej `< 80 Hz`:** od **`2,87%`** w `Yunting Model II` (wbudowany filtr sprzętowy) i **`17,45%`** w `3M Littmann 3200`, przez **`60,61%`** w `HF-Type-1`, aż po **`93,40%–98,61%`** w przetwornikach ICBHI (`AKG C417L`, `Littmann Classic II SE`, `Meditron`). W ICBHI dodatkowo `29` nagrań ma istotną składową stałą (`|DC| > 0,01`, maks. `0,1901`).
3. **23,3-krotna rozpiętość surowego RMS i wysoka impulsowość:** mediana surowego ramkowego RMS (`v6`) waha się od `0,0078` (`Yunting Model II`) do `0,1820` (`AKG C417L`). Jednocześnie `16,41%` nagrań (`2 793 / 17 022`, w tym `56,74%` ICBHI i `100%` `Litt3200` w ICBHI) zawiera przesterowanie (`|x| ≥ 0,99`), a SPRSound ma bardzo wysoki współczynnik szczytu (mediana `CF = 47,82`). Wyklucza to naiwną normalizację szczytową (*peak normalization*) oraz pełnopasmową normalizację RMS.

### 1.2. Algorytm estymacji wzmocnienia w ograniczonym paśmie i rozdzielenie `_nolim` / `_env20`

Pełna specyfikacja matematyczna wraz z dowodem poprawności limitera obwiedniowego znajduje się w dedykowanym raporcie [`./audio_preprocessor_report.md`](./audio_preprocessor_report.md). Zaimplementowany w [`src/audio.py`](../../src/audio.py) moduł udostępnia dwie kanoniczne fabryki współdzielące identyczny tor filtracji i estymacji wzmocnienia (`sr=4000`, `f_hp=80.0`, `f_low=100.0`, `f_high=400.0`, `target_rms=0.025`, `frame_ms=50.0`, `max_gain=1e4`):

1. **Filtracja górnoprzepustowa (zerofazowa):** dwukierunkowy filtr Butterwortha 4. rzędu (`sosfiltfilt`) przy $f_{\text{hp}} = 80\text{ Hz}$ → sygnał oczyszczony $x_{\text{hp}}$ (usuwa składową stałą, tony serca i artefakty ruchowe).
2. **Ekstrakcja pasma referencyjnego szmeru pęcherzykowego:** filtr pasmowoprzepustowy Butterwortha 4. rzędu (`sosfiltfilt`) w zakresie **`100–400 Hz`** → sygnał pomocniczy $x_{\text{band}}$.
3. **Bramkowana, odporna estymacja poziomu bazowego w ramkach `50 ms` (`200` próbek):** najpierw odrzucane są ramki ciszy/dropoutu poniżej niezmienniczego na skalę progu $10^{-3}\cdot P_{95}$, a następnie $\text{RMS}_{\text{band}}$ to średnia z ramek leżących między **30. a 85. percentylem** ($P_{30} \le \text{RMS}_m \le P_{85}$).
4. **Skalowanie liniowe do `target_rms = 0,025` i rozdzielenie trybu limitowania:**
   - **`default_preprocessor()` (`limiter="none"`, tag `pre_hp80_b100-400_rms0p025_f50_nolim`):** czyste skalowanie liniowe $u_n = g \cdot x_{\text{hp}, n}$ bez limitera — **zero zniekształceń harmonicznych**, pełne zachowanie ostrości impulsów trzeszczeń (klasyfikatory `07–14` oraz EDA `01–04`).
   - **`denoising_preprocessor()` (`limiter="envelope"`, `lookahead_ms=20.0`, `ceiling=0.99`, tag `pre_hp80_b100-400_rms0p025_f50_env20`):** zero-fazowy, gładki $C^1$ limiter obwiedniowy Hanna (`81` próbek) gwarantujący ściśle $|\tilde{x}_n| \le 0{,}99$ dla neuronowych odszumiaczy (`05–06`) bez zniekształceń harmonicznych historycznego limitera `tanh`.

### 1.3. Ilościowa ewaluacja `default_preprocessor()` (`_nolim`) przed vs po (`n = 17 022`)

#### A. Wyrównanie wartości skutecznej RMS między przetwornikami

| Przetwornik (`recording_equipment`) | $n$ | Udział | Mediana `< 80 Hz` | Mediana RMS PRZED (IQR) | Mediana RMS PO `_nolim` (IQR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `AKG C417L Microphone` (ICBHI) | 646 | 3,80% | 93,40% | 0,1820 (0,1829) | 0,0395 (0,0107) |
| `3M Littmann Classic II SE Stethoscope` (ICBHI) | 87 | 0,51% | 98,57% | 0,0768 (0,1024) | 0,0383 (0,0086) |
| `WelchAllyn Meditron Master Elite Stethoscope` (ICBHI) | 127 | 0,75% | 98,61% | 0,0762 (0,2006) | 0,0505 (0,0145) |
| `HF-Type-1 Device` (HF_Lung_V1) | 5 261 | 30,91% | 60,61% | 0,0258 (0,0311) | 0,0538 (0,0244) |
| `3M Littmann 3200 Electronic Stethoscope` (HF_Lung_V1 + ICBHI) | 4 564 | 26,81% | 17,45% | 0,0139 (0,0127) | 0,0560 (0,0247) |
| `Yunting Model II Stethoscope` (SPRSound) | 6 337 | 37,23% | 2,87% | 0,0078 (0,0097) | 0,0424 (0,0155) |
| **Rozpiętość median ($\max / \min$)** | — | — | **34,4×** | **23,33×** | **1,46×** |

Na profilach gęstości widmowej mocy (PSD) w paśmie `100–400 Hz` rozrzut między urządzeniami (ponad **`30 dB`** na surowym sygnale między `AKG C417L` a `Yunting Model II`) ulega zbieżności po `AudioPreprocessor`, przy zachowaniu struktury widmowej powyżej `400 Hz` (`reports/figures/04_merged/psd_equipment_raw_vs_preprocessed.pdf`, `waveform_mel_before_after.pdf`).

#### B. Wpływ na rozkłady deskryptorów i siłę efektu sprzętu (przesunięcie domenowe)

| Deskryptor (4 kHz `v6`, $n = 17\,022$) | Mediana PRZED (IQR) | Mediana PO `_nolim` (IQR) | Odstające IQR (`przed → po`) | Skośność (`przed → po`) | $\eta^2$ sprzęt (`przed → po`) | $\varepsilon^2$ sprzęt (`przed → po`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wartość skuteczna (RMS)** | 0,0141 (0,0206) | **0,0491 (0,0225)** | `10,5% → 5,8%` | `5,08 → 5,54` | **`0,5127 → 0,0811`** | **`0,3732 → 0,1764`** |
| **Współczynnik szczytu (CF)** | 22,49 (33,73) | **28,62 (35,83)** | `6,8% → 6,1%` | `2,42 → 2,41` (`log1p: +0,36`) | **`0,3515 → 0,2383`** | **`0,5559 → 0,3198`** |
| Wskaźnik przejść przez zero (ZCR) | 0,0843 (0,0505) | 0,1457 (0,1227) | `7,6% → 1,9%` | `2,18 → 1,26` | `0,3558 → 0,5619` | `0,4019 → 0,7083` |
| Centroid widmowy [Hz] | 248,54 (218,99) | 416,59 (325,77) | `1,2% → 0,1%` | `1,05 → 0,46` | `0,5532 → 0,7103` | `0,6192 → 0,7347` |
| Szerokość pasma [Hz] | 316,52 (274,50) | 357,67 (283,99) | `0,0% → 0,0%` | `0,04 → -0,23` | `0,7982 → 0,8523` | `0,7405 → 0,7134` |
| Spadek widmowy 85% [Hz] | 489,78 (559,50) | 747,64 (684,54) | `0,0% → 0,0%` | `0,69 → 0,22` | `0,6318 → 0,7568` | `0,6804 → 0,7328` |
| Płaskość widma (SFM, `≥ 80 Hz`) | 0,0256 (0,0689) | 0,0296 (0,0757) | `4,0% → 3,5%` | `1,98 → 1,86` | `0,4071 → 0,4247` | `0,7406 → 0,7385` |

#### C. Redukcja efektu Simpsona (zależność RMS od patologii przed vs po `_nolim`)

| Zakres analizy | $r_{\text{rb}}$ PRZED | $p$ PRZED | $r_{\text{rb}}$ PO `_nolim` | 95% CI PO | $p$ PO | Efekt |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Cały zbiór scalony (`n = 17 022`) | +0,3976 | `< 0,001` | **+0,1857** | `[+0,169; +0,203]` | `< 0,001` | Spadek o 53% (resztkowy efekt miksu baz) |
| Tylko **ICBHI 2017** (`n = 920`) | +0,1841 | `< 0,001` | **+0,0293** | `[-0,057; +0,115]` | **0,4767** | **Całkowite zniesienie skrótu głośnościowego** |
| Tylko **HF_Lung_V1** (`n = 9 765`) | +0,2777 | `< 0,001` | **+0,1561** | `[+0,133; +0,179]` | `< 0,001` | Redukcja o ~44% |
| Tylko **SPRSound** (`n = 6 337`) | +0,2157 | `< 0,001` | **-0,0329** | `[-0,064; -0,001]` | `0,0410` | **Redukcja 6,6-krotna (praktyczne zniesienie)** |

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

## 2. Audyt spójności: konfiguracja normalizacji w notatnikach `01–14`

> **Aktualizacja spójności kodu i wyników (2026-12-28):** W całym potoku (`01–14`) spójnie wpięto parę kanonicznych fabryk (`USE_PREPROCESSOR = True`) na końcowym, bezprzeciekowym podziale **`11 610 train / 1 311 val / 4 101 test`** (`17 022` nagrań, z odrzuceniem niezaadnotowanego `HF_Lung_V1_IP`): **`default_preprocessor()` (`_nolim`, `target_rms=0,025`, bez limitera)** dla EDA i gałęzi klasyfikatorów bez odszumiania oraz **`denoising_preprocessor()` (`_env20`, `target_rms=0,025`, zero-fazowy limiter obwiedniowy `20 ms` do `0,99`)** dla odszumiaczy (`05–06` oraz gałęzi odszumionych w `08–14`):

| Etap / Notatnik | Wejściowe próbkowanie | Aktywny preprocesor w kodzie | Dodatkowa normalizacja / cechy | Status przeliczenia |
| :--- | :---: | :---: | :--- | :---: |
| **01–04** (EDA) | `4 000 Hz` | **`default_preprocessor()` (`_nolim`)** | Pełna ewaluacja przed vs po na `17 022` nagraniach (`04`, podział `12 921 / 4 101`) | **Przeliczony (2026-12-28)** |
| **05–06** (odszumiacze: Wave-U-Net, MANNER, CMGAN) | `4 000 Hz` | **`denoising_preprocessor()` (`_env20`)** | Wewnętrzna normalizacja w `enhance()`, generator szumu `min_freq_hz=80 Hz` | **Wytrenowane i zweryfikowane (`best.pt` `_env20` dla wszystkich 3 modeli)** |
| **07 / 07b** (klasyczne ML) | `4 000 Hz` | **`default_preprocessor()` (`_nolim`)** + ablacja 6 metod w `07b` | **126 cech** (`71` bazowych + `55` falkowych DWT/WPD `db4`), `HeavyTailTransformer + PCA` (LR/SVM) lub pełne 126 cech (RF/GB) | **Przeliczony (`_nolim`, `11 610 / 1 311 / 4 101`)**; ablacja `07b` na `rms0p05_sk0p3` |
| **08–09** (`mel-CNN`, `CRNN`) | `4 000 Hz` | **`_nolim`** (raw) + **`_env20`** (odszumione) | Log-Mel (`48` pasm, `80–2000 Hz`), Z-score per nagranie + `SpecAugment` + ważenie `dombal_cap30` | **Przeliczone (`_nolim` + 3 odszumiacze `_env20`)** |
| **10–12, 14** (`BEATs`, `ATST-Frame`, `OPERA-CT`, `Audio-JEPA`) | `4 000 → 16 000 Hz` | **`_nolim`** (raw) + **`_env20`** (odszumione) | `target_rms=None` (brak podwójnego skalowania) + natywne front-endy + ważenie `dombal_cap30` | **Przeliczone (`_nolim` + 3 odszumiacze `_env20`, zestawione w `13`)** |

---

## 3. Neuronowe odszumianie nagrań (`05_denoising_training` · `06_denoising_evaluation`, wariant `_env20`)

### 3.1. Protokół danych i brak przecieku

- **Podział (spójny z klasyfikatorami, bez przecieku testu):** z `12 921` nagrań części treningowej (`17 022` minus `4 101` nagrań testowych) wydzielono grupowo (`90% / 10%`, `seed = 0`, rozłącznie po pacjentach w `ICBHI`/`SPRSound` i po **dniach kalendarzowych `hf:day:YYYY-MM-DD`** w `HF_Lung_V1`) **`11 610` nagrań treningowych** (`7 009` HF\_Lung\_V1 / `102` dni, `611` ICBHI / `80` pacjentów, `3 990` SPRSound / `594` grupy) oraz **`1 311` nagrań walidacyjnych** (`800` HF\_Lung\_V1 / `16` dni, `66` ICBHI / `8` pacjentów, `445` SPRSound / `66` grup), z których wycięto **`512` stałych segmentów po `4 s`**. Żaden z `4 101` plików testowych nie był użyty w treningu ani walidacji odszumiacza.
- **Preprocesor wejściowy:** wszystkie nagrania (trening, walidacja i inferencja) przechodzą przez kanoniczny **`denoising_preprocessor()` (`pre_hp80_b100-400_rms0p025_f50_env20`)** — `HP 80 Hz`, pasmowa normalizacja `100–400 Hz → 0,025` oraz zero-fazowy limiter obwiedniowy `20 ms` gwarantujący $|x_n| \le 0{,}99$.
- **Selekcja czystych nagrań (CNN14 / PANNs, próg `≥ 0,5`):** z `11 610` nagrań treningowych odrzucono **`2 591` (`22,3%`)** zawierających zakłócenia z listy Tzeng i in. (*Speech*, *Music*, *Fire*, *Animal*, *Cat*, *Domestic animals, pets*), pozostawiając **`9 019` nagrań** czystych (`4 461` HF\_Lung\_V1, `593` ICBHI, `3 965` SPRSound; **`25 799` segmentów 4-sekundowych**).
- **Źródła zakłóceń i mieszanie:**
  - *Szum syntetyczny* (tarcie stetoskopu, otoczenie: szum kolorowy, `50/60 Hz` z harmonicznymi, sygnały monitora `700–1500 Hz`, gwar; artefakty pacjenta: kaszel, głos, stuknięcia) — rozłączne generatory dla treningu i walidacji, z dolną granicą pasma szumu wyrównaną do filtru preprocesora **`min_freq_hz = 80 Hz`**.
  - *Korpus MUSAN* (`50%` mowa, `20%` muzyka, `30%` szumy; `19,95 h` w treningu, **`222` rozłączne pliki walidacyjne** po wykluczeniu `3` plików szumowych oznaczonych przez CNN14 jako dźwięki oddechowe), filtrowany dolnoprzepustowo `500–1500 Hz` (przybliżenie tłumienia głowicy stetoskopu) i górnoprzepustowo **`80 Hz`**.
  - Poziomy SNR: trening `{15, 10, 5, 0} dB`, walidacja `{17,5; 12,5; 7,5; 2,5} dB` (średni wejściowy SI-SDR = **`9,77 dB`**).
- **Inferencja na pełnych nagraniach (`enhance_signal`):** segmenty `4 s` z zakładką `0,5 s`, liniowe przejście (*cross-fade*), zapis jednorazowy do `.npy` (`4 kHz`, `float16`).

### 3.2. Zestawienie przebiegów treningowych (wartości z checkpointów `*_pre_hp80_b100-400_rms0p025_f50_env20/best.pt`)

| Model | Dziedzina | Parametry [M] | Batch | Optymalizator / LR | Epoki (najlepsza) | Udział MUSAN | Mediana czasu epoki [min] | SI-SDR synt. [dB] ($\Delta$) | SI-SDR MUSAN [dB] ($\Delta$) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Wejście zaszumione (`_env20`)** | — | — | — | — | — | — | — | 9,77 (—) | 9,77 (—) |
| **Wave-U-Net** (`models/wave_u_net_…_env20`) | czasowa | 10,26 | 64 | Adam, `1e-4` | 50 (47) | 50% | **0,28** | 14,64 (+4,87) | 12,42 (+2,65) |
| **MANNER** (`models/manner_…_env20`) | czasowa | 24,07 | **32** | Adam + OneCycle, `1e-3` | 50 (40) | 50% | 3,38 | 14,44 (+4,67) | 11,70 (+1,93) |
| **CMGAN** (`models/cmgan_…_env20`) | czasowo-częst. (zesp. STFT) | **1,83** | 8 | AdamW, `5e-4` ($\times 0{,}5$ co 1/4) | 50 (50) | **30%** | 6,41 | **17,03 (+7,26)** | **14,41 (+4,64)** |

> **UWAGA DO WERYFIKACJI W `tekst/preprocessing/08_odszumianie.tex`:** w aktualnym wariancie `_env20` `MANNER` trenowano już z **`batch = 32`** (zgodnie z przepisem), natomiast **`CMGAN`** nadal ma **`MUSAN = 30%`** (wobec `50%` dla pozostałych). Ponadto należy zaktualizować w `08_odszumianie.tex` liczby SI-SDR oraz podział danych (`11 610 / 1 311`, `2 591` odrzuconych przez CNN14, `9 019` czystych, `min_freq_hz = 80 Hz`) z przebiegu historycznego na powyższe wartości `_env20`.

### 3.3. Jakość odszumiania SI-SDR [dB] w podziale na poziom SNR wejściowego (`_env20`, `≥ 80 Hz`)

#### A. Szum syntetyczny (512 segmentów walidacyjnych)

| SNR wejściowy | Wejście (przed) | Wave-U-Net po ($\Delta$) | MANNER po ($\Delta$) | CMGAN po ($\Delta$) |
| :---: | :---: | :---: | :---: | :---: |
| **2,5 dB** (silny) | 2,49 | 10,75 (+8,26) | 10,41 (+7,92) | **12,64 (+10,15)** |
| **7,5 dB** | 7,50 | 13,60 (+6,10) | 13,63 (+6,14) | **15,66 (+8,16)** |
| **12,5 dB** | 12,50 | 15,80 (+3,30) | 15,85 (+3,35) | **18,47 (+5,97)** |
| **17,5 dB** (słaby) | 17,50 | 18,75 (+1,24) | 18,26 (+0,76) | **21,78 (+4,28)** |
| **Średnio** | **9,77** | **14,61 (+4,84)** | **14,44 (+4,66)** | **17,00 (+7,23)** |

*(Minimalne różnice `±0,03 dB` między tabelą 3.2 z `best.pt` a tabelą 3.3 z ponownej ewaluacji wynikają ze standardowego niedeterminizmu obliczeń `bfloat16` na GPU).*

#### B. Prawdziwe zakłócenia z korpusu MUSAN (512 segmentów walidacyjnych)

| SNR wejściowy | Wejście (przed) | Wave-U-Net po ($\Delta$) | MANNER po ($\Delta$) | CMGAN po ($\Delta$) |
| :---: | :---: | :---: | :---: | :---: |
| **2,5 dB** (silny) | 2,49 | 7,83 (+5,34) | 7,03 (+4,54) | **9,89 (+7,40)** |
| **7,5 dB** | 7,50 | 10,81 (+3,31) | 10,20 (+2,70) | **12,60 (+5,11)** |
| **12,5 dB** | 12,50 | 14,14 (+1,64) | 13,65 (+1,14) | **16,07 (+3,56)** |
| **17,5 dB** (słaby) | 17,50 | 17,57 (+0,07) | 16,46 (-1,04) | **19,65 (+2,15)** |
| **Średnio** | **9,77** | **12,44 (+2,66)** | **11,69 (+1,92)** | **14,40 (+4,62)** |

### 3.4. Zachowanie na prawdziwych nagraniach i kluczowe wnioski

1. **Przewaga dziedziny czasowo-częstotliwościowej (CMGAN):** mimo najmniejszej liczby parametrów (`1,83 M` vs `10,26 M` i `24,07 M`), CMGAN wyraźnie przewyższa modele falowe w całym zakresie SNR — o **`+2,4 dB`** nad Wave-U-Net i **`+2,6 dB`** nad MANNER na szumie syntetycznym oraz o **`+2,0 dB`** / **`+2,7 dB`** na zakłóceniach MUSAN, kosztem najdłuższego treningu (`6,41 min/epokę` wobec `0,28 min` dla Wave-U-Net).
2. **Wpływ `denoising_preprocessor()` (`_env20`) na skalę SI-SDR:** bezwzględne przyrosty SI-SDR są o ok. `1,0–1,5 dB` niższe niż w przebiegach historycznych sprzed filtracji `HP 80 Hz`, ponieważ usunięcie dominującej energii `< 80 Hz` i ograniczenie szumu do pasma oddechowego (`≥ 80 Hz`) eliminuje łatwe do odseparowania pasmo podakustyczne i przenosi cały problem w trudniejsze pasmo szmerów płucnych (`80–2000 Hz`), przy jednoczesnym uszczelnieniu walidacji `HF_Lung_V1` (podział po dniach kalendarzowych).
3. **Trudniejsze uogólnienie na rzeczywiste zakłócenia i próg degradacji przy `17,5 dB`:** na szumie MUSAN poprawa SI-SDR jest o `2,2–2,7 dB` mniejsza niż na szumie syntetycznym. Przy słabym szumie (`17,5 dB`) **`MANNER` nieznacznie pogarsza sygnał (`-1,04 dB`)**, `Wave-U-Net` pozostaje praktycznie neutralny (`+0,07 dB`), a jedynie **`CMGAN` utrzymuje wyraźny zysk (`+2,15 dB`)**.
4. **Konserwatywność na prawdziwych nagraniach i ryzyko dla trzeszczeń:** w audycie realnych nagrań treningowych z najczystszych plików usuwane jest średnio zaledwie **`0,30%` (Wave-U-Net)**, **`0,62%` (MANNER)** i **`0,04%` (CMGAN)** energii, natomiast z 3 nagrań najwyżej ocenionych przez CNN14 jako zakłócone (`Speech`/`Music`) średnio **`2,79%` (Wave-U-Net)**, **`3,92%` (MANNER)** i **`3,29%` (CMGAN)** (przy czym dla nagrania z dominującą muzyką `trunc_2019-06-23-10-32-54-L4_13.wav` wszystkie trzy modele usuwają `< 0,5%` energii, a dla wyraźnej mowy w `trunc_2019-06-13-10-29-25-L4_2.wav` — do `9,58%` w CMGAN). Analiza różnicy spektrogramów prawdziwego nagrania ze szmerami ujawnia ponadto częściowe tłumienie krótkich impulsów w odcinkach z adnotacją trzeszczeń — co tłumaczy, dlaczego wysoki SI-SDR w Rozdziale 3 nie przekłada się wprost na poprawę klasyfikacji w Rozdziale 4 (szczegóły w [`../models/classification_models_summary.md`](../models/classification_models_summary.md)).

---

## 4. Rekomendowane materiały i odwołania dla Rozdziału 3

- **Figury `AudioPreprocessor` (`reports/figures/04_merged/`):** `band_energy_by_equipment.pdf`, `waveform_mel_before_after.pdf`, `psd_equipment_raw_vs_preprocessed.pdf`, `rms_by_equipment_raw.pdf`, `rms_by_equipment_preprocessed.pdf`, `rms_vs_pathology_before_after.pdf`, `domain_shift_before_after.pdf`, `simpson_paradox_rms_raw.pdf`.
- **Figury odszumiania (w repozytorium pracy `thesis/`):** `preprocessing/si_sdr_curves.pdf`, `preprocessing/przyklad_czysty.jpg`, `preprocessing/przyklad_zaszumiony.jpg`, `preprocessing/przyklad_cmgan.jpg`.
