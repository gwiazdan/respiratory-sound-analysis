# Zbiorczy raport · Preprocessing audio („podgłaszanie”) i neuronowe odszumianie nagrań

> **Własność SSOT w pracy inżynierskiej (`ownership-matrix.md`):** Rozdział 3 (`ch:preprocessing`, `tekst/03_preprocessing.tex`) — w szczególności `sec:normalizacja` (`04_normalizacja.tex`), `sec:eda_jednolity` (`05_synteza_jednolitego.tex`) oraz `sec:odszumianie` (`08_odszumianie.tex`).  
> **Źródła kodu i eksperymentów:** [`src/audio.py`](../../src/audio.py), [`src/data_pipeline.py`](../../src/data_pipeline.py), [`src/denoising/`](../../src/denoising/), [`notebooks/04_merge_datasets.ipynb`](../../notebooks/04_merge_datasets.ipynb), [`notebooks/05_denoising_training.ipynb`](../../notebooks/05_denoising_training.ipynb), [`notebooks/06_denoising_evaluation.ipynb`](../../notebooks/06_denoising_evaluation.ipynb).  
> **Powiązane raporty:** [`../eda/00_cross_dataset_comparison.md`](../eda/00_cross_dataset_comparison.md) (surowe bazy — Rozdz. 2), [`../eda/04_merged_summary.md`](../eda/04_merged_summary.md) (EDA zbioru ujednoliconego — Rozdz. 3), [`../models/classification_models_summary.md`](../models/classification_models_summary.md) (klasyfikatory i wpływ odszumiania — Rozdz. 4).

---

## 1. Przepróbkowanie, filtracja HP 80 Hz i normalizacja pasmowa („podgłaszanie” — `AudioPreprocessor`)

### 1.1. Empiryczne przesłanki z surowego korpusu ($n = 17\,022$)

Szczegółowa diagnoza surowych zbiorów należy do Rozdziału 2 (`ch:zbiory`: `sec:icbhi`, `sec:hflung`, `sec:sprsound`). Na poziomie połączonego korpusu (`17 022` nagrań, `66,35 h`, 6 przetworników) kluczowe przesłanki dla wstępnego przetwarzania audio są następujące:

1. **Przepróbkowanie do `4 000 Hz` (`resample_poly`) jest praktycznie bezstratne:** we wszystkich 6 urządzeniach (w tym `44,1 kHz` w ICBHI i `8 kHz` w SPRSound) powyżej częstotliwości Nyquista `2 000 Hz` leży medianowo **`≤ 0,01%` energii** (`0,0000%` w HF_Lung, `0,0001%` w SPRSound, `0,0037%` w ICBHI).
2. **34-krotna rozbieżność energii podakustycznej `< 80 Hz`:** od **`2,87%`** w `Yunting Model II` (wbudowany filtr sprzętowy) i **`17,45%`** w `3M Littmann 3200`, przez **`60,61%`** w `HF-Type-1`, aż po **`93,40%–98,61%`** w przetwornikach ICBHI (`AKG C417L`, `Littmann Classic II SE`, `Meditron`). W ICBHI dodatkowo `29` nagrań ma istotną składową stałą (`|DC| > 0,01`, maks. `0,1901`).
3. **21,6-krotna rozpiętość surowego RMS i wysoka impulsowość:** mediana surowego RMS waha się od `0,0084` (`Yunting Model II`) do `0,1812` (`AKG C417L`). Jednocześnie `16,41%` nagrań (`2 793 / 17 022`, w tym `56,74%` ICBHI i `100%` `Litt3200` w ICBHI) zawiera przesterowanie (`|x| ≥ 0,99`), a SPRSound ma bardzo wysoki współczynnik szczytu (mediana `CF = 47,82`). Wyklucza to naiwną normalizację szczytową (*peak normalization*) oraz pełnopasmową normalizację RMS.

### 1.2. Algorytm estymacji wzmocnienia w ograniczonym paśmie (*limited-band gain estimation*)

Zaimplementowany w [`src/audio.py`](../../src/audio.py) moduł `AudioPreprocessor(sr=4000, f_hp=80.0, f_low=100.0, f_high=400.0, target_rms=0.1, frame_ms=50.0)` wykonuje kolejno:

1. **Filtracja górnoprzepustowa (bez przesunięcia fazowego):** dwukierunkowy filtr Butterwortha 4. rzędu (`sosfiltfilt`) przy $f_{\text{hp}} = 80\text{ Hz}$ → sygnał oczyszczony $x_{\text{hp}}$ (usuwa składową stałą, tony serca i artefakty ruchowe).
2. **Ekstrakcja pasma referencyjnego szmeru pęcherzykowego:** filtr pasmowoprzepustowy Butterwortha 4. rzędu (`sosfiltfilt`) w zakresie **`100–400 Hz`** → sygnał pomocniczy $x_{\text{band}}$.
3. **Odporna estymacja poziomu bazowego w ramkach `50 ms` (`200` próbek):** dla każdej niepokrywającej się ramki wyznaczane jest $\text{RMS}_m$, a referencyjny poziom $\text{RMS}_{\text{band}}$ to średnia z ramek leżących wyłącznie między **30. a 85. percentylem** ($P_{30} \le \text{RMS}_m \le P_{85}$), co odrzuca zarówno pauzy ciszy, jak i krótkotrwałe artefakty impulsowe.
4. **Skalowanie i zabezpieczenie przed przesterowaniem:**
   $$g = \frac{0{,}1}{\text{RMS}_{\text{band}} + 10^{-12}}, \qquad \tilde{x}_n = \operatorname{clip}\!\left(g \cdot x_{\text{hp}, n},\; -0{,}99,\; 0{,}99\right).$$

### 1.3. Ilościowa ewaluacja „podgłaszania” przed vs po (`n = 17 022`)

#### A. Wyrównanie wartości skutecznej RMS między przetwornikami

| Przetwornik (`recording_equipment`) | $n$ | Udział | Mediana `< 80 Hz` | Mediana RMS PRZED (IQR) | Mediana RMS PO (IQR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `AKG C417L Microphone` (ICBHI) | 646 | 3,80% | 93,40% | 0,1812 (0,1814) | 0,1526 (0,0307) |
| `Welch Allyn Meditron` (ICBHI) | 127 | 0,75% | 98,61% | 0,0766 (0,2002) | 0,1797 (0,0352) |
| `3M Littmann Classic II SE` (ICBHI) | 87 | 0,51% | 98,57% | 0,0764 (0,1019) | 0,1488 (0,0268) |
| `HF-Type-1 Device` (HF_Lung_V1) | 5 261 | 30,91% | 60,61% | 0,0256 (0,0307) | 0,1891 (0,0456) |
| `3M Littmann 3200` (HF_Lung + ICBHI) | 4 564 | 26,81% | 17,45% | 0,0138 (0,0126) | 0,1828 (0,0444) |
| `Yunting Model II` (SPRSound) | 6 337 | 37,23% | 2,87% | 0,0084 (0,0105) | 0,1417 (0,0234) |
| **Rozpiętość median ($\max / \min$)** | — | — | **34,4×** | **21,57×** | **1,33×** |

Na profilach gęstości widmowej mocy (PSD) w paśmie `100–400 Hz` rozrzut między urządzeniami (ponad **`30 dB`** na surowym sygnale między `AKG C417L` a `Yunting Model II`) ulega zbieżności po `AudioPreprocessor`, przy zachowaniu struktury widmowej powyżej `400 Hz` (`reports/figures/04_merged/psd_equipment_raw_vs_preprocessed.pdf`, `waveform_mel_before_after.pdf`).

#### B. Wpływ na rozkłady deskryptorów i siłę efektu sprzętu (przesunięcie domenowe)

| Deskryptor (4 kHz, $n = 17\,022$) | Mediana PRZED (IQR) | Mediana PO (IQR) | Odstające IQR (`przed → po`) | Skośność (`przed → po`) | $\eta^2$ sprzęt (`przed → po`) | $\varepsilon^2$ sprzęt (`przed → po`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wartość skuteczna (RMS)** | 0,0145 (0,0204) | **0,1652 (0,0507)** | `10,4% → 1,5%` | `5,10 → 1,98` | **`0,5109 → 0,3192`** | `0,3436 → 0,4285` |
| **Współczynnik szczytu (CF)** | 22,49 (31,96) | **5,99 (1,80)** | `5,3% → 0,2%` | **`1,85 → -0,03`** | `0,3766 → 0,4113` | **`0,5444 → 0,4305`** |
| Wskaźnik przejść przez zero (ZCR) | 0,0830 (0,0503) | 0,1441 (0,1218) | `7,5% → 1,9%` | `2,18 → 1,25` | `0,3575 → 0,5641` | `0,4042 → 0,7098` |
| Centroid widmowy [Hz] | 249,17 (217,80) | 427,15 (309,51) | `1,3% → 0,1%` | `1,05 → 0,49` | `0,5526 → 0,6994` | `0,6181 → 0,7325` |
| Szerokość pasma [Hz] | 317,62 (272,48) | 372,44 (251,12) | `0,0% → 0,0%` | `0,05 → -0,23` | `0,7980 → 0,8271` | `0,7408 → 0,7249` |
| Spadek widmowy 85% [Hz] | 490,95 (558,01) | 776,18 (662,40) | `0,0% → 0,0%` | `0,69 → 0,22` | `0,6323 → 0,7524` | `0,6810 → 0,7348` |
| Płaskość widma (SFM) | 0,0048 (0,0320) | 0,0284 (0,0658) | `8,8% → 3,7%` | `2,54 → 1,76` | `0,3886 → 0,4565` | `0,7442 → 0,7300` |

#### C. Redukcja efektu Simpsona (zależność RMS od patologii przed vs po)

| Zakres analizy | $r_{\text{rb}}$ PRZED | $p$ PRZED | $r_{\text{rb}}$ PO `AudioPreprocessor` | 95% CI PO | $p$ PO | Efekt |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Cały zbiór scalony (`n = 17 022`) | +0,3844 | `< 0,001` | +0,3152 | `[+0,299; +0,332]` | `< 0,001` | Częściowa redukcja (resztkowy efekt miksu baz) |
| Tylko **ICBHI 2017** (`n = 920`) | +0,1841 | `< 0,001` | **+0,0192** | `[-0,067; +0,105]` | **0,6406** | **Całkowite zniesienie skrótu głośnościowego** |
| Tylko **HF_Lung_V1** (`n = 9 765`) | +0,2778 | `< 0,001` | **+0,1418** | `[+0,119; +0,165]` | `< 0,001` | Redukcja blisko 2-krotna |
| Tylko **SPRSound** (`n = 6 337`) | +0,2027 | `< 0,001` | **+0,1162** | `[+0,084; +0,148]` | `< 0,001` | Redukcja blisko 2-krotna |

#### D. Granice normalizacji głośności

Usunięcie wspólnego artefaktu `< 80 Hz` odsłania **resztkową sygnaturę częstotliwościową przetworników powyżej `80 Hz`** ($\varepsilon^2 \in [0{,}710;\; 0{,}735]$ dla cech widmowych i ZCR) — wynikającą m.in. ze sprzętowego tłumienia składowych `> 400 Hz` w stetoskopie `Yunting Model II`. Oznacza to, że wyrównanie poziomu głośności jest warunkiem koniecznym dla cech surowych, lecz niewystarczającym do pełnej niezmienniczości domenowej: modele spektrogramowe wymagają dodatkowej normalizacji per nagranie (np. Z-score) i augmentacji widmowych (*SpecAugment*).

---

## 2. Audyt spójności: jak faktycznie normalizowano audio w notatnikach `04–12` (ważne dla Rozdz. 3 i 4!)

> **UWAGA METODOLOGICZNA (wykryta podczas audytu kodu):** Moduł `AudioPreprocessor` (HP `80 Hz` + pasmo `100–400 Hz`) został zaimplementowany w `src/audio.py` i zweryfikowany w `04_merge_datasets.ipynb`, natomiast **nie został włączony jako preprocesor wejściowy w notatnikach odszumiania (`05–06`) ani klasyfikacji (`07–12`)**. Poniższa tabela dokumentuje faktyczny tor przetwarzania sygnału w każdym etapie projektu, aby zapobiec niespójnościom między Rozdziałem 3 a Rozdziałem 4 pracy:

| Etap / Notatnik | Wejściowe próbkowanie | Użycie `AudioPreprocessor` (HP 80 + 100–400 Hz) | Faktyczna normalizacja / filtracja sygnału |
| :--- | :---: | :---: | :--- |
| **04** (`04_merge_datasets.ipynb`) | `4 000 Hz` | **TAK** (`target_rms=0.1`) | Pełna ewaluacja przed vs po na `17 022` nagraniach (`all_features_preprocessed.parquet`). |
| **05–06** (odszumiacze: Wave-U-Net, MANNER, CMGAN) | `4 000 Hz` (`data/cache/denoising_4k/`) | **NIE** (`audio_preprocessor=None`) | Wewnętrzna normalizacja w metodzie `enhance()` każdego modelu (Wave-U-Net: szczytowa; CMGAN: RMS); generator szumu: HP `20 Hz` (MUSAN dodatkowo LP `500–1500 Hz`). |
| **07** (klasyczne ML: 51 cech) | `4 000 Hz` (`_raw`) | **NIE** (`audio_preprocessor=None`) | 51 cech wyliczonych z surowego sygnału `4 kHz`, skalowanie `StandardScaler` wewnątrz potoku `sklearn` dla LR/SVM. |
| **08–09** (`mel-CNN`, `CRNN`) | `4 000 Hz` (`classifier_audio/<wariant>`) | **NIE** (surowe lub odszumione `4 kHz`) | Log-melspektrogram (`48` pasm, **`50–2000 Hz`** — odrzuca `< 50 Hz`), **standaryzacja Z-score per nagranie** po ważnych ramkach w `MelCNN.log_mel()` (usuwa różnice wzmocnienia między stetoskopami) + `SpecAugment`. |
| **10–12** (`BEATs`, `ATST-Frame`, `OPERA-CT`) | `4 000 Hz → 16 000 Hz` (`torchaudio.resample`) | **NIE** (surowe lub odszumione `4 kHz`) | Pełnopasmowa normalizacja **`normalise_rms(audio, target=0.05)`** w `src/classification/frozen.py`, a następnie natywna normalizacja każdego front-endu (BEATs: Kaldi fbank AudioSet; ATST-Frame: `60–7800 Hz`, `top_db=80`, min-max; OPERA-CT: `50–8000 Hz`, `top_db=80`, per-nagranie `[0, 1]`). |

**Konsekwencja dla pracy:**
- W Rozdziale 4 (`ch:modele`) **nie należy pisać**, że klasyfikatory `07–12` trenowano na wyjściu z `AudioPreprocessor` — zamiast tego należy rzetelnie opisać faktyczną normalizację zastosowaną w każdym torze (`StandardScaler` / per-recording Z-score log-Mel / `normalise_rms(0.05)`), a ewentualny wpływ zastąpienia `normalise_rms` lub cech `_raw` modułem `AudioPreprocessor` potraktować jako jawną ablację lub ograniczenie/kierunek rozwoju.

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
