# Esencja EDA 02 · Zbiór HF_Lung_V1

> **Własność SSOT (`ownership-matrix.md`):** Rozdział 2 (`ch:zbiory` → `tekst/zbiory/04_hflung.tex`, `sec:hflung`). Szczegóły potoku (`AudioPreprocessor`, podział, cechy) odsyłać do Rozdz. 3 (`\ref{sec:normalizacja}`, `\ref{sec:podzial}`, `\ref{sec:cechy}`).  
> **Źródło analizy:** [`notebooks/02_eda_hf_lung.ipynb`](../../notebooks/02_eda_hf_lung.ipynb)  
> **Eksport figur PDF:** `reports/figures/02_hf_lung/` (63 pliki wektorowe PDF, czcionka `IBM Plex Sans`, Type 42, styl publikacyjny bez tytułów pod podpisy LaTeX)  
> **Jednostka analizy:** Całe 15-sekundowe nagrania ($n = 9\,765$, pełne 100% korpusu) — **świadoma rezygnacja z segmentacji na cykle `I`/`E`**  
> **Częstotliwość referencyjna cech:** $4\,000\text{ Hz}$ (natywna i jednolita dla całego zbioru; profile PSD po kanonicznym `default_preprocessor()` `_nolim`)  
> **Status i reprodukowalność:** Analiza eksploracyjna (brak wnioskowania przyczynowego; surowe dane *read-only*; `seed = 42`, rewizja Git `5dd5f5a`, Python `3.12.16`, `numpy==2.5.2`, `pandas==3.0.5`, `scipy==1.18.1`, `statsmodels==0.15.0`)

---

## Synteza merytoryczna (do rozdziału o danych w pracy inżynierskiej)

Zbiór **HF_Lung_V1** (opracowany przez *Heroic Faith Medical Science*, NTU i *Far Eastern Memorial Hospital* na Tajwanie) jest największym otwartym korpusem jednolitych **15-sekundowych nagrań płucnych** dorosłych pacjentów szpitalnych (`4 000 Hz`, 100% mono `PCM_16`, `0` dokładnych duplikatów SHA-256, `0` nagrań cichych, `0` nagrań z `|DC| > 0,01`). Katalog `HF_Lung_V1-master` zawiera **9 765 kompletnych par `.wav`/`.txt`** ($40{,}69\text{ h}$ audio), natomiast pakiet `HF_Lung_V1_IP-main` (`4 192` WAV) jest pozbawiony plików `.txt`.

**Decyzja metodologiczna — odrzucenie segmentacji na cykle `I`/`E` i odzyskanie `266` nagrań:** W niniejszym projekcie świadomie zrezygnowano z dzielenia nagrań na ręcznie wyznaczone cykle wdechu/wydechu (`I`/`E`), ponieważ uzależniałoby to system w fazie inferencji od osobnego detektora granic oddechu. Co więcej, **audyt `266` nagrań pozbawionych znaczników `I`/`E`** dostarczył bezpośredniego **dowodu empirycznego**, dlaczego analiza cyklowa jest w `HF_Lung_V1` szkodliwa: brak faz `I`/`E` nie jest losowy (*MCAR*). W grupie `266` nagrań aż **$93{,}98\%$** leży w `train`, **$81{,}20\%$** pochodzi z `HF-Type-1`, a **$78{,}20\%$ (`208/266`) zawiera patologie** — przede wszystkim **świsty ($67{,}29\%$ vs $26{,}10\%$)** i **stridor ($8{,}65\%$ vs $2{,}55\%$)**, przy niemal zerowym udziale trzeszczeń ($0{,}75\%$ vs $36{,}24\%$). Głośne, ciągłe szmery muzyczne zacierają granice faz `I`/`E` nawet dla klinicystów. Rezygnacja z cykli pozwala włączyć do EDA i treningu **100% zaadnotowanych nagrań (`n = 9 765`)**, zachowując pełną zgodność z `HFLungSoundDataset` w `src/dataset.py`.

Dla **klasyfikacji binarnej (`Normal` vs `Abnormal`)** w pełnym korpusie **`9 765` nagrań** udział klasy pozytywnej wynosi **$60{,}99\%$** (`5 956/9 765`, `pos_weight = 0,64`), a nagrań prawidłowych **$39{,}01\%$** (`3 809`). W ujęciu **wieloetykietowym** dominują trzeszczenia ($35{,}27\%$, `3 444`, `pos_weight = 1,84`), świsty ($27{,}22\%$, `2 658`, `pos_weight = 2,67`), furczenia ($12{,}70\%$, `1 240`, `pos_weight = 6,88`) oraz rzadki świst krtaniowy (*stridor*: $2{,}71\%$, `265`, `pos_weight = 35,85` — uzasadnienie połączenia ze świstami w `src/dataset.py`, co daje łącznie $28{,}93\%$ nagrań ze świstami lub stridorem). Współwystępowanie $\ge 2$ patologii dotyczy **`15,64%`** nagrań (`1 527`, `label cardinality = 0,779`, `density = 0,195`). Wszystkie `9 765` nagrań ma identyczny, fabrycznie ujednolicony czas trwania dokładnie **`15,00 s`**.

**Audyt integralności sygnału i pasm energii** wyjaśnia fizyczne źródło gigantycznego przesunięcia domenowego między dwoma urządzeniami (`HF-Type-1`: `5 261`, `53,88%` vs `3M Littmann 3200`: `4 504`, `46,12%`) mimo jednakowego próbkowania `4 000 Hz`: przesterowanie (`|x| >= 0,99`) dotyczy `931/9 765` nagrań ($9{,}53\%$, silnie sprzężone ze sprzętem $V = 0{,}290$), natomiast **w paśmie `< 80 Hz` leży medianowo aż `60,61%` energii nagrań `HF-Type-1` (`trunc`) wobec zaledwie `17,09%` w `3M Littmann 3200` (`steth`)**! Wbudowane filtrowanie dolnopasmowe stetoskopu Littmann bezpośrednio tłumaczy silne przesunięcie widmowe ($\eta^2$ od `0,093` do `0,234`, $\varepsilon^2$ do `0,314`, $|r_{\text{rb}}|$ do `0,649`), które zostaje znacznie zredukowane po `AudioPreprocessor(f_hp=80)`. Jednocześnie utrzymuje się 100% splątanie `Littmann 3200 ↔ Brak lokalizacji` vs `HF-Type-1 ↔ L1, L2, L4, L5, L6, L8` (po odseparowaniu `"Brak"` efekt lokalizacji spada 7–14-krotnie z $\eta^2 \in [0{,}115; 0{,}242]$ do `0,015–0,028`, z wyjątkiem głośności RMS $\eta^2 = 0{,}071$, gdzie testy post-hoc potwierdzają wyższe RMS w punktach przednich górnych `L1/L5` niż dolno-tylnych `L4/L8`, $r_{\text{rb}}$ do `+0,445`). Ponadto występują istotne różnice w proporcji furczeń między urządzeniami (`18,07%` w `Littmann 3200` vs `8,10%` w `HF-Type-1`, $V = 0{,}149$).

**Pogłębiony audyt podziału `train`/`test`, dryfu czasowego (*run-sequence*) i klasteryzacji sesyjnej (`ICC`)** pokazuje, że:
1. Oficjalny podział (`7 809 train` / `1 956 test`) ma **zero wspólnych sesji i zero wspólnych dni kalendarzowych** (`min gap = 12,54 h`; `74` nagrania testowe leżą `<= 24 h` od `train`), lecz ma wyraźny **charakter czasowy** (`train`: `2018-08-14..2019-08-29`, `test`: `2019-08-01..2019-10-30`), co generuje silny *covariate & label shift* (spadek udziału `HF-Type-1` z `58,33%` do `36,09%` i trzeszczeń z `39,39%` do `18,81%`, $V = 0{,}172\text{--}0{,}178$).
2. **`5 261` nagrań `HF-Type-1` pochodzi z zaledwie `76` sesji** (mediana `75`, maks. `102` klipów/sesję; `truncation 0–17`), co daje bardzo wysokie **`ICC(1) = 0,360–0,471`** dla głównych cech (RMS/ZCR/widmo) i **efekt projektu `DEFF = 25,5–33,1`**, redukujący efektywną próbę $N_{\text{eff}}$ z `5 261` do zaledwie **`159–206` (`-96%` do `-97%`)**! Z kolei `4 504` nagrania `steth` mają odstęp czasowy medianowo `25 s` (szacunkowo ~`408–531` odrębnych wizyt przy progu `15 / 5 min`).
3. Na poziomie pełnych 15-sekundowych nagrań (`n = 9 765`) pojedyncze globalne deskryptory wykazują niską moc dyskryminacyjną dla patologii ($\varepsilon^2 \le 0{,}047$ dla trzeszczeń, $\le 0{,}019$ dla świstów, $\le 0{,}011$ dla furczeń, $\le 0{,}014$ dla stridoru), co bezpośrednio uzasadnia reprezentację Mel-spektrogramową i głębokie sieci neuronowe.

---

## Zestawienie kluczowych statystyk i testów

### A. Charakterystyka rozkładów na poziomie nagrań ($n = 9\,765$, 4 kHz) — miary klasyczne vs odporne

| Parametr / Cecha | Średnia ± SD | Śr. ucięta 5% | Mediana (IQR) | MAD | Outliery IQR | Skośność (`raw → log1p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Długość nagrania [s] | 15,00 ± 0,00 | 15,00 | 15,00 (0,00) | 0,00 | 0 (0,0%) | — (stała 15,00 s) |
| Wartość skuteczna RMS | 0,0280 ± 0,0290 | 0,0239 | 0,0183 (0,0221) | 0,0135 | 793 (8,1%) | 3,27 → 3,00 |
| Współczynnik ZCR | 0,1225 ± 0,0742 | 0,1161 | 0,1093 (0,0843) | 0,0615 | 362 (3,7%) | 1,58 → 1,26 |
| Współczynnik szczytu (CF) | 21,42 ± 15,58 | 19,60 | 16,21 (15,30) | 9,44 | 627 (6,4%) | 2,07 → 0,46 |
| Centroid widmowy [Hz] | 392,18 ± 143,78 | 386,19 | 379,43 (190,03) | 140,39 | 158 (1,6%) | 0,64 → -0,49 |
| Szerokość pasma [Hz] | 403,76 ± 80,13 | 403,61 | 403,80 (105,23) | 78,00 | 86 (0,9%) | 0,03 → -0,62 |
| Częstotliwość spadkowa [Hz] | 801,11 ± 284,13 | 796,81 | 790,59 (394,12) | 291,95 | 16 (0,2%) | 0,21 → -0,98 |
| Płaskość widma (SFM) | 0,0411 ± 0,0435 | 0,0360 | 0,0265 (0,0482) | 0,0300 | 488 (5,0%) | 1,89 → 1,73 |

### B. Profil celu klasyfikacji binarnej i wieloetykietowej (`n = 9 765` nagrań, z 95% CI Wilsona i `pos_weight`)

| Etykieta / Zadanie | Pozytywne ($k$) | Udział (%) | 95% CI Wilsona | `pos_weight` | Uwaga |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Any anomaly` (binarne)** | **5 956** | **60,99%** | `[60,02%; 61,96%]` | **0,64** | Normalne: `3 809` (`39,01%`) |
| `Trzeszczenia` (`crackles`) | 3 444 | 35,27% | `[34,33%; 36,22%]` | 1,84 | — |
| `Świsty` (`wheezes`) | 2 658 | 27,22% | `[26,35%; 28,11%]` | 2,67 | Z `stridor` (suma logiczna): `2 825` (`28,93%`) |
| `Furczenia` (`rhonchi`) | 1 240 | 12,70% | `[12,05%; 13,37%]` | 6,88 | Główny dawca klasy `rhonchi` w fuzji |
| `Świst krtaniowy` (`stridor`) | 265 | 2,71% | `[2,41%; 3,06%]` | 35,85 | W `src/dataset.py` łączony z `wheezes` |
| Współwystępowanie ($\ge 2$ etykiety) | 1 527 | 15,64% | `[14,93%; 16,37%]` | 5,39 | `cardinality = 0,779`, `density = 0,1948` |

### C. Udział energii pasmowej wg sprzętu (`n = 9 765`)

| Pasmo częstotliwości | `HF-Type-1` (`n = 5 261`) — mediana [%] | `3M Littmann 3200` (`n = 4 504`) — mediana [%] |
| :--- | :---: | :---: |
| **`< 80 Hz` (tony serca / ruch)** | **60,61%** | **17,09%** |
| `80–200 Hz` (furczenia / szmer pęch.) | 25,27% | 34,85% |
| `200–400 Hz` (pasmo ref. RMS) | 3,87% | 16,60% |
| `400–1000 Hz` (świsty / trzeszczenia) | 1,98% | 11,25% |
| `1000–2000 Hz` (harmoniczne) | 0,15% | 1,35% |

---

## Ograniczenia analizy
- Brak jawnego `patient_id` (niemożliwe stuprocentowe wykluczenie ponownej hospitalizacji tego samego pacjenta między `train` i `test` w różnych dniach; w potoku treningowym `src/denoising/training_data.py` wydzielanie `val` grupuje nagrania po dniu kalendarzowym `hf:day:YYYY-MM-DD`, eliminując przeciek 15-sekundowych okien i sąsiednich wizyt).
- Skrajna klasteryzacja w `HF-Type-1` (`5 261` nagrań z `76` sesji, redukcja $N_{\text{eff}}$ o `96%–97%` — w klasyfikatorach neuronowych mitygowana opcjonalnym przycinaniem wag mega-sesji `group_weighting="cap"`) oraz brak etykiet w pakiecie `HF_Lung_V1_IP` (`4 192` plików).

## Rekomendowane figury PDF do pracy (`reports/figures/02_hf_lung/`)

1. `band_energy_by_equipment.pdf` — fizyczne wyjaśnienie domain shiftu (`60,6%` vs `17,1%` energii `< 80 Hz`).
2. `temporal_drift_run_sequence.pdf` — wykres *run-sequence* (2018–2019) ujawniający czasowy charakter splitu i dryf etykiet.
3. `psd_equipment_raw_vs_hp80.pdf` oraz `psd_pathology_hp80.pdf` — profile PSD przed/po `AudioPreprocessor`.
4. `example_mel_spectrograms.pdf` — panel 5 reprezentatywnych Mel-spektrogramów (`Normal`, `Crackles`, `Wheezes`, `Rhonchi`, `Stridor`).
5. `chest_location.pdf`, `equipment_anomaly.pdf`, `location_anomaly.pdf` (z 95% CI Wilsona) i `spearman_corr.pdf`.
6. `crackles_recordings.pdf`, `wheezes_recordings.pdf`, `rhonchi_recordings.pdf`, `stridor_recordings.pdf` — bilans klas w pełnych `9 765` nagraniach.
