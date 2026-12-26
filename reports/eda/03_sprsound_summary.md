# Esencja EDA 03 · Zbiór SPRSound (*SJTU Paediatric Respiratory Sound Database*)

> **Własność SSOT (`ownership-matrix.md`):** Rozdział 2 (`ch:zbiory` → `tekst/zbiory/05_sprsound.tex`, `sec:sprsound`). Szczegóły potoku (`AudioPreprocessor`, podział, cechy) odsyłać do Rozdz. 3 (`\ref{sec:normalizacja}`, `\ref{sec:podzial}`, `\ref{sec:cechy}`).  
> **Źródło analizy:** [`notebooks/03_eda_sprsound.ipynb`](../../notebooks/03_eda_sprsound.ipynb)  
> **Eksport figur PDF:** `reports/figures/03_sprsound/` (43 pliki wektorowe PDF, czcionka `IBM Plex Sans`, Type 42, styl publikacyjny bez tytułów pod podpisy LaTeX)  
> **Jednostka analizy:** Całe nagrania pediatryczne ($n = 6\,337$ zaadnotowanych, $6\,280$ w głównym korpusie EDA `p1–p4`, plus audyt `230` `Poor Quality`) — **świadoma rezygnacja z segmentacji na cykle oddechowe**  
> **Częstotliwość referencyjna cech:** $4\,000\text{ Hz}$ (przepróbkowanie antyaliasingowe `resample_poly` z natywnych $8\,000\text{ Hz}$; profile PSD po kanonicznym `default_preprocessor()` `_nolim`)  
> **Status i reprodukowalność:** Analiza eksploracyjna (brak wnioskowania przyczynowego; surowe dane *read-only*; `seed = 42`, rewizja Git `5dd5f5a`, Python `3.12.16`, `numpy==2.5.2`, `pandas==3.0.5`, `scipy==1.18.1`, `statsmodels==0.15.0`)

---

## Synteza merytoryczna (do rozdziału o danych w pracy inżynierskiej)

Zbiór **SPRSound** (opracowany przez *Shanghai Jiao Tong University* oraz *Shanghai Children's Medical Center*) stanowi unikalny pediatryczny komponent bazy projektowej, zarejestrowany jednorodnym sprzętem — elektronicznym stetoskopem **Yunting Model II** (`8 000 Hz`, 100% mono `PCM_16`, `0` nagrań cichych, `0` nagrań z `|DC| > 0,01`, **`1` dokładny duplikat binarny SHA-256** w `6 567` plikach). Pełny zbiór z pięciu oficjalnych edycji konkursowych (`train2022`, `test2022` `inter`/`intra`, `test2023`, `test2024`, `test2025`) obejmuje **6 567 nagrań `.wav`/`.json`**, z czego **`230` ($3{,}50\%$)** oznaczono jako `Poor Quality` bez adnotacji zdarzeń (charakteryzują się niższą energią RMS: mediana `0,0080` vs `0,0123`, mniejszym odsetkiem przesterowania `11,3%` vs `21,2%` i nieco wyższym udziałem energii `< 80 Hz`: `3,82%` vs `2,87%`). Pozostałe **6 337 zaadnotowanych nagrań** (`20,17 h` audio; **`6 280` nagrań** po wykluczeniu `57` rzadkich lokalizacji `p5–p8` z edycji 2025) analizowane jest **wyłącznie na poziomie całych nagrań** — bez ręcznej segmentacji na cykle oddechowe, co eliminuje potrzebę detekcji granic nieregularnego oddechu dziecięcego i zapewnia 100% spójności z `SPRSoundDataset._unify()` w `src/dataset.py`. Długości całych nagrań są wyraźnie **bimodalne** (`~9,22 s` oraz `~15,36 s`, zakres `2,34–15,36 s`, średnia $11{,}48 \pm 3{,}06\text{ s}$).

**Audyt integralności sygnału i pasm energii** dostarcza dwóch kluczowych faktów inżynierskich: po pierwsze, w natywnym próbkowaniu `8 000 Hz` **energia powyżej `2 kHz` wynosi medianowo `0,0001%` (`P95 = 0,0022%`)** — przepróbkowanie do `4 000 Hz` jest więc praktycznie bezstratne. Po drugie, **poniżej `80 Hz` leży zaledwie `2,87%` energii** (wobec `94,32%` w ICBHI i `60,61%` w `HF-Type-1` — Yunting Model II ma wbudowane sprzętowe filtrowanie dolnopasmowe, skupiając `93,9%` energii w `80–400 Hz`). Przesterowanie (`|x| >= 0,99`) występuje w **`1 366 / 6 567` nagrań ($20{,}80\%$)** i jest silnie zależne od edycji konkursowej ($\chi^2 = 1085{,}31$, $V = 0{,}414$, $p_{\text{FDR}} < 0{,}001$).

**Pogłębiony audyt wycieków, dryfu edycji i jakości metadanych** ujawnił cztery krytyczne pułapki dla eksperymentów ML:
1. **Wyciek `156` pacjentów między `train2022` i `test2022/intra_test_json`:** Zgodnie z założeniem konkursu `intra_test` zawiera nagrania tych samych dzieci, co `train2022` (`0` wspólnych pacjentów dla `inter/2023/2024/2025`) — katalogów konkursowych nie wolno używać jako rozłącznego splitu pacjentów.
2. **8-krotny dryf etykiet między edycjami (`2022–2025`):** Odsetek nagrań z anomalią spada do zaledwie **`6,63%` w `test2024`** (`n = 1 704`) i skacze do **`52,02%` w `test2025`** (`n = 1 309`; trzeszczenia z `2,82%` do `45,91%`; $\chi^2 = 790{,}05$, $V = 0{,}353$, $p_{\text{FDR}} < 0{,}001$).
3. **`387` nagrań ($6{,}11\%$) z pustym `patient_id == ""`** (w tym `330` w `p1–p4`, najwięcej w `test2025`: `18,11%`): w pierwotnym, naiwnym `GroupShuffleSplit` po surowym `patient_id` wszystkie `387` anonimowych nagrań wpadało wspólnie do jednej grupy `""` (w całości w `train`, `0` w `test`). **Problem został naprawiony w [`src/dataset.py`](../../src/dataset.py)** (`SPRSoundDataset._load_dataset()`): anonimowe nagrania otrzymują deterministyczny klucz zastępczy `anon:{subdir}:{age}:{gender}` (**`84` grupy zastępcze** zamiast 1 mega-grupy), co przywraca zbalansowany podział grupowy (`290` anonimowych nagrań w `train` i `97` w `test`; łącznie `4 435 train / 1 902 test` na pełnych `6 337` plikach, przy praktycznie zerowym dryfie etykiet `crackles: 20,2% vs 20,3%`). Symulacja `StratifiedGroupKFold-5` na `safe_group_id` w `p1–p4` również potwierdza pełną stabilność (`28,16%–28,46%` `any_anomaly` w każdym foldzie).
4. **Spójność wieku i `record_annotation`:** Pacjent `66332023` ma `14` nagrań z wiekiem `2,5` lat i `3` z błędnym wpisem `55,0` lat; pole `record_annotation` jest puste w `3 013` nagraniach (`47,5%`), lecz w pozostałych `3 324` (`Normal/DAS/CAS/CAS & DAS`) jest w **100% zgodne** z `event_annotation`.

Dla **klasyfikacji binarnej (`Normal` vs `Abnormal`)** w głównym korpusie **`6 280` nagrań** udział klasy pozytywnej wynosi **$28{,}30\%$** (`1 777/6 280`, `pos_weight = 2,53`) oraz **$32{,}72\%$** na niezależnych jednostkach pacjenta (`389/1 189`, `pos_weight = 2,06`). W ujęciu **wieloetykietowym** niezbalansowanie jest skrajne dla furczeń (**`1,21%`** nagrań, `76/6 280`, `pos_weight = 81,63`), przy trzeszczeniach **`20,30%`** (`1 275`, `pos_weight = 3,93`) i świstach z `stridor` **`10,45%`** (`656`, `pos_weight = 8,57`). Współwystępowanie $\ge 2$ klas dotyczy **`3,65%`** nagrań (`229`, `label cardinality = 0,320`, `density = 0,107`). Cztery podstawowe lokalizacje osłuchu (`p1–p4`) są niemal idealnie zbalansowane (`23,7%–25,9%`) i wykazują pomijalny związek z patologiami ($V < 0{,}04$).

**Specyfika pediatryczna, klasteryzacja (`ICC`) i siła deskryptorów na nagraniach:** Wiek dziecka (mediana `5,0` lat, IQR `3,6` roku) silnie determinuje zarówno częstość patologii — zwłaszcza **świstów ($\chi^2 = 724{,}60$, $V = 0{,}340$, $p_{\text{FDR}} < 0{,}001$)** i `any_anomaly` ($V = 0{,}271$) — jak i **charakterystykę widmową całych nagrań**: środek ciężkości widma koreluje ujemnie z wiekiem ($\rho = -0{,}189$, $p = 1{,}6 \times 10^{-51}$), spadając z mediany **`223,2 Hz`** u niemowląt `< 1 rok` i **`199,7 Hz`** u dzieci `1–3 lata` do **`184,8–189,0 Hz`** u dzieci starszych (testy post-hoc `< 1 r.` vs `3–12 lat`: $r_{\text{rb}} = +0{,}60\text{--}0{,}61$, $p_{\text{FDR}} < 0{,}001$). Jednocześnie wielokrotne nagrania od tych samych dzieci (do `80`/pacjenta; top 5% jednostek = `24,89%` nagrań) powodują bardzo wysoką korelację wewnątrzklasową **`ICC(1) = 0,321–0,991`** (redukcja $N_{\text{eff}}$ o `58%–81%`). Na poziomie całych nagrań (`n = 6 280`) i pacjentów (`n = 1 189`) pojedyncze deskryptory mają znikomą moc dla trzeszczeń ($\eta^2 \le 0{,}008$, $|r_{\text{rb}}| \le 0{,}157$), umiarkowaną dla świstów (ZCR: $\eta^2 = 0{,}091$, $r_{\text{rb}} = +0{,}457$; centroid: $r_{\text{rb}} = +0{,}457$ — dzięki sprzętowemu tłumieniu `< 80 Hz` przez Yunting Model II) oraz niewielką dla furczeń (RMS: $r_{\text{rb}} = +0{,}311$, CF: $r_{\text{rb}} = -0{,}376$) — w każdym przypadku wyjaśniając $<10\%$ wariancji i jednoznacznie potwierdzając przewagę Mel-spektrogramów i głębokich sieci neuronowych.

---

## Zestawienie kluczowych statystyk i testów

### A. Charakterystyka rozkładów na poziomie nagrań ($n = 6\,280$, 4 kHz) — miary klasyczne vs odporne

| Parametr / Cecha | Średnia ± SD | Śr. ucięta 5% | Mediana (IQR) | MAD | Outliery IQR | Skośność (`raw → log1p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Długość całego nagrania [s] | 11,48 ± 3,06 | 11,45 | 9,22 (6,14) | 0,00 | 0 (0,0%) | 0,38 → 0,05 |
| Wartość skuteczna RMS | 0,0115 ± 0,0123 | 0,0100 | 0,0084 (0,0105) | 0,0069 | 303 (4,8%) | 5,37 → 4,95 |
| Współczynnik ZCR | 0,0793 ± 0,0103 | 0,0788 | 0,0781 (0,0115) | 0,0085 | 197 (3,1%) | 1,56 → 1,42 |
| Współczynnik szczytu (CF) | 55,16 ± 33,74 | 52,49 | 47,82 (42,79) | 30,22 | 193 (3,1%) | 1,20 → -0,21 |
| Centroid widmowy [Hz] | 193,65 ± 30,02 | 191,44 | 188,01 (31,07) | 22,37 | 207 (3,3%) | 5,23 → 1,38 |
| Szerokość pasma [Hz] | 128,05 ± 34,75 | 125,09 | 116,34 (46,74) | 31,15 | 134 (2,1%) | 2,80 → 0,88 |
| Częstotliwość spadkowa [Hz] | 292,06 ± 57,51 | 287,90 | 277,37 (66,41) | 41,67 | 89 (1,4%) | 5,56 → 1,28 |
| Płaskość widma (SFM) | 0,0006 ± 0,0067 | 0,0003 | 0,0002 (0,0003) | 0,0002 | 376 (6,0%) | 51,49 → 50,13 |

### B. Profil celu klasyfikacji binarnej i wieloetykietowej (z 95% CI Wilsona i `pos_weight`)

| Poziom | `Any anomaly` (binarne) | `Trzeszczenia` | `Świsty (z stridor)` | `Furczenia` | Współwystępowanie ($\ge 2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nagrania (`6 280`)** | **28,30%** `[27,2; 29,4]` (`pw=2,53`) | 20,30% (`pw=3,93`) | 10,45% (`pw=8,57`) | 1,21% (`pw=81,6`) | 3,65% (`card=0,320`) |
| **Pacjenci (`1 189`)** | **32,72%** `[30,1; 35,4]` (`pw=2,06`) | 23,47% (`pw=3,26`) | 15,56% (`pw=5,43`) | 3,20% (`pw=30,3`) | 9,00% (`card=0,422`) |

### C. Dryf między edycjami (`2022–2025`, poziom nagrań, $n = 6\,337$)

| Podzbiór (`subset`) | Nagrania | `Any anomaly` | `Trzeszczenia` | `Świsty` | `Furczenia` | Brak `patient_id` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train2022_json` | 1 772 | 26,47% | 19,36% | 11,63% | 1,02% | 0,00% |
| `test2022 / inter` | 347 | 30,55% | 11,82% | 23,63% | 0,00% | 0,00% |
| `test2022 / intra` *(156 pacj. z train2022!)* | 377 | 36,07% | 24,93% | 14,85% | 1,33% | 0,00% |
| `test2023_json` | 828 | 34,90% | 18,60% | 14,86% | 3,99% | 5,31% |
| **`test2024_json`** | 1 704 | **6,63%** | **2,82%** | **2,93%** | 1,00% | 6,22% |
| **`test2025_json`** | 1 309 | **52,02%** | **45,91%** | 11,38% | 0,31% | **18,11%** |

---

## Ograniczenia analizy
- `387` nagrań (`330` w `p1–p4`) nie posiada jawnego `patient_id` — grupowanie zastępcze `anon:{subdir}:{age}:{gender}` w `src/dataset.py` (`84` grupy) eliminuje sklejenie w jedną mega-grupę i utrzymuje nagrania dziecka z tej samej edycji w jednym podzbiorze, lecz nie pozwala rozróżnić dwojga różnych anonimowych dzieci identycznego wieku i płci w tej samej edycji (oraz nie wykrywa ponownej wizyty między edycjami).
- Jedyny dokładny duplikat binarny WAV w `6 567` plikach (`test2022_wav/41279835_14.1_0_p1_2050.wav` oraz `train2022_wav/41279835_14.1_0_p1_2945.wav`, SHA-256 `2ef5c2f392a4cd8c`) należy do **tego samego pacjenta `41279835`**, więc podział grupowy po `patient_id` gwarantuje brak wycieku `train ↔ test` (pozostaje jedynie pojedyncze podwojenie wagi jednego pliku). Ekstremalna rzadkość `rhonchi` (`1,21%` w `p1–p4`, `77 / 6 337` w pełnym zbiorze) ogranicza moc uczenia tej klasy wyłącznie z SPRSound.
- **Spójność mianowników (`6 280` vs `6 337`):** szczegółowe tabele EDA w tym raporcie obejmują główny korpus `p1–p4` (`n = 6 280`), natomiast potok integracji (`src/dataset.py`, `04_merged_summary.md`) włącza również `57` nagrań `p5–p8` z edycji 2025 (mapowanych jako `Other`, łącznie `n = 6 337`: `crackles = 1 281` / `20,21%`, `wheezes = 666` / `10,51%`, `rhonchi = 77` / `1,22%`).

## Rekomendowane figury PDF do pracy (`reports/figures/03_sprsound/`)

1. `subset_label_shift.pdf` — 8-krotny dryf etykiet między edycjami `test2024` a `test2025`.
2. `band_energy_distribution.pdf` — dowód bezstratności `8 kHz → 4 kHz` (`> 2 kHz`: `0,0001%`) i sprzętowej filtracji Yunting (`< 80 Hz`: `2,87%`).
3. `poor_quality_audit.pdf` oraz `recording_duration.pdf` — profil `230` nagrań `Poor Quality` oraz bimodalność długości nagrań (`9,22 / 15,36 s`).
4. `age_vs_spectral_centroid.pdf` oraz `age_group_anomaly.pdf` (z 95% CI Wilsona) — kluczowe zależności pediatryczne na poziomie nagrań.
5. `psd_pathology_and_age.pdf` oraz `example_mel_spectrograms.pdf` — profile PSD (klasy i grupy wiekowe) oraz 5 Mel-spektrogramów.
6. `anomaly_raw.pdf`, `anomaly_grouped.pdf`, `wheezes_4k_spectral_centroid.pdf`, `rhonchi_4k_audio_rms.pdf` i `spearman_corr.pdf`.
