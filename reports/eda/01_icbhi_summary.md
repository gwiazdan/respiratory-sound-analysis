# Esencja EDA 01 · Zbiór ICBHI 2017 (*Respiratory Sound Database*)

> **Własność SSOT (`ownership-matrix.md`):** Rozdział 2 (`ch:zbiory` → `tekst/zbiory/03_icbhi.tex`, `sec:icbhi`). Szczegóły potoku (`AudioPreprocessor`, podział, cechy) odsyłać do Rozdz. 3 (`\ref{sec:normalizacja}`, `\ref{sec:podzial}`, `\ref{sec:cechy}`).  
> **Źródło analizy:** [`notebooks/01_eda_icbhi.ipynb`](../../notebooks/01_eda_icbhi.ipynb)  
> **Eksport figur PDF:** `reports/figures/01_icbhi/` (53 pliki wektorowe PDF, czcionka `IBM Plex Sans`, Type 42, styl publikacyjny bez tytułów pod podpisy LaTeX)  
> **Jednostka analizy:** Całe nagrania osłuchowe ($n = 920$, 126 pacjentów) — **świadoma rezygnacja z segmentacji na cykle oddechowe**  
> **Częstotliwość referencyjna cech:** $4\,000\text{ Hz}$ (przepróbkowanie antyaliasingowe `resample_poly`; profile PSD po kanonicznym `default_preprocessor()` `_nolim`)  
> **Status i reprodukowalność:** Analiza eksploracyjna (brak wnioskowania przyczynowego; surowe dane *read-only*; `seed = 42`, rewizja Git `5dd5f5a`, Python `3.12.16`, `numpy==2.5.2`, `pandas==3.0.5`, `scipy==1.18.1`, `statsmodels==0.15.0`, `librosa`, `soundfile`)

---

## Synteza merytoryczna (do rozdziału o danych w pracy inżynierskiej)

Zbiór *Respiratory Sound Database* (ICBHI 2017) obejmuje **920 nagrań osłuchowych** (łącznie $5{,}49\text{ h}$ audio) pochodzących od **126 pacjentów** z ośrodków klinicznych w Portugalii i Grecji. Mimo że pliki adnotacji `.txt` zawierają ręcznie wyznaczone granice pojedynczych cykli oddechowych, **w analizie i całym potoku projektowym świadomie zrezygnowano z podziału nagrań na cykle**. Dzielenie nagrań na cykle wymuszałoby na docelowym systemie budowę osobnego modelu detekcji granic oddechu w fazie inferencji (szczególnie zawodnego przy głośnych szmerach ciągłych, artefaktach i nieregularnym oddechu), wprowadzając kaskadę błędów. Analiza bezpośrednio na poziomie **całych nagrań** zapewnia pełną spójność z klasą `ICBHIDataset` (`src/dataset.py`) oraz notatnikiem `04_merge_datasets.ipynb`. Czas trwania nagrań silnie koncentruje się wokół **`20,0 s`** (`821/920` plików, `89,24%`), jednak pozostałe `99` nagrań rozciąga się od **`7,86 s` do `86,20 s`** (średnia $21{,}49 \pm 8{,}31\text{ s}$), co w modelu wymaga stałych, niezależnych od faz okien czasowych lub globalnego poolingu czasowego.

Analiza celu uczenia maszynowego na poziomie **całych nagrań ($n = 920$)** oraz **niezależnych pacjentów ($n = 126$)** wykazuje wysoką częstość patologii: dla **klasyfikacji binarnej (`Normal` vs `Abnormal`)** udział klasy pozytywnej wynosi **$68{,}80\%$ na nagraniach** (`633/920`, `pos_weight = 0,45`) i **$73{,}02\%$ na pacjentach** (`92/126`, `pos_weight = 0,37`). W ujęciu **wieloetykietowym** na nagraniach dominują trzeszczenia ($54{,}24\%$, `499/920`, `pos_weight = 0,84`) przed świstami ($36{,}52\%$, `336/920`, `pos_weight = 1,74`), przy współwystępowaniu obu anomalii w **$21{,}96\%$ nagrań** (`202/920`, $\text{Jaccard} = 0{,}319$, $\varphi = 0{,}090$; na pacjentach $40{,}48\%$, $\text{Jaccard} = 0{,}554$). Dwa kluczowe ostrzeżenia etykietowe: (1) etykieta **`rhonchi` jest w ICBHI strukturalnie niezaadnotowana** (brak adnotacji $\neq$ prawdziwe zero — przy fuzji w `04_merge_datasets` wymaga maskowania funkcji straty!), oraz (2) **nawet u pacjentów z diagnozą `Healthy` w `7/35` nagrań ($20{,}0\%$) występują etykiety `crackles`/`wheezes`**, co zakazuje utożsamiania diagnozy klinicznej z obecnością szmeru dodatkowego.

**Audyt integralności surowych plików `.wav` i rozkładu energii pasmowej** dostarcza twardych dowodów inżynierskich dla całego potoku wstępnego przetwarzania (`AudioPreprocessor`): wszystkie `920` plików jest jednokanałowych (`0` duplikatów SHA-256, `0` nagrań cichych), przy mieszanej głębi bitowej (`792 PCM_24`, `128 PCM_16`). Aż **`522/920` nagrań ($56{,}74\%$)** zawiera przesterowane próbki (`|x| >= 0,99` — w tym `100%` `Litt3200` i `62,8%` `AKGC417L`; związek ze sprzętem $V = 0{,}396$, ze świstami $V = 0{,}145$, $p_{\text{FDR}} < 0{,}001$), a **`29` nagrań** ma wyraźną składową stałą (`|DC| > 0,01`, maks. `0,1901`). Kluczowym odkryciem widmowym jest rozkład energii: w `824` nagraniach natywnie `44,1 kHz` **powyżej `2 kHz` leży medianowo zaledwie `0,0052%` energii (`P95 = 0,2559%`)**, co dowodzi niemal bezstratności przepróbkowania do `4 000 Hz`. Jednocześnie **poniżej `80 Hz` skupia się aż `94,32%` surowej energii** (`P95 = 99,53%`), co fizycznie wyjaśnia, dlaczego przed filtracją górnoprzepustową (`AudioPreprocessor(f_hp=80)`) pasmo szmerów dodatkowych (`100–2000 Hz`) jest zagłuszone przez tony serca i artefakty ruchowe.

Krytycznym ryzykiem metodologicznym zbioru pozostaje **ekstremalne splątanie (*confounding*) diagnozy ze sprzętem i wysoka korelacja wewnątrzklasowa (`ICC`)**. Pacjenci z POChP stanowią $50{,}79\%$ kohorty (`64/126`), lecz generują **$86{,}20\%$ nagrań** (`793/920`, maks. `66`/pacjenta; top 5% pacjentów = `24,46%` nagrań). W efekcie `ICC(1)` po `patient_id` wynosi **`0,229–0,395`** (`DEFF = 2,42–3,45`), redukując efektywną próbę $N_{\text{eff}}$ z `920` do zaledwie **`267–381`**. **100% nagrań `AKGC417L` (`646`) i `Litt3200` (`60`) pochodzi wyłącznie z POChP**, a **100% nagrań osób zdrowych (`35`), URTI (`23`), rozstrzeni (`16`), zapalenia oskrzelików (`13`) i LRTI (`2`) nagrano wyłącznie `Meditronem`** ($V = 0{,}587$). `732` nagrania `mc` (`79,57%` nagrań) tworzą w rzeczywistości **`173` równoczesne sesje** (`133` wielokanałowe $\ge 2$ plików; niezgodność etykiet między kanałami tej samej sesji wynosi `60,9%` dla trzeszczeń i `33,8%` dla świstów). Symulacja podziału grupowego potwierdza wyższą stabilność `StratifiedGroupKFold(n_splits=5)` (udział `any_anomaly`: `68,48%–69,02%`) niż pojedynczego `GroupShuffleSplit`.

Po ujednoliceniu do `4 kHz` artefakt pasma Nyquista znika ($\eta^2$ płaskości spada z `0,747` do `0,010`), ale **rzeczywista sygnatura przetworników pozostaje bardzo silna** (Welch ANOVA i Kruskal $p_{\text{FDR}} < 0{,}001$, $\varepsilon^2$ do `0,291`, testy post-hoc wykazują m.in. $r_{\text{rb}} = +0{,}914$ dla szerokości pasma `AKGC417L` vs `Litt3200`). Dla samych patologii na poziomie całych nagrań (`n = 920`) pojedyncze globalne deskryptory mają znikomą moc dyskryminacyjną ($\varepsilon^2 \le 0{,}016$, $|r_{\text{rb}}| \le 0{,}150$ dla trzeszczeń; $\varepsilon^2 \le 0{,}009$, $|r_{\text{rb}}| \le 0{,}119$ dla świstów), co w połączeniu z profilami PSD (przed/po `AudioPreprocessor`) i Mel-spektrogramami bezpośrednio uzasadnia reprezentacje czasowo-częstotliwościowe i głębokie sieci neuronowe.

---

## Zestawienie kluczowych statystyk i testów

### A. Charakterystyka rozkładów na poziomie nagrań ($n = 920$, 4 kHz) — miary klasyczne vs odporne

| Parametr / Cecha | Średnia ± SD | Śr. ucięta 5% | Mediana (IQR) | MAD | Outliery IQR | Skośność (`raw → log1p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Długość całego nagrania [s] | 21,49 ± 8,31 | 20,04 | 20,00 (0,00) | 0,00 | 119 (12,9%) | 5,39 → 4,31 |
| Wartość skuteczna RMS | 0,1704 ± 0,1287 | 0,1614 | 0,1378 (0,1804) | 0,1237 | 13 (1,4%) | 1,00 → 0,74 |
| Współczynnik ZCR | 0,0261 ± 0,0229 | 0,0230 | 0,0218 (0,0143) | 0,0105 | 56 (6,1%) | 5,15 → 4,73 |
| Współczynnik szczytu (CF) | 6,55 ± 5,26 | 5,92 | 5,22 (3,34) | 2,34 | 82 (8,9%) | 6,71 → 0,96 |
| Centroid widmowy [Hz] | 137,35 ± 78,04 | 128,67 | 120,18 (68,14) | 48,68 | 50 (5,4%) | 2,88 → 0,23 |
| Szerokość pasma [Hz] | 241,93 ± 84,82 | 236,51 | 229,71 (99,26) | 73,77 | 34 (3,7%) | 1,04 → -0,11 |
| Częstotliwość spadkowa [Hz] | 240,28 ± 189,28 | 214,77 | 184,72 (146,99) | 96,07 | 60 (6,5%) | 2,95 → 0,38 |
| Płaskość widma (SFM) | 0,0027 ± 0,0104 | 0,0011 | 0,0006 (0,0013) | 0,0007 | 104 (11,3%) | 9,67 → 9,26 |

### B. Profil celu klasyfikacji binarnej i wieloetykietowej (z 95% CI Wilsona i `pos_weight`)

| Poziom | `Any anomaly` (binarne) | `Trzeszczenia` | `Świsty` | `Furczenia` | Współwystępowanie ($\ge 2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nagrania (`n=920`)** | **68,80%** `[65,7; 71,7]` (`pw=0,45`) | 54,24% (`pw=0,84`) | 36,52% (`pw=1,74`) | *Brak adnotacji ≠ 0* | 21,96% ($\text{Jaccard}=0{,}319$) |
| **Pacjenci (`n=126`)** | **73,02%** `[64,7; 80,0]` (`pw=0,37`) | 62,70% (`pw=0,59`) | 50,79% (`pw=0,97`) | *Brak adnotacji ≠ 0* | 40,48% ($\text{Jaccard}=0{,}554$) |

### C. Kluczowe testy zależności kategorycznych ($\chi^2$ / permutacyjny + V Craméra + BH-FDR)

| Zależność ($n = 920$ nagrań) | $\chi^2$ | $df$ | $p_{\text{FDR}}$ | V Craméra | Uwaga metodologiczna |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Diagnoza × Sprzęt nagrywający | 951,78 | 21 | $< 0{,}001$ | **0,587** | Test permutacyjny ($E_{\min}=0{,}07$) — silny *confounding* |
| Sprzęt nagrywający × Tryb (`mc`/`sc`) | 913,92 | 3 | $< 0{,}001$ | **0,997** | Niemal 1:1 sprzężenie sprzętu z trybem rejestracji |
| Przesterowanie (`\|x\|≥0,99`) × Sprzęt | 144,58 | 3 | $< 0{,}001$ | **0,396** | 100% `Litt3200` i 62,8% `AKGC417L` przesterowane |
| Przesterowanie (`\|x\|≥0,99`) × Świsty | 19,38 | 1 | $< 0{,}001$ | **0,145** | Ryzyko skrótu decyzyjnego przesterowania |
| Miejsce osłuchu × Trzeszczenia | 41,51 | 6 | $< 0{,}001$ | 0,212 | Istotna zależność anatomiczna |
| Miejsce osłuchu × Świsty | 3,51 | 6 | 0,7432 | 0,062 | Brak istotnej zależności od lokalizacji |

---

## Ograniczenia analizy
- Brak adnotacji `rhonchi` (strukturalny brak — nie traktować jako `0`), brak metadanych wieku/płci pacjentów w głównym pliku diagnoz.
- Klasy `Asthma` (`n=1`) i `LRTI` (`n=2`) uniemożliwiają wnioskowanie kliniczne; silna klasteryzacja pacjentów (`ICC` do `0,395`) ogranicza niezależną wielkość próby do `126` pacjentów.

## Rekomendowane figury PDF do pracy (`reports/figures/01_icbhi/`)

1. `band_energy_distribution.pdf` — dowód dominacji pasma `< 80 Hz` (`94,3%`) i bezstratności `4 kHz` (`> 2 kHz`: `0,005%`).
2. `confounding_diagnosis_equipment.pdf` — mapa ciepła splątania `diagnoza × sprzęt`.
3. `recording_duration.pdf` — rozkład długości całych nagrań (`7,86–86,20 s`, skupienie `89,2%` przy `20,0 s`).
4. `anomaly.pdf`, `diagnosis_anomaly.pdf`, `location_anomaly.pdf` — struktura klas nagrań i proporcje z 95% CI Wilsona.
5. `psd_equipment_raw_vs_hp80.pdf` oraz `psd_pathology_hp80.pdf` — profile PSD całych nagrań przed/po `AudioPreprocessor`.
6. `example_mel_spectrograms.pdf` — panel 4 reprezentatywnych Mel-spektrogramów (`Normal`, `Crackles`, `Wheezes`, `Both`).
7. `equipment_4k_spectral_bandwidth.pdf` i `spearman_corr.pdf` — przesunięcie sprzętowe i korelacje Spearmana w `4 kHz`.
