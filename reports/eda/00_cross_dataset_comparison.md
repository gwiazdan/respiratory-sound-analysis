# Synteza porównawcza zbiorów danych (ICBHI 2017 · HF_Lung_V1 · SPRSound)

> Dokument syntetyzujący wyniki pogłębionej eksploracji na poziomie **całych nagrań** z [`01_icbhi_summary.md`](./01_icbhi_summary.md), [`02_hf_lung_summary.md`](./02_hf_lung_summary.md), [`03_sprsound_summary.md`](./03_sprsound_summary.md) oraz zintegrowanego raportu [`04_merged_summary.md`](./04_merged_summary.md) na potrzeby rozdziału metodologicznego pracy inżynierskiej oraz potoku integracji [`04_merge_datasets.ipynb`](../../notebooks/04_merge_datasets.ipynb). Wszystkie cechy akustyczne wyznaczono w jednolitym próbkowaniu **$4\,000\text{ Hz}$** (status: analiza eksploracyjna, surowe dane *read-only*, `seed = 42`, łącznie **180 wektorowych figur PDF** w `reports/figures/`).

---

## Decyzja metodologiczna: analiza i klasyfikacja na poziomie całych nagrań (bez segmentacji na cykle)

We wszystkich trzech notatnikach EDA (`01–03`) oraz w całym potoku uczenia maszynowego (`src/dataset.py`, `src/data_pipeline.py`, `04_merge_datasets.ipynb`) **świadomie zrezygnowano z podziału nagrań na ręcznie wyznaczone cykle oddechowe**. Przemawiają za tym cztery twarde argumenty inżynierskie i empiryczne:

1. **Brak praktycznej użyteczności segmentacji w inferencji:** Uzależnienie klasyfikatora od ręcznie wyznaczonych granic cykli wymusza budowę i utrzymanie osobnego modelu detekcji faz wdechu/wydechu przed właściwą klasyfikacją patologii, co wprowadza kaskadową propagację błędów w warunkach rzeczywistego osłuchu.
2. **Bezpośredni dowód empiryczny z `HF_Lung_V1` (`266` nagrań bez faz `I`/`E`):** W `HF_Lung_V1` aż `266` nagrań nie posiada adnotacji faz `I`/`E`, a jednocześnie **`78,20%` (`208/266`) z nich zawiera patologie** — w tym **`67,29%` świstów** i **`8,65%` stridoru** (ponieważ głośne szmery ciągłe zacierają granice faz oddechowych nawet dla doświadczonych klinicystów). Podejście oparte na cyklach systematycznie odrzuca najcięższe przypadki szmerów ciągłych; analiza na poziomie całych nagrań **odzyskuje 100% korpusu (`9 765` nagrań)**.
3. **Brak jednorodnej definicji cyklu między zbiorami:** ICBHI udostępnia granice pełnych cykli oddechowych, `HF_Lung_V1` osobne znaczniki wdechów (`I`) i wydechów (`E`), a SPRSound zdarzenia na nieregularnych oddechach dziecięcych. Jedyną wspólną, nieobciążoną jednostką pomiędzy wszystkimi bazami jest **całe nagranie osłuchowe** (przetwarzane następnie stałymi oknami czasowymi lub globalnym poolingiem czasowym / mechanizmem uwagi w sieci neuronowej).
4. **Pełna spójność EDA z potokiem modelowania:** Statystyki rozkładów cech, proporcje klas, wagi `pos_weight`, korelacje wewnątrzklasowe `ICC` i testy statystyczne odpowiadają dokładnie tym samym obserwacjom, które trafiają do `04_merge_datasets.ipynb` i modeli klasyfikacji binarnej oraz wieloetykietowej.

---

## Tabela porównawcza trzech baz danych (poziom całych nagrań)

| Kryterium | ICBHI 2017 | HF_Lung_V1 | SPRSound (2022–2025) |
| :--- | :---: | :---: | :---: |
| **Populacja kliniczna** | Dorośli (głównie POChP) + nieliczni zdrowi | Dorośli szpitalni (TSECC, RCC/RCW) | **Pediatryczna** (mediana 5,0 lat, 0–16,8 lat*) |
| **Nagrania zaadnotowane** | **920** ($5{,}49\text{ h}$) | **9 765** ($40{,}69\text{ h}$, w tym odzyskane **266 bez faz I/E**; IP: 4 192 bez `.txt`) | **6 337** ($20{,}17\text{ h}$; **6 280** w `p1–p4` + `57` w `p5–p8`; **230 `Poor Quality`**) |
| **Jednostki niezależne i klasteryzacja (`ICC`)** | **126 pacjentów** (maks. 66 nagr./pacj.); `173` sesje `mc`; `ICC = 0,23–0,40` (`N_eff ≈ 267–381`) | Brak `patient_id`; `HF-Type-1`: **tylko `76` sesji** (maks. 102 klip./sesję; `ICC = 0,36–0,47`, `N_eff ≈ 159–206`!); `steth`: ~408–531 wizyt | `859` unikalnych ID (maks. 80 nagr./pacj.) + **`387` bez ID** (`1 189` jedn. w `p1–p4`); `ICC = 0,32–0,99` (`-58%` do `-81%` $N_{\text{eff}}$) |
| **Sprzęt nagrywający** | 4 urządzenia (`AKGC417L` 70,2%, `Meditron` 13,8%, `LittC2SE` 9,5%, `Litt3200` 6,5%) | 2 urządzenia (`HF-Type-1` 53,88%, `3M Littmann 3200` 46,12%) | 1 urządzenie (`Yunting Model II` 100%) |
| **Format i próbkowanie WAV** | Mono; `792 PCM_24`, `128 PCM_16`; **4 / 10 / 44,1 kHz**; `0` duplikatów | Mono; `PCM_16`; **4 kHz**; `0` duplikatów | Mono; `PCM_16`; **8 kHz**; **`1` duplikat SHA-256** |
| **Klipowanie (`\|x\|≥0,99`) / DC offset** | **`56,74%`** (`100%` Litt3200; $V=0{,}396$ ze sprzętem); `29` z `\|DC\|>0,01` (maks. `0,190`) | **`9,53%`** ($V=0{,}290$ ze sprzętem); `0` z `\|DC\|>0,01` | **`20,80%`** ($V=0{,}414$ z edycją); `0` z `\|DC\|>0,01` |
| **Energia `< 80 Hz` (surowe WAV)** | **`94,32%`** (tony serca / artefakty) | **`60,61%` (`HF-Type-1`)** vs **`17,09%` (`Littmann 3200`)** | **`2,87%`** (wbudowany filtr HP Yunting) |
| **Energia `> 2 kHz` (dowód `4 kHz`)** | **`0,0052%`** (`P95 = 0,26%` dla 44,1 kHz) | `0%` (natywnie `4 kHz`) | **`0,0001%`** (`P95 = 0,0022%` dla 8 kHz) |
| **Długość całych nagrań [s]** | `7,86–86,20 s` (med. `20,00 s`, `89,2%` = `20 s`) | Równe **`15,00 s`** (stała 100%) | Bimodalne **`9,22 / 15,36 s`** (`2,34–15,36 s`) |
| **Binarne `Abnormal` (`pos_weight`)** | **68,80%** (`pw = 0,45`) | **60,99%** (`pw = 0,64`) | **28,30%** (`pw = 2,53`) |
| **Trzeszczenia (`crackles`)** | **54,24%** (`pw = 0,84`) | **35,27%** (`pw = 1,84`) | **20,30%** (`pw = 3,93`) |
| **Świsty + `stridor` (`wheezes`)** | **36,52%** (`pw = 1,74`) | **28,93%** (`wheezes`: `27,22%`, `stridor`: `2,71%`) | **10,45%** (`pw = 8,57`) |
| **Furczenia (`rhonchi`)** | **BRAK ADNOTACJI ($\neq 0$!)** | **12,70%** (`pw = 6,88`) | **1,21%** (`pw = 81,63`) |
| **Współwystępowanie ($\ge 2$ klasy)** | **21,96%** (`card = 0,908`) | **15,64%** (`card = 0,779`) | **3,65%** (`card = 0,320`) |
| **Mediana RMS / Centroid / BW (4 kHz)** | **`0,1378`** / `120,2 Hz` / `229,7 Hz` | **`0,0183`** / `379,4 Hz` / `403,8 Hz` | **`0,0084`** / `188,0 Hz` / `116,3 Hz` |
| **Główne ryzyko metodologiczne** | 100% *confounding* `diagnoza × sprzęt`; klipowanie `56,7%`; brak adnotacji `rhonchi`; `20%` nagrań `Healthy` ma szmery | 100% *confounding* `Littmann ↔ Brak`; split czasowy (2018–2019); tylko `76` sesji `HF-Type-1` | **Wyciek `156` pacj. `train2022↔intra_test`**; **8× dryf `test2024` (`6,6%`) vs `test2025` (`52,0%`)**; `387` pustych ID; błąd `66332023` (`2,5`/`55,0` lat) |

*\*W SPRSound z wyłączeniem 3 błędnych wpisów wieku `55,0` lat u 2,5-letniego pacjenta `66332023`. W HF_Lung `266` nagrań bez faz `I`/`E` zawiera `78,2%` patologii (`67,3%` świstów i `8,7%` stridoru).*

---

## Kluczowe implikacje inżynierskie dla klasyfikacji binarnej i wieloetykietowej (`04_merge_datasets` i trening modeli)

1. **Ilościowy dowód na `4 000 Hz` i filtrację `AudioPreprocessor(f_hp=80)`:** W natywnych nagraniach `44,1 kHz` (ICBHI) i `8 kHz` (SPRSound) powyżej granicy Nyquista `2 000 Hz` leży medianowo **`< 0,006%` energii** (`P95 <= 0,26%`), więc resampling antyaliasingowy do `4 kHz` jest praktycznie bezstratny. Jednocześnie rozkład energii poniżej `80 Hz` diametralnie różnicuje bazy i urządzenia: **`94,32%` w ICBHI**, **`60,61%` w `HF-Type-1`**, **`17,09%` w `Littmann 3200`** i **`2,87%` w `Yunting Model II`**. Wyjaśnia to zarówno ponad 16-krotną różnicę surowego RMS między nagraniami (`0,1378` vs `0,0183` vs `0,0084`), jak i silny efekt przetwornika oraz uzasadnia filtr górnoprzepustowy `80 Hz` (usuwający także DC offset do `0,19` w ICBHI) oraz normalizację energii w paśmie `100–400 Hz`.
2. **Rozróżnienie zadania binarnego vs wieloetykietowego, strukturalny brak `rhonchi` w ICBHI i taksonomia CAS/DAS:**
   - W zadaniu **binarnym (`Normal` vs `Abnormal`)** trzy zbiory mają wyraźnie różne proporcje bazowe (na nagraniach: ICBHI `68,80%`, HF_Lung `60,99%`, SPRSound `28,30%`), które po scaleniu dają globalnie niemal idealny balans **`49,25%`** (`8 383 / 17 022`, `pos_weight = 1,03`), lecz nadal wymagają stratyfikacji po `(dataset_source, any_anomaly)` i raportowania metryk per domena.
   - W zadaniu **wieloetykietowym (`crackles`, `wheezes`, `rhonchi`)** w `src/dataset.py` i `src/data_pipeline.py` zachowano **brak strukturalny `pd.NA` ($\neq 0$)** dla `920` nagrań ICBHI (dzięki czemu `rhonchi` ma prawdziwy udział `8,18%` na `16 102` zaadnotowanych nagraniach i `pos_weight = 11,23`); podczas treningu funkcja straty (`BCEWithLogitsLoss`) powinna **maskować składową `rhonchi` dla rekordów z `pd.NA`**.
   - W ujęciu nadrzędnym **CAS / DAS** (`das = crackles`, `cas = wheezes | rhonchi` w logice Kleene'a; szczegóły w [`04_merged_summary.md`](./04_merged_summary.md)) obie klasy są niemal równo zbalansowane (**`DAS = 30,69%`**, **`CAS = 29,05%`**, $\varphi = +0{,}034$), a aż **`21,36%`** nagrań `CAS` stanowią wyłącznie furczenia bez świstów.
3. **Higiena podziału danych, klasteryzacja (`ICC`) i wycieki:** Wszystkie trzy bazy wykazują silną zależność wewnątrzklasową (`ICC` od `0,36` w ICBHI/HF_Lung do `0,99` w SPRSound; w `HF-Type-1` `5 261` nagrań pochodzi z zaledwie `76` sesji!). Wymusza to:
   - w ICBHI: podział wyłącznie po `patient_id` (najlepiej `StratifiedGroupKFold-5`),
   - w HF_Lung: zachowanie separacji sesyjno-czasowej (z kontrolą przesunięcia rozkładu `train`/`test`),
   - w SPRSound: **zakaz używania katalogów `train2022`/`test2022_intra` jako splitu** (`156` wspólnych pacjentów!), naprawę `387` pustych `patient_id == ""` kluczami zastępczymi (`safe_group_id`) przed `GroupShuffleSplit`, deduplikację `1` duplikatu WAV oraz kontrolę 8-krotnego dryfu między `test2024` a `test2025`.
4. **Obsługa zróżnicowanych długości nagrań i przewaga spektrogramów:** Ponieważ długości całych nagrań wahają się od `2,34 s` do `86,20 s` (ICBHI `~20 s`, HF_Lung dokładnie `15,0 s`, SPRSound bimodalnie `9,22 / 15,36 s`), a pojedyncze globalne deskryptory uśrednione po całym nagraniu wyjaśniają `< 10%` wariancji patologii (w ICBHI i HF_Lung `< 5%`), docelowe architektury powinny operować na **Mel-spektrogramach** w stałych, niezależnych od faz oknach czasowych (lub z agregacją czasową typu *attention pooling / MIL*) po uprzednim oczyszczeniu sygnału w `AudioPreprocessor`.
