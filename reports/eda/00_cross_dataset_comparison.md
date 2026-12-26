# Synteza porównawcza surowych zbiorów danych (ICBHI 2017 · HF_Lung_V1 · SPRSound)

> **Własność SSOT w pracy inżynierskiej (`ownership-matrix.md`):** Rozdział 2 (`ch:zbiory`, planowana sekcja `tekst/zbiory/06_synteza.tex`, `sec:synteza_zbiorow`, `tab:synteza_surowych_zbiorow`) — wyłącznie synteza **trzech surowych baz** stanowiąca most do Rozdziału 3.  
> **Granice SSOT:** Statystyki połączonego korpusu (`17 022` nagrań, taksonomia `CAS/DAS`), algorytm normalizacji pasmowej (`AudioPreprocessor`), podział `train/val/test`, ekstrakcja cech oraz odszumianie należą do **Rozdziału 3 (`ch:preprocessing`)** — zob. [`04_merged_summary.md`](./04_merged_summary.md), [`../preprocessing/audio_preprocessor_report.md`](../preprocessing/audio_preprocessor_report.md) oraz [`../preprocessing/audio_preprocessing_summary.md`](../preprocessing/audio_preprocessing_summary.md). Wyniki klasyfikatorów należą do **Rozdziału 4 (`ch:modele`)** — zob. [`../models/classification_models_summary.md`](../models/classification_models_summary.md).  
> **Zakres techniczny:** Synteza z [`01_icbhi_summary.md`](./01_icbhi_summary.md), [`02_hf_lung_summary.md`](./02_hf_lung_summary.md) i [`03_sprsound_summary.md`](./03_sprsound_summary.md) na poziomie **całych nagrań**; wszystkie cechy akustyczne wyznaczono w jednolitym próbkowaniu **$4\,000\text{ Hz}$** (status: analiza eksploracyjna, surowe dane *read-only*, `seed = 42`, łącznie **180 wektorowych figur PDF** generowanych w `reports/figures/` przez notatniki `01–04`).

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
| **Przesterowanie (`\|x\|≥0,99`) / składowa stała** | **`56,74%`** (`100%` Litt3200; $V=0{,}396$ ze sprzętem); `29` z `\|DC\|>0,01` (maks. `0,190`) | **`9,53%`** ($V=0{,}290$ ze sprzętem); `0` z `\|DC\|>0,01` | **`20,80%`** na `6 567` plikach (`21,15%` na `6 337` zaadnot.; $V=0{,}414$ z edycją); `0` z `\|DC\|>0,01` |
| **Energia `< 80 Hz` (surowe WAV)** | **`94,32%`** (tony serca / artefakty) | **`60,61%` (`HF-Type-1`)** vs **`17,09%` (`Littmann 3200`)** | **`2,87%`** (wbudowany filtr HP Yunting) |
| **Energia `> 2 kHz` (dowód `4 kHz`)** | **`0,0052%`** (`P95 = 0,26%` dla 44,1 kHz) | `0%` (natywnie `4 kHz`) | **`0,0001%`** (`P95 = 0,0022%` dla 8 kHz) |
| **Długość całych nagrań [s]** | `7,86–86,20 s` (med. `20,00 s`, `89,2%` = `20 s`) | Równe **`15,00 s`** (stała 100%) | Bimodalne **`9,22 / 15,36 s`** (`2,34–15,36 s`) |
| **Binarne `Abnormal` (`pos_weight`)** | **68,80%** (`pw = 0,45`) | **60,99%** (`pw = 0,64`) | **28,30%\*\*** (`pw = 2,53`) |
| **Trzeszczenia (`crackles`)** | **54,24%** (`pw = 0,84`) | **35,27%** (`pw = 1,84`) | **20,30%\*\*** (`pw = 3,93`) |
| **Świsty + `stridor` (`wheezes`)** | **36,52%** (`pw = 1,74`) | **28,93%** (`wheezes`: `27,22%`, `stridor`: `2,71%`) | **10,45%\*\*** (`pw = 8,57`) |
| **Furczenia (`rhonchi`)** | **BRAK ADNOTACJI ($\neq 0$!)** | **12,70%** (`pw = 6,88`) | **1,21%\*\*** (`pw = 81,63`) |
| **Współwystępowanie ($\ge 2$ klasy)** | **21,96%** (`card = 0,908`) | **15,64%** (`card = 0,779`) | **3,65%\*\*** (`card = 0,320`) |
| **Mediana RMS / Centroid / BW (4 kHz)** | **`0,1378`** / `120,2 Hz` / `229,7 Hz` | **`0,0183`** / `379,4 Hz` / `403,8 Hz` | **`0,0084`** / `188,0 Hz` / `116,3 Hz` |
| **Główne ryzyko metodologiczne** | 100% splątanie `diagnoza × sprzęt`; przesterowanie `56,7%`; brak adnotacji `rhonchi`; `20%` nagrań `Healthy` ma szmery | 100% splątanie `Littmann ↔ Brak`; podział czasowy (2018–2019); tylko `76` sesji `HF-Type-1` (w potoku grupowanie dniowe `hf:day`) | **Wyciek `156` pacj. `train2022↔intra_test`**; **8× dryf `test2024` (`6,6%`) vs `test2025` (`52,0%`)**; `387` pustych ID (w `src/dataset.py` 84 grupy `anon:`); błąd `66332023` (`2,5`/`55,0` lat) |

*\*W SPRSound z wyłączeniem 3 błędnych wpisów wieku `55,0` lat u 2,5-letniego pacjenta `66332023`. W HF_Lung `266` nagrań bez faz `I`/`E` zawiera `78,2%` patologii (`67,3%` świstów i `8,7%` stridoru).*  
*\*\*Odsetki klas i mediany cech w kolumnie SPRSound pochodzą z głównego korpusu EDA `p1–p4` (`n = 6 280`, zob. `03_sprsound_summary.md`); potok `src/dataset.py` i `04_merged_summary.md` zachowują wszystkie `6 337` zaadnotowanych nagrań (z `57` plikami `p5–p8` jako `Other`: `crackles = 20,21%`, `wheezes = 10,51%`, `rhonchi = 1,22%`).*

---

## Most do Rozdziału 3 i Rozdziału 4 (bez naruszania granic SSOT)

Powyższe różnice pomiędzy trzema surowymi bazami generują cztery wymagania projektowe, które **Rozdział 2 jedynie diagnozuje**, a ich formalna realizacja znajduje się we wskazanych podrozdziałach-właścicielach:

1. **Przepróbkowanie do `4 000 Hz`, filtracja HP `80 Hz` i wyrównanie głośności → `\ref{sec:normalizacja}`:** surowe dane dostarczają twardego dowodu empirycznego: `< 0,006%` medianowej energii powyżej `2 kHz` (praktyczna bezstratność `4 kHz`), 34-krotna rozbieżność udziału energii `< 80 Hz` (`94,32%` ICBHI vs `60,61%` `HF-Type-1` vs `17,09%` `Littmann 3200` vs `2,87%` `Yunting`), `29` nagrań ze składową stałą w ICBHI oraz ponad 16-krotna rozpiętość median RMS między bazami (`0,1378` vs `0,0183` vs `0,0084`; 23,3-krotna między urządzeniami w `04_merged_summary.md`). Algorytm (`default_preprocessor()` `_nolim` i `denoising_preprocessor()` `_env20`) oraz pełną weryfikację opisują [`../preprocessing/audio_preprocessor_report.md`](../preprocessing/audio_preprocessor_report.md), [`../preprocessing/audio_preprocessing_summary.md`](../preprocessing/audio_preprocessing_summary.md) oraz [`04_merged_summary.md`](./04_merged_summary.md).
2. **Harmonizacja etykiet i strukturalny brak `rhonchi` w ICBHI → `\ref{sec:ujednolicenie}` i `\ref{sec:eda_jednolity}`:** odmienne proporcje bazowe patologii (`68,80%` / `60,99%` / `28,30%`), rzadkość `stridor` (`2,71%` w `HF_Lung_V1`) oraz brak adnotacji `rhonchi` w ICBHI ($\neq 0$) wymagają wspólnego schematu etykiet i weryfikacji bilansu po scaleniu (zob. [`04_merged_summary.md`](./04_merged_summary.md)).
3. **Podział niezależny od pacjenta/sesji i kontrola wycieków → `\ref{sec:podzial}`:** wysoka klasteryzacja (`ICC` do `0,40` w ICBHI, `0,47` w `76` sesjach `HF-Type-1`, `0,99` w SPRSound), wyciek `156` pacjentów w `SPRSound` (`train2022 ↔ intra_test`), `387` pustych `patient_id` i `1` duplikat SHA-256 wymuszają podział grupowy oraz zachowanie czasowego podziału `HF_Lung_V1`.
4. **Reprezentacja sygnału i protokół oceny modeli → `\ref{sec:cechy}` i `\ref{ch:modele}`:** trzy odmienne reżimy długości nagrań (`2,34–86,20 s`) oraz znikoma moc dyskryminacyjna pojedynczych deskryptorów globalnych (`< 10%` wariancji patologii) motywują reprezentacje czasowo-częstotliwościowe (log-Mel) oraz ewaluację per domena w [`../models/classification_models_summary.md`](../models/classification_models_summary.md).
