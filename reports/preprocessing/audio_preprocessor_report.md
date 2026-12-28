# Raport techniczny · Zasada działania preprocesora audio (`src/audio.py`)

> **Zakres dokumentu:** Szczegółowa specyfikacja inżynierska, formalny opis matematyczny, uzasadnienie rozdzielenia wariantów `_nolim` i `_env20`, empiryczna weryfikacja na pełnym korpusie (`n = 17 022` nagrań) oraz integracja z całym potokiem projektu.  
> **Źródła kodu i testów:** [`src/audio.py`](../../src/audio.py), [`src/data_pipeline.py`](../../src/data_pipeline.py), [`src/runtime.py`](../../src/runtime.py), [`src/classification/workflow.py`](../../src/classification/workflow.py), [`src/denoising/inference.py`](../../src/denoising/inference.py), [`tests/test_preprocessing_and_optimization.py`](../../tests/test_preprocessing_and_optimization.py), [`tests/test_loudness_and_wavelets.py`](../../tests/test_loudness_and_wavelets.py), [`tests/test_preprocessing_audit_fixes.py`](../../tests/test_preprocessing_audit_fixes.py).  
> **Powiązane raporty:** [`../eda/04_merged_summary.md`](../eda/04_merged_summary.md) (EDA połączonego zbioru), [`./audio_preprocessing_summary.md`](./audio_preprocessing_summary.md) (zbiorczy raport normalizacji i odszumiania).

---

## 1. Problem inżynierski i przesłanki empiryczne z surowych danych ($n = 17\,022$)

Nagrania w połączonym korpusie pochodzą z **sześciu heterogenicznych przetworników** (`AKG C417L Microphone`, `WelchAllyn Meditron Master Elite Stethoscope`, `3M Littmann Classic II SE Stethoscope`, `HF-Type-1 Device`, `3M Littmann 3200 Electronic Stethoscope`, `Yunting Model II Stethoscope`) o różnych charakterystykach przenoszenia, czułościach toru analogowo-cyfrowego oraz natywnych częstotliwościach próbkowania (`4 / 8 / 10 / 44,1 kHz`). Analiza eksploracyjna (`01–04`) ujawniła cztery fizyczne źródła przesunięcia domenowego (*domain shift*), które uniemożliwiają bezpośrednie podawanie surowych plików `.wav` na wejście modeli:

1. **Praktyczna bezstratność przepróbkowania do `4 000 Hz`:** powyżej częstotliwości Nyquista $f_N = 2\,000\text{ Hz}$ we wszystkich 6 urządzeniach (w tym `44,1 kHz` w ICBHI i `8 kHz` w SPRSound) leży medianowo **`≤ 0,01%` całkowitej energii widmowej**.
2. **34-krotna rozbieżność energii podakustycznej `< 80 Hz`:** udział energii poniżej `80 Hz` (tony serca, artefakty ruchowe, składowa stała DC w `29` nagraniach ICBHI) wynosi od **`2,87%`** w `Yunting Model II` (wbudowany filtr HP) i **`17,45%`** w `3M Littmann 3200`, przez **`60,61%`** w `HF-Type-1`, aż po **`93,40%–98,61%`** w przetwornikach ICBHI.
3. **Ponad 23-krotna rozpiętość poziomu głośności (`RMS`):** mediana ramkowego RMS w `4 kHz` waha się od `0,0078` (`Yunting Model II`) do `0,1820` (`AKG C417L`) — ponad `27 dB` różnicy, generującej pozorny efekt Simpsona między głośnością a patologią ($r_{\text{rb}} = +0{,}3976$).
4. **Wysoka impulsowość i przesterowanie surowych nagrań:** `16,41%` nagrań (`2 793 / 17 022`) posiada przesterowane próbki (`|x| ≥ 0,99`), a nagrania `Yunting Model II` i `Litt3200` cechują się wysokim współczynnikiem szczytu (*Crest Factor*). Z tego powodu **naiwna normalizacja szczytowa (*peak normalization*)** uzależnia wzmocnienie od pojedynczego artefaktu/stuknięcia, natomiast **globalna normalizacja RMS** byłaby zdominowana przez energię tonów serca `< 80 Hz` oraz pauzy ciszy.

---

## 2. Schemat blokowy potoku przetwarzania

Preprocesor jest deterministyczną, ślepą (tj. niewymagającą informacji o etykiecie ani stetoskopie) transformacją wykonywaną **niezależnie na każdym pełnym nagraniu** po ujednoliceniu do `4 000 Hz` mono `float32`:

```mermaid
flowchart LR
    A["Surowy plik WAV\n(mono / stereo → mono float32)"] --> B["Resampling antyaliasingowy\nresample_poly → 4 000 Hz\n(src/data_pipeline.py)"]
    B --> C["Etap 1 · Filtr HP 80 Hz\nButterworth 4. rz. (sosfiltfilt)\n→ y_clean (bez DC i tonów serca)"]
    C --> D["Etap 2 · Pasmo referencyjne\nBP Butterworth 4. rz. 100–400 Hz\n(sosfiltfilt) → y_band"]
    D --> E["Etap 3 · Estymacja RMS_band\nRamki 50 ms (200 próbek)\nBramka ciszy: rms > 1e-3 · P95\nŚrednia ucięta [P30, P85]"]
    E --> F["Etap 4 · Wzmocnienie liniowe\ng = min(0,025 / (RMS_band + 1e-12), 1e4)"]
    C --> G["Skalowanie liniowe\nu = g · y_clean"]
    F --> G
    G --> H1["default_preprocessor()\nlimiter = 'none' (_nolim)\n→ Klasyfikatory (07–14) i EDA (01–04)"]
    G --> H2["denoising_preprocessor()\nlimiter = 'envelope' 20 ms (_env20)\n→ Odszumiacze (05–06): |out| ≤ 0,99"]
```

---

## 3. Formalny opis matematyczny kolejnych etapów (`src/audio.py`)

### Etap 0 · Wczytanie i ujednolicenie częstotliwości próbkowania (`_load_feature_audio`)
Sygnał wejściowy wczytywany jest w `float32` (`soundfile.read`); nagrania wielokanałowe sprowadzane są do mono średnią arytmetyczną kanałów. Jeśli natywna częstotliwość próbkowania różni się od docelowej $f_s = 4\,000\text{ Hz}$, wykonywane jest wielofazowe przepróbkowanie antyaliasingowe `scipy.signal.resample_poly(audio, 4000, sr)`.

### Etap 1 · Zerofazowa filtracja górnoprzepustowa ($f_{\text{hp}} = 80\text{ Hz}$)
Na sygnale $x \in \mathbb{R}^N$ stosowany jest dwukierunkowy (zerofazowy) filtr górnoprzepustowy Butterwortha 4. rzędu w postaci kaskady sekcji bikwadratowych (`sos`):
$$y_{\text{clean}} = \operatorname{sosfiltfilt}(H_{\text{hp}, 4}(f_{\text{hp}}=80\text{ Hz}),\; x), \qquad y_{\text{clean}} \in \mathbb{R}^N \text{ (`float64`)}.$$
- **Zerowe przesunięcie fazowe:** przebieg w przód i wstecz zachowuje lokalną symetrię i strukturę czasową impulsów trzeszczeń (*crackles*, `5–20 ms`), nie rozmywając ich fazowo.
- **Tłumienie `< 80 Hz`:** dwukrotne przejście przez filtr 4. rzędu daje efektywne nachylenie **48 dB/oktawę**, usuwając składową stałą DC, tony serca (`20–70 Hz`) i artefakty ruchowe przy nienaruszonym paśmie szmerów oddechowych (`≥ 80 Hz`).
- **Bezpieczny fallback dla ultrakrótkich klipów:** `sosfiltfilt` wymaga minimalnej długości sygnału $N_{\min} = 3 \cdot (2 \cdot n_{\text{sos}} + 1) + 1$ (`22` próbki dla samego HP, `34` próbki dla pary HP+BP). Dla krótszych fragmentów preprocesor bezpiecznie odejmuje średnią (DC offset) zamiast zgłaszać wyjątek.

### Etap 2 · Wydzielenie pasma referencyjnego szmeru pęcherzykowego ($100\text{–}400\text{ Hz}$)
Wyłącznie na potrzeby estymacji poziomu bazowego wyznaczany jest pomocniczy sygnał pasmowoprzepustowy:
$$y_{\text{band}} = \operatorname{sosfiltfilt}(H_{\text{bp}, 4}(100\text{ Hz},\; 400\text{ Hz}),\; y_{\text{clean}}).$$
Zakres **`100–400 Hz`** odpowiada pasmu fizjologicznego szmeru pęcherzykowego (*vesicular breath sound*), który jest obecny na każdym z 6 przetworników — także na `Yunting Model II` silnie tłumiącym częstotliwości `> 400 Hz`. Dzięki temu wysoka energia świstów (`400–1200 Hz`) lub drobnych trzeszczeń (`600–2000 Hz`) nie zawyża mianownika i nie powoduje niepożądanego „ściszania” patologii.

### Etap 3 · Bramkowana estymacja poziomu bazowego w ramkach `50 ms` (`_trimmed_frame_rms`)
Sygnał $y_{\text{band}}$ dzielony jest na $M = \lfloor N / L \rfloor$ niepokrywających się ramek o długości $L = \lfloor f_s \cdot 0{,}05 \rfloor = 200$ próbek (`50 ms`). Dla każdej ramki wyznaczana jest wartość skuteczna:
$$r_m = \sqrt{\frac{1}{L}\sum_{k=0}^{L-1} y_{\text{band}}[mL + k]^2}, \qquad m = 0, \dots, M - 1.$$
Następnie stosowany jest dwustopniowy mechanizm odporności:
1. **Niezmiennicza na skalę bramka ciszy / dropoutów:** wyznaczany jest 95. percentyl $r_{P95} = P_{95}(\{r_m\})$ i do puli aktywnej $\mathcal{A}$ trafiają wyłącznie ramki spełniające $r_m > 10^{-3} \cdot r_{P95}$ (`-60 dB` poniżej szczytowego poziomu aktywności). Zapobiega to załamaniu mianownika (i wybuchowi wzmocnienia) w nagraniach z długimi odcinkami zerowego paddingu lub przerwami w rejestracji.
2. **Średnia ucięta z przedziału $[P_{30}, P_{85}]$:**
   $$\text{RMS}_{\text{band}} = \frac{1}{|\mathcal{V}|}\sum_{r \in \mathcal{V}} r, \qquad \mathcal{V} = \{r \in \mathcal{A} : P_{30}(\mathcal{A}) \le r \le P_{85}(\mathcal{A})\}.$$
   Dolne odcięcie $P_{30}$ odrzuca ciche pauzy między fazami oddechu, natomiast górne odcięcie $P_{85}$ odrzuca krótkotrwałe głośne artefakty (stuknięcia głowicą, kaszel, przesterowania).

### Etap 4 · Skalowanie liniowe wzmocnieniem ograniczonym z góry
Sygnał oczyszczony $y_{\text{clean}}$ (w całym paśmie `80–2000 Hz`) jest skalowany stałym dla całego nagrania współczynnikiem liniowym:
$$g = \min\!\left(\frac{\text{target\_rms}}{\text{RMS}_{\text{band}} + 10^{-12}},\; \text{max\_gain}\right), \qquad u = g \cdot y_{\text{clean}},$$
gdzie domyślnie **`target_rms = 0,025`** oraz **`max_gain = 10^4`**.
- Wybór `target_rms = 0,025` dla pasma `100–400 Hz` daje około **`32 dB` zapasu szczytowego** względem progu `1,0` oraz ustawia pełnopasmowe RMS w okolicach `~0,04–0,07` (mediana `0,0491` ramkowego / `0,0685` globalnego RMS). Dzięki temu w klasyfikatorach transformerowych (`BEATs`, `ATST-Frame`, `OPERA-CT`, `Audio-JEPA`) wyłączono dodatkową globalną normalizację `normalise_rms(0.05)` (`target_rms=None if USE_PREPROCESSOR else 0.05`), eliminując podwójne skalowanie.
- Skalowanie stałym $g$ w całym paśmie jest w 100% **liniowe** — zachowuje proporcje widmowe między podpasmami i nie generuje żadnych harmonicznych ani zniekształceń intermodulacyjnych.

### Etap 5 · Konfigurowalne limitowanie szczytów (`LimiterMode`)

Klasa bazowa `_BaseAudioNormalizer` obsługuje cztery tryby limitowania (`limiter: Literal["none", "envelope", "tanh", "clip"]`):

| Tryb (`limiter`) | Wzór / mechanizm | Zniekształcenia harmoniczne | Gwarancja `\|out\| ≤ ceiling` | Przeznaczenie |
| :--- | :--- | :---: | :---: | :--- |
| **`"none"`** *(kanoniczny dla klasyfikatorów)* | $\tilde{x}_n = u_n$ | **Zero** | Nie (`float32`/`float16`) | **`default_preprocessor()`** (`_nolim`) — klasyfikatory `07–14` i EDA `01–04` |
| **`"envelope"`** *(kanoniczny dla odszumiaczy)* | Zerofazowy lookahead obwiedniowy Hanna (`20 ms`) | **Minimalne** (wolnozmienna obwiednia $C^1$) | **Tak** (ściśle `≤ 0,99`) | **`denoising_preprocessor()`** (`_env20`) — odszumiacze `05–06` |
| `"tanh"` *(historyczny / ablacje)* | Kompresja `tanh` powyżej `soft_knee` do `ceiling` | Średnie (nieparzyste harmoniczne powyżej kolana) | Tak (`< ceiling`) | Porównania historyczne (`07b`) |
| `"clip"` *(historyczny)* | Twarde przycięcie $\operatorname{clip}(u_n, -C, C)$ | Silne (szerokopasmowe obcinanie szczytów) | Tak (`≤ C`) | Tylko testy porównawcze |

#### Dowód poprawności zerofazowego limitera obwiedniowego (`_envelope_limit`)
Niech $C = \text{ceiling} = 0{,}99$, a nieparzysta szerokość okna wynosi $W = 2H + 1 = \max(3,\; \operatorname{round}(f_s \cdot 0{,}020) \mid 1) = 81$ próbek (`20,25 ms` przy `4 kHz`, półszerokość $H = 40$). Jeśli $\max_n |u_n| \le C$, sygnał zwracany jest **bez żadnej modyfikacji** (identyczność bitowa). W przeciwnym razie:
1. Chwilowe wymagane tłumienie:
   $$g_{\text{raw}}[n] = \begin{cases} C / |u_n|, & |u_n| > C, \\ 1, & |u_n| \le C. \end{cases}$$
2. Symetryczna dylatacja minimalna (lookahead w przód i w tył o $H$ próbek z uzupełnieniem brzegowym `mode="nearest"`):
   $$g_{\min}[n] = \min_{|k| \le H} g_{\text{raw}}[n + k].$$
3. Splot z unormowanym, dodatnim jądrem Hanna $h$ o tej samej szerokości $W$ ($\sum_{m=-H}^{H} h[m] = 1$, $h[m] \ge 0$, symetryczne $h[-m] = h[m]$):
   $$g_{\text{smooth}}[n] = \sum_{m=-H}^{H} h[m]\, g_{\min}[n - m], \qquad \tilde{x}_n = g_{\text{smooth}}[n] \cdot u_n.$$

**Własności wynikające bezpośrednio z konstrukcji:**
- **Ścisłe ograniczenie amplitudy w każdym punkcie:** dla każdego $m \in [-H, H]$ zachodzi $n \in [(n-m)-H,\; (n-m)+H]$, skąd $g_{\min}[n - m] \le g_{\text{raw}}[n]$. Ponieważ $h$ stanowi kombinację wypukłą ($\sum h[m] = 1, h[m] \ge 0$), zachodzi $g_{\text{smooth}}[n] \le g_{\text{raw}}[n]$, a zatem **zawsze** $|\tilde{x}_n| = g_{\text{smooth}}[n]\,|u_n| \le g_{\text{raw}}[n]\,|u_n| \le C$.
- **Gładkość $C^1$ i brak przesunięcia fazowego:** symetryczne okno Hanna gwarantuje zerowe opóźnienie fazowe i łagodne narastanie/opadanie wzmocnienia przez `~10 ms` przed i po piku, nie generując ostrych zniekształceń harmonicznych typowych dla limitera `tanh` lub `clip`.
- **Lokalna identyczność:** w każdym punkcie oddalonym o więcej niż $2H = 80$ próbek (`20 ms`) od jakiegokolwiek przekroczenia progu $C$ zachodzi dokładnie $g_{\text{smooth}}[n] = 1$, więc reszta nagrania pozostaje w 100% nietknięta.

---

## 4. Dlaczego rozdzielono `default_preprocessor()` i `denoising_preprocessor()`

| Właściwość | `default_preprocessor()` | `denoising_preprocessor()` |
| :--- | :---: | :---: |
| **Identyfikator `cache_tag`** | `pre_hp80_b100-400_rms0p025_f50_nolim` | `pre_hp80_b100-400_rms0p025_f50_env20` |
| **Próbkowanie / HP / Pasmo ref.** | `4 000 Hz` / `80 Hz` / `100–400 Hz` (`50 ms`, `P30–P85`, bramka `1e-3·P95`) | Identyczne |
| **`target_rms` / `max_gain`** | `0,025` / `1e4` | `0,025` / `1e4` |
| **`limiter`** | **`"none"`** | **`"envelope"`** (`lookahead_ms=20.0`, `ceiling=0.99`) |
| **Zastosowanie** | Klasyfikatory (`07–14`), ekstrakcja cech, EDA (`01–04`) | Trening, ewaluacja i inferencja odszumiaczy (`05–06`, gałąź odszumiona w `08–14`) |
| **Uzasadnienie** | Brak jakichkolwiek zniekształceń harmonicznych; zachowanie ostrego `Crest Factor` impulsów trzeszczeń; zakres `float16` (`±65 504`) i spektrogramów log-Mel bezproblemowo obsługuje pojedyncze szczyty `> 1,0` | Architektury falowe i STFT-maskujące (`Wave-U-Net`, `MANNER`, `CMGAN`) trenują na sygnałach mieszanych w `[-1, 1]` i stabilniej generalizują bez ekstremalnych wartości odstających (`max = 39` w `_nolim`) |

---

## 5. Empiryczna weryfikacja na pełnym korpusie (`n = 17 022` nagrań)

### 5.1. Porównanie globalne: Surowy (`4 kHz`) vs `_nolim` vs `_env20` (RMS całego nagrania)

> **Uwaga definicyjna:** Tabela 5.1 i 5.2 raportują globalne RMS całego nagrania $\sqrt{\frac{1}{N}\sum x_n^2}$ oraz dokładne wartości szczytowe próbek (`|x|_max`) zmierzone bezpośrednio na wszystkich `17 022` sygnałach `4 kHz`. Wartości te są systematycznie wyższe niż średnia z ramkowego RMS (`librosa.feature.rms`) z `04_merged_summary.md` (nierówność Jensena: $\mathbb{E}[\sqrt{E_m}] \le \sqrt{\mathbb{E}[E_m]}$).

| Metryka (cały korpus, $n = 17\,022$) | Surowy (`4 kHz`) | `default_preprocessor()` (`_nolim`) | `denoising_preprocessor()` (`_env20`) |
| :--- | :---: | :---: | :---: |
| **Mediana RMS nagrania (IQR)** | `0,0193` (`0,0278`) | **`0,0685`** (`0,0504`) | **`0,0564`** (`0,0271`) |
| **P95 RMS nagrania** | `0,1277` | `0,1912` | `0,1199` |
| **Mediana `\|x\|_max` (P95 / P99 / max)** | `0,406` (`1,010` / `1,026` / `1,524`) | `1,562` (`6,501` / `10,049` / `38,980`) | **`0,990`** (`0,990` / `0,990` / **`0,990`**) |
| **Mediana `Crest Factor` (IQR)** | `17,87` (`20,88`) | **`21,59`** (`21,11`) | **`14,80`** (`8,01`) |
| **Nagrania z `\|x\|_max > 0,99`** | `2 786` (`16,37%`) | `11 707` (`68,78%`) | **`0` przekroczeń powyżej `0,99`** *(aktywacja w `11 707` / `68,78%`)* |
| **Nagrania z `\|x\|_max > 1,00`** | `1 733` (`10,18%`) | `11 636` (`68,36%`) | **`0` (`0,00%`)** |
| **Śr. odsetek próbek `> 0,99` w nagraniu** | `0,079%` | **`0,144%`** | **`0,000%`** |

**Kluczowa obserwacja z pomiaru:** po liniowym przeskalowaniu (`_nolim`) średnio zaledwie **`0,144%`** próbek w nagraniu przekracza `0,99`, jednak krótkie impulsy sprawiają, że dotyczy to aż **`11 707` nagrań (`68,78%`)** (ze szczytami do `38,98`). Pozostałe **`5 315` nagrań (`31,22%`)** jest bitowo identycznych między `_nolim` a `_env20`. Potwierdza to trafność rozdzielenia obu fabryk: `_nolim` chroni klasyfikatory przed nieliniowymi artefaktami na `69%` zbioru, a `_env20` chroni odszumiacze przed ekstremalnymi pikami przy zachowaniu ścisłej granicy `|x| ≤ 0,99`.

### 5.2. Wyrównanie głośności i aktywacja limitera `_env20` według sprzętu nagrywającego

| Przetwornik (`recording_equipment`) | $n$ | Med. RMS surowy | Med. RMS `_nolim` (IQR) | Med. RMS `_env20` (IQR) | Med. CF `_nolim` → `_env20` | P95 / Max `\|x\|` w `_nolim` | Aktywacja `_env20` [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AKG C417L Microphone` | 646 | `0,1906` | `0,0426` (`0,0148`) | `0,0425` (`0,0134`) | `11,26 → 11,10` | `1,88` / `8,96` | `16,41%` |
| `3M Littmann Classic II SE Stethoscope` | 87 | `0,0800` | `0,0433` (`0,0139`) | `0,0431` (`0,0138`) | `14,33 → 14,29` | `2,22` / `3,88` | `26,44%` |
| `WelchAllyn Meditron Master Elite Stethoscope` | 127 | `0,0802` | `0,0590` (`0,0232`) | `0,0561` (`0,0169`) | `17,99 → 15,20` | `4,98` / `8,97` | `55,91%` |
| `HF-Type-1 Device` | 5 261 | `0,0306` | `0,0678` (`0,0463`) | `0,0641` (`0,0365`) | `13,80 → 11,36` | `4,83` / `30,44` | `51,36%` |
| `3M Littmann 3200 Electronic Stethoscope` | 4 564 | `0,0170` | `0,0705` (`0,0431`) | `0,0624` (`0,0294`) | `22,93 → 14,39` | `6,00` / `38,98` | `77,56%` |
| `Yunting Model II Stethoscope` | 6 337 | `0,0123` | `0,0723` (`0,0604`) | `0,0504` (`0,0170`) | `31,17 → 18,47` | `7,93` / `23,67` | `83,08%` |
| **Rozpiętość median (max / min)** | — | **`15,55×`** | **`1,70×`** | **`1,51×`** | — | — | **Śr. `68,78%`** |

### 5.3. Redukcja przesunięcia domenowego i efektu Simpsona (cechy `v6` z `04_merge_datasets.ipynb`, `_nolim`)

Na pełnym zestawie cech ramkowych (`04_merge_datasets.ipynb`, $n = 17\,022$) kanoniczny `default_preprocessor()` (`_nolim`) osiąga wyraźnie lepsze wyrównanie domenowe niż wycofany wariant z limiterem `tanh` (`target_rms=0,05`, `soft_knee=0,3`):
- **Rozpiętość median ramkowego RMS między 6 urządzeniami:** spada z **`23,33×`** (`0,0078–0,1820`) do **`1,46×`** (`0,0383–0,0560`, mediana `0,0491`).
- **Efekt sprzętu nagrywającego w RMS:** $\eta^2$ spada ponad **6-krotnie** (**`0,5127 → 0,0811`**, wobec `0,2214` w starym wariancie `tanh`), a $\varepsilon^2$ ponad **2-krotnie** (**`0,3732 → 0,1764`**). Efekt sprzętu dla `Crest Factor` spada z `0,5559` do `0,3198`.
- **Redukcja efektu Simpsona (RMS vs patologia, $r_{\text{rb}}$):**
  - Cały zbiór (`n = 17 022`): `+0,3976 → +0,1857` (spadek o `53%`),
  - `ICBHI 2017` (`n = 920`): `+0,1841 → +0,0293` ($p = 0{,}4767$ — całkowite zniesienie skrótu),
  - `SPRSound` (`n = 6 337`): `+0,2157 → -0,0329` ($p = 0{,}0410$ — redukcja **6,6-krotna**),
  - `HF_Lung_V1` (`n = 9 765`): `+0,2777 → +0,1561` (redukcja o `~44%`).
- **Zachowanie fizycznego kontrastu `CAS` vs `DAS`:** w przeciwieństwie do limitera `tanh` (który spłaszczał piki trzeszczeń i odwracał znak `Crest Factor` w `HF_Lung_V1`), bezlimiterowy `_nolim` zachowuje poprawny fizycznie, niższy `Crest Factor` dla ciągłych szmerów `Tylko CAS` względem impulsowych `Tylko DAS` w **obu** korpusach (`HF_Lung_V1`: $r_{\text{rb}} = -0{,}0560$; `SPRSound`: $r_{\text{rb}} = -0{,}2861$, oba $p_{\text{FDR}} < 0{,}001$).
- **Granice normalizacji głośności:** po usunięciu wspólnego pasma `< 80 Hz` pozostaje sprzętowa charakterystyka częstotliwościowa powyżej `80 Hz` ($\varepsilon^2 \in [0{,}71;\; 0{,}74]$ dla `ZCR`, centroidu, szerokości pasma, `Rolloff` i `SFM`) — wymaga ona uzupełnienia normalizacją widmową per nagranie (Z-score / CMVN), `SpecAugment` oraz ważeniem domenowym w klasyfikatorach.

---

## 6. Porównanie z alternatywnymi normalizatorami w `src/audio.py` (`build_normalization_suite`)

Poza kanonicznym `AudioPreprocessor` moduł [`src/audio.py`](../../src/audio.py) udostępnia pięć dodatkowych, ślepych normalizatorów dziedziczących po `_BaseAudioNormalizer` (wspólny filtr `HP 80 Hz` i konfigurowalny limiter), przebadanych w ablacji [`07b_normalization_wavelets_experiment.ipynb`](../../notebooks/07b_normalization_wavelets_experiment.ipynb):

| Klasa w `src/audio.py` | Zasada estymacji poziomu / wzmocnienia | Zalety | Ograniczenia (wyniki z `07b`) |
| :--- | :--- | :--- | :--- |
| **`AudioPreprocessor`** *(kanoniczny)* | Bramkowana średnia ucięta `P30–P85` RMS w paśmie `100–400 Hz` (`50 ms`) | Najlepsza średnia jakość w 3 klasach (`RF 71,34%`, `GB 69,35%`), chroni `rhonchi` i odporna na różnice pasma `> 400 Hz` | Pozostawia niewielką różnicę pełnopasmowego RMS (`1,46×`) wynikającą ze zróżnicowania pasma `> 400 Hz` |
| `FullBandRMSPreprocessor` | Bramkowana średnia ucięta `P30–P85` RMS w całym paśmie `80–2000 Hz` | Bardzo niskie $\eta^2$ pełnopasmowego RMS (`0,0319`) | Brak poprawy AUC względem pasma `100–400 Hz` (wysokie tony patologiczne wpływają na wzmocnienie) |
| `RobustMADPreprocessor` | Bezramkowa skala odporna próbek $\sigma = 1{,}4826 \cdot \operatorname{MAD}(y_{\text{clean}})$ | Brak hiperparametru długości ramki; wynik RF zbliżony do bazowego (`-0,10 pp`) | Słabsze GB (`-0,93 pp`), większa wrażliwość na udział ciszy w nagraniu |
| `GatedLoudnessPreprocessor` | Dwustopniowe bramkowanie blokowe `400 ms` (adaptacja ITU-R BS.1770: `-70 dBFS` i `-10 dB` wzgl.) | Odrzuca ciche odcinki; lekki zysk na `crackles` w GB | Wyraźna strata na `rhonchi` (`-4,7 pp*`), gorsza średnia AUC |
| `SlowEnvelopeAGCPreprocessor` | Zerofazowa powolna obwiednia RMS (`uniform_filter1d`, okno `1 s`) ze skalowaną podłogą `P25` | Najrówniejszy RMS między urządzeniami (`1,06×`) | Zmienne w czasie wzmocnienie spłaszcza modulacje `rhonchi` (`-5,5 pp*`) |
| `WaveletSubbandPreprocessor` | Wyrównywanie oktaw DWT (`db4`, `5` poziomów, tłumienie $\alpha = 0{,}5$, limit `±9 dB`) | Lekko obniża $\varepsilon^2$ centroidu (`0,721`) | Ślepe spłaszczanie oktaw tłumi fizjologiczny kontrast patologii (`-1,1` do `-2,8 pp*`) |

---

## 7. Integracja z architekturą projektu i weryfikacja testowa

1. **Kontrakt `AudioNormalizer` i deterministyczne klucze cache:**
   - Każdy normalizator implementuje protokół `AudioNormalizer` (`sr`, `cache_tag`, `config_dict()`, `__call__(y)`).
   - `cache_tag` jednoznacznie koduje parametry w nazwach katalogów cache i wyników (np. `pre_hp80_b100-400_rms0p025_f50_nolim` vs `pre_hp80_b100-400_rms0p025_f50_env20`), co **całkowicie uniemożliwia pomylenie buforów** z różnych wersji preprocesora.
2. **Spójne wpięcie w całym potoku (`src/` i `notebooks/04–14`):**
   - [`src/data_pipeline.py`](../../src/data_pipeline.py): `_load_feature_audio()` wykonuje resampling do `4 000 Hz` i wywołuje preprocesor przed ekstrakcją cech; stan obiektu wchodzi do hasha manifestu Parquet (`_feature_cache_key`).
   - [`src/runtime.py`](../../src/runtime.py): `variant_key(run, models_dir, preprocessor)` oraz `denoiser_run(model, preprocessor)` generują unikalne identyfikatory wariantów audio i katalogów modeli odszumiających.
   - [`src/classification/workflow.py`](../../src/classification/workflow.py): `audio_variants(...)` i `prepare_audio(...)` jawnie rozdzielają `preprocessor=default_preprocessor()` (dla wariantu bez odszumiania) oraz `denoising_preprocessor=denoising_preprocessor()` (dla wejścia i checkpointów odszumiaczy), zapisując gotowe pliki `4 kHz float16 .npy` w `data/cache/classifier_audio/`.
   - [`src/denoising/training_data.py`](../../src/denoising/training_data.py): w treningu odszumiaczy (`05`) `build_cache()` buduje bufor `denoising_4k_pre_hp80_b100-400_rms0p025_f50_env20` (z reużyciem współdzielonego `classifier_audio`, jeśli istnieje), a generator szumu ustawia dolną granicę na `NOISE_MIN_FREQ = PREPROCESSOR.f_hp = 80 Hz`.
3. **Pokrycie testami jednostkowymi (`pytest`):**
   - [`tests/test_preprocessing_and_optimization.py`](../../tests/test_preprocessing_and_optimization.py): weryfikacja `default_preprocessor()` (`_nolim`) vs `denoising_preprocessor()` (`_env20`), ścisłej gwarancji `|out| <= ceiling` i identyczności poza pikami w `_envelope_limit`, walidacji argumentów `LimiterMode`, usuwania `< 80 Hz`, stabilności na ultrakrótkich/pustych sygnałach oraz niepowtarzania tagów w `variant_key`/`denoiser_run`.
   - [`tests/test_preprocessing_audit_fixes.py`](../../tests/test_preprocessing_audit_fixes.py): testy regresyjne bramki ciszy (`frame_rms > 1e-3 * P95` dla nagrań z zerowym paddingiem) i bezpieczeństwa filtracji.
   - [`tests/test_loudness_and_wavelets.py`](../../tests/test_loudness_and_wavelets.py): testy kontraktu i niezmienniczości wszystkich 6 normalizatorów z `build_normalization_suite`.
