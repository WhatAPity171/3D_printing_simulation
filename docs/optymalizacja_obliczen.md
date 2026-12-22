# Optymalizacja obliczeń w symulacji cieplnej MES procesu druku 3D

Niniejszy dokument opisuje kolejne etapy optymalizacji solvera cieplnego metody elementów skończonych (MES), modelującego nagrzewanie i stygnięcie materiału nakładanego warstwa po warstwie w procesie druku FDM. Dla każdego etapu przedstawiono zidentyfikowany problem, wprowadzone zmiany wraz z uzasadnieniem, sposób weryfikacji poprawności, wyniki pomiarów oraz wnioski i ograniczenia. W rozdziale 11 opisano zmiany niezwiązane z wydajnością, w rozdziale 12 przedstawiono wyniki obliczenia całego wydruku, a w rozdziale 14 przyjęte rozwiązania porównano z oprogramowaniem komercyjnym i literaturą. Na końcu zamieszczono zbiorcze zestawienie wszystkich etapów.

Wszystkie wartości oznaczone jako **szacunek** są oszacowaniami ekstrapolowanymi z pomiarów częściowych i nie stanowią wyników pomiaru. Pozostałe wartości liczbowe są wynikami pomiarów wykonanych na opisanym niżej stanowisku.

---

## 1. Model obliczeniowy i warunki testowe

### 1.1. Sformułowanie zagadnienia

Ośrodek dyskretyzowany jest strukturalną siatką elementów sześciościennych ośmiowęzłowych (HEX8). Elementy są aktywowane w kolejności wynikającej ze ścieżki narzędzia odczytanej z pliku G-code; nowo aktywowany element otrzymuje temperaturę ekstruzji. Całkowanie w czasie realizowane jest niejawnym schematem Eulera. W każdym kroku czasowym rozwiązywany jest układ

$$
\left(\mathbf{H} + \frac{\mathbf{C}}{\Delta t}\right)\mathbf{T} = \frac{\mathbf{C}}{\Delta t}\,\mathbf{T}_0 + \mathbf{P},
$$

gdzie $\mathbf{H}$ jest globalną macierzą przewodzenia uzupełnioną o człon konwekcyjny, $\mathbf{C}$ – macierzą pojemności cieplnej, $\mathbf{P}$ – wektorem obciążeń od konwekcji do otoczenia, $\mathbf{T}_0$ – polem temperatury z poprzedniego kroku, a $\Delta t$ – długością kroku czasowego. Na węzłach leżących na stole (płaszczyzna $z = 0$) narzucony jest warunek Dirichleta

$$
T = T_{\text{bed}} .
$$

Konwekcja działa na ścianach elementów, które nie mają aktywnego sąsiada (z wyjątkiem dolnych ścian stykających się ze stołem).

### 1.2. Stanowisko obliczeniowe

| Parametr | Wartość |
|---|---|
| Procesor | AMD Ryzen 5 5600 (6 rdzeni) |
| Pamięć RAM | 15,9 GB |
| Karta graficzna | NVIDIA RTX 2060 SUPER, 8 GB |
| System operacyjny | Windows 10 |
| Oprogramowanie | Python 3.13, NumPy, SciPy 1.18, CuPy 14.2 (CUDA 12.9 z pakietów pip) |

### 1.3. Przypadki testowe

**Przypadek główny** – plik G-code `65x5base_0.4n_0.2mm_PLA_COREONEINDX_4h18m.gcode` wygenerowany programem PrusaSlicer:

| Parametr | Wartość |
|---|---|
| Materiał | PLA |
| Średnica dyszy | 0,4 mm |
| Wysokość warstwy | 0,2 mm |
| Szerokość ekstruzji | 0,45 mm |
| Temperatura ekstruzji | 225 °C (pierwsza warstwa 230 °C) |
| Temperatura stołu | 60 °C |
| Wymiary elementu | 0,45 × 0,45 × 0,2 mm |
| Wymiary obszaru obliczeniowego | 196,2 × 193,5 × 82,6 mm |
| Liczba warstw | 413 |
| Czas wydruku (oś czasu symulacji) | 12 049 s |
| Liczba aktywnych elementów na końcu wydruku | 4 912 716 |
| Liczba aktywnych węzłów na końcu wydruku | 7 458 578 |

Większość pomiarów porównawczych wykonano dla pierwszych 1000 s wydruku (parametr `SIMULATION_TIME 1000`), co pozwala na powtarzalne porównywanie wariantów w akceptowalnym czasie.

**Przypadek pomocniczy** – plik `gcode/test_square_prusa.gcode` (ustawienia `config/test_square_settings.txt`), obszar 40 × 40 × 0,8 mm, elementy 5 × 5 × 0,2 mm. Ze względu na mały rozmiar służy on do porównań z pierwotnym solverem gęstym.

---

## 2. Etap 0: pierwotny solver gęsty (stan wyjściowy)

### 2.1. Opis rozwiązania

W wersji wyjściowej globalne macierze $\mathbf{H}$ i $\mathbf{C}$ były alokowane jako gęste tablice `np.zeros((nNode, nNode))` obejmujące wszystkie węzły siatki całego obszaru roboczego drukarki, niezależnie od tego, czy dany węzeł należał już do wydrukowanego materiału. Agregacja macierzy elementowych odbywała się w pętlach języka Python iterujących po elementach, a układ równań rozwiązywano gęstym solverem `np.linalg.solve`.

### 2.2. Problem

Złożoność pamięciowa gęstej macierzy wynosi $O(n^2)$, a złożoność obliczeniowa rozwiązania gęstego $O(n^3)$, gdzie $n$ jest liczbą węzłów. Dla siatki przypadku głównego:

| Wielkość | Wartość |
|---|---|
| Liczba węzłów siatki (437 × 431 × 414) | 77 975 658 |
| Pamięć gęstej macierzy $\mathbf{H}$ dla całej siatki | ok. 48,6 PB (szacunek) |
| Pamięć gęstej macierzy dla jednej warstwy | ok. 1,1 TB (szacunek) |

Wartości te przekraczają dostępną pamięć operacyjną (15,9 GB) o wiele rzędów wielkości, zatem rozwiązanie gęste jest dla przypadku głównego niewykonalne. Mogło być stosowane wyłącznie dla małego przypadku pomocniczego.

### 2.3. Poprawka towarzysząca

Podczas analizy wykryto błąd w wyznaczaniu liczby węzłów wzdłuż osi: iloraz $82{,}6 / 0{,}2$ w arytmetyce zmiennoprzecinkowej daje $412{,}999\ldots$, a obcięcie do liczby całkowitej powodowało utratę ostatniej warstwy. Wprowadzono tolerancję $+10^{-9}$ przed zaokrągleniem w dół.

### 2.4. Wnioski

Solver gęsty stanowi poprawny punkt odniesienia dla małych zadań i został wykorzystany jako rozwiązanie referencyjne przy walidacji etapu 1. Do symulacji rzeczywistego wydruku konieczna była zmiana reprezentacji macierzy oraz ograniczenie układu do aktywnej (wydrukowanej) części obszaru.

---

## 3. Etap 1: solver rzadki z przyrostową agregacją (commit `c50be5b`)

### 3.1. Problem

Jak wykazano w etapie 0, rozmiar gęstego układu dla przypadku głównego jest o wiele rzędów wielkości większy od dostępnej pamięci. Jednocześnie w każdej chwili symulacji aktywna jest jedynie część elementów (tych, które zostały już wydrukowane), a macierze MES są z natury rzadkie – każdy węzeł siatki HEX8 sprzężony jest z co najwyżej 27 węzłami.

### 3.2. Wprowadzone zmiany

1. **Leniwe tworzenie elementów i węzłów.** Klasa `SparseThermalModel` (plik `fem3d/sparse_thermal.py`) tworzy elementy i węzły dopiero w chwili aktywacji komórki siatki przez ścieżkę narzędzia. Numeracja odpowiada kolejności aktywacji, dzięki czemu zapotrzebowanie na pamięć zależy od ilości wydrukowanego materiału, a nie od objętości komory roboczej.
2. **Jednokrotne obliczenie macierzy elementowych.** Wszystkie elementy są identycznymi prostopadłościanami, więc macierze elementowe przewodzenia $\mathbf{H}_e$, pojemności $\mathbf{C}_e$ oraz macierze i wektory konwekcji dla sześciu ścian obliczane są jednokrotnie (funkcja `box_element_matrices`).
3. **Przyrostowa aktualizacja macierzy globalnych.** Ponieważ elementy są wyłącznie dodawane, globalne rzadkie macierze $\mathbf{H}$, $\mathbf{C}$ i wektor $\mathbf{P}$ nie są składane od nowa. W każdym kroku dodawany jest wkład nowych elementów, wkład konwekcyjny ich odsłoniętych ścian, a odejmowany jest wkład konwekcyjny tych ścian starszych elementów, które zostały przykryte nowym materiałem.
4. **Eliminacja stopni swobody stołu.** Węzły stołu (warunek Dirichleta) są usuwane z układu równań. Po podziale węzłów na swobodne (indeks $f$) i zadane (indeks $d$) rozwiązywany jest układ zredukowany
   $$
   \left(\mathbf{H}_{ff} + \frac{\mathbf{C}_{ff}}{\Delta t}\right)\mathbf{T}_f
   = \frac{\mathbf{C}_{ff}}{\Delta t}\mathbf{T}_{0,f} + \mathbf{P}_f
   - \mathbf{H}_{fd}\,\mathbf{T}_{\text{bed}}
   - \frac{\mathbf{C}_{fd}}{\Delta t}\left(\mathbf{T}_{\text{bed}} - \mathbf{T}_{0,d}\right),
   $$
   a na węzłach stołu przyjmuje się $\mathbf{T}_d = \mathbf{T}_{\text{bed}}$.
5. **Dobór solvera do rozmiaru układu.** Do 20 000 niewiadomych stosowany jest bezpośredni solver rzadki (`scipy.sparse.linalg.spsolve`); jest to stan z etapu 1 – obecnie próg wynosi 1000 niewiadomych (etap 8, rozdział 10). Powyżej tego progu stosowana jest metoda gradientów sprzężonych (CG) z preconditionerem Jacobiego (diagonalnym), z tolerancją względną $10^{-10}$. Jako przybliżenie początkowe CG przyjmowane jest pole temperatury z poprzedniego kroku (*warm start*), co jest naturalne przy niewielkich zmianach pola między kolejnymi krokami. Macierz układu jest symetryczna i dodatnio określona, co uzasadnia wybór metody CG.
6. **Korekta warunku konwekcji.** Pierwotna reguła traktowała ścianę jako konwekcyjną, gdy wszystkie cztery jej węzły należały do brzegu. W ściankach o szerokości jednego elementu reguła ta obejmowała również ściany wewnętrzne, co prowadziło do zawyżonego chłodzenia. Nowa reguła uznaje za konwekcyjne te ściany, które nie mają aktywnego sąsiada.

Dodatkowo wprowadzono parametr `HISTORY_INTERVAL` (odstęp czasowy między zapisywanymi stanami do wizualizacji), zapis historii ograniczony do aktywnych węzłów i elementów oraz wektoryzowane wyszukiwanie ścian w module wizualizacji.

### 3.3. Weryfikacja poprawności

| Porównanie | Przypadek | Maks. $\lvert\Delta T\rvert$ |
|---|---|---|
| Solver rzadki (bezpośredni) vs solver gęsty, ta sama reguła konwekcji | `test_square_prusa` | 1,7 · 10⁻¹³ K |
| CG vs solver bezpośredni | – | 7 · 10⁻⁸ K |

Różnice na poziomie błędu zaokrągleń arytmetyki zmiennoprzecinkowej potwierdzają równoważność obu implementacji. Różnica dla CG wynika z przyjętej tolerancji iteracji.

Zmiana reguły konwekcji jest zmianą modelu, a nie wyłącznie implementacji, i zmieniła wyniki przypadku pomocniczego:

| Reguła konwekcji | Zakres temperatur końcowych (`test_square_prusa`) |
|---|---|
| Stara (4 węzły ściany na brzegu) | 48,2–63,7 °C |
| Nowa (ściana bez aktywnego sąsiada) | 52,6–71,4 °C |

Lokalne różnice sięgały 11 K.

### 3.4. Pomiary

Pierwsze 1000 s przypadku głównego (przed dodaniem obsługi łuków G2/G3):

| Wielkość | Wartość |
|---|---|
| Liczba aktywnych elementów | 319 916 |
| Liczba aktywnych węzłów | 443 060 |
| Czas obliczeń (wall time) | 155 s |
| Szczytowe zużycie pamięci (peak working set) | 0,95 GB |
| Pamięć macierzy $\mathbf{H}$ + $\mathbf{C}$ | 237 MB |
| Czas jednego kroku pod koniec przedziału | ok. 0,3 s |

### 3.5. Wnioski i ograniczenia

Przejście na reprezentację rzadką i ograniczenie układu do aktywnej części siatki uczyniło symulację przypadku głównego wykonalną. Ograniczenia tego etapu: przechowywane były pełne macierze $\mathbf{H}$, $\mathbf{C}$ wraz z wierszami węzłów stołu, mapowania komórka → element i węzeł siatki → węzeł realizowano słownikami języka Python, a historia temperatur była przechowywana w pamięci operacyjnej. Zagadnienia te podjęto w etapie 3.

---

## 4. Etap 2: obsługa łuków G2/G3 (commit `a056a8a`, scalony jako `81fe5f8`)

### 4.1. Problem

Parser G-code ignorował polecenia ruchu po łuku G2/G3, które PrusaSlicer generuje m.in. przy zaokrąglonych konturach. Ruchy te nie były uwzględniane ani w aktywacji materiału, ani w osi czasu procesu, co prowadziło do niekompletnej geometrii wydruku. Etap ten nie jest optymalizacją wydajności, lecz korektą danych wejściowych, która zwiększa liczbę ruchów do przetworzenia; został ujęty, ponieważ zmienia obciążenie obliczeniowe kolejnych etapów.

### 4.2. Wprowadzone zmiany

Łuki (w postaci I/J lub R, w płaszczyźnie XY) są dzielone na odcinki liniowe z tolerancją cięciwy 0,05 mm i maksymalną długością odcinka 1 mm. Wartości E oraz Z są rozkładane wzdłuż łuku. Uwzględniane są tryby G90/G91 oraz M82/M83, a łuk o punkcie końcowym równym początkowemu interpretowany jest jako pełny okrąg.

### 4.3. Weryfikacja poprawności

Dodano testy jednostkowe (`tests/test_g_code_arcs.py`) obejmujące ćwiartki okręgu w obu kierunkach, pełny okrąg, ruch helikalny w trybie względnym oraz postać z promieniem R. Dla przypadku pomocniczego (niezawierającego łuków) wyniki oraz zapisana historia pozostały identyczne.

### 4.4. Pomiary

| Wielkość | Przed | Po |
|---|---|---|
| Liczba ruchów w G-code przypadku głównego | 173 339 | 495 292 |
| Aktywne elementy po 1000 s | 319 916 | 320 990 |
| Aktywne węzły po 1000 s | 443 060 | 445 891 |
| Czas obliczeń pierwszych 1000 s | 155 s | 154 s |

### 4.5. Wnioski i ograniczenia

Trzykrotny wzrost liczby ruchów nie wpłynął zauważalnie na czas obliczeń, ponieważ dominuje koszt rozwiązania układu równań, a nie przetwarzania ścieżki. Długość odcinka aproksymującego łuk (do 1 mm) jest większa od szerokości elementu (0,45 mm), więc dokładność aproksymacji łuku jest wystarczająca względem rozdzielczości siatki.

---

## 5. Etap 3: redukcja zużycia pamięci (commit `e82b9be`)

### 5.1. Problem

Ekstrapolacja zużycia pamięci z etapu 1 na cały wydruk wskazywała na zapotrzebowanie przekraczające dostępne 15,9 GB:

| Składnik | Zapotrzebowanie dla całego wydruku |
|---|---|
| Model (macierze, mapowania, tablice pomocnicze) | ok. 13–15 GB (szacunek) |
| Historia temperatur w pamięci przy `HISTORY_INTERVAL` 10 s | ok. 17 GB (szacunek) |

### 5.2. Wprowadzone zmiany

1. **Przechowywanie wyłącznie układu zredukowanego.** Zamiast pełnych macierzy $\mathbf{H}$, $\mathbf{C}$ przechowywane są jedynie bloki $\mathbf{H}_{ff}$, $\mathbf{C}_{ff}$ (węzły swobodne × węzły swobodne) oraz bloki sprzężenia ze stołem $\mathbf{H}_{fd}$, $\mathbf{C}_{fd}$. Wiersze odpowiadające węzłom stołu nie są potrzebne do rozwiązania, ponieważ temperatura na nich jest zadana.
2. **Operator liniowy zamiast macierzy układu.** W metodzie CG iloczyn macierzy układu przez wektor realizowany jest jako
   $$
   \mathbf{A}\mathbf{v} = \mathbf{H}_{ff}\mathbf{v} + \frac{1}{\Delta t}\,\mathbf{C}_{ff}\mathbf{v}
   $$
   za pomocą `scipy.sparse.linalg.LinearOperator`. Nie jest więc tworzona ani macierz $\mathbf{A} = \mathbf{H} + \mathbf{C}/\Delta t$, ani jej podmacierz $\mathbf{A}_{ff}$, co eliminuje dwie dodatkowe kopie macierzy o rozmiarze porównywalnym z $\mathbf{H}_{ff}$.
3. **Tablice indeksowe zamiast słowników.** Odwzorowania komórka siatki → element oraz węzeł siatki → węzeł aktywny zrealizowano jako tablice `int32` obejmujące całą siatkę, alokowane funkcją `np.zeros`. System operacyjny przydziela fizyczne strony pamięci dopiero przy pierwszym zapisie, więc faktyczne zużycie pamięci jest proporcjonalne do zapisanej (aktywnej) części siatki, a narzut na wpis jest znacznie mniejszy niż w słowniku języka Python.
4. **Wektoryzacja aktywacji i agregacji ścian.** Aktywacja komórek, tworzenie węzłów oraz wyznaczanie ścian odsłoniętych i przykrytych realizowane są operacjami tablicowymi NumPy na wszystkich nowych elementach kroku jednocześnie, zamiast pętli po elementach.
5. **Strumieniowy zapis historii (format v3).** Temperatury węzłowe kolejnych zapisywanych stanów są dopisywane w trakcie obliczeń do pliku binarnego `float32` (`<nazwa>.T.f32`) obok pliku `.npz` i odczytywane z dysku dla pojedynczej klatki wizualizacji. Dla każdego stanu przechowywane są wartości minimalna i maksymalna na potrzeby skali barw.

### 5.3. Weryfikacja poprawności

| Porównanie z wersją z etapu 1 | Maks. $\lvert\Delta T\rvert$ |
|---|---|
| Solver bezpośredni | 6 · 10⁻¹⁴ K |
| CG | 1,3 · 10⁻⁹ K |

### 5.4. Pomiary

Pierwsze 1000 s przypadku głównego:

| Wielkość | Przed (etap 2) | Po (etap 3) |
|---|---|---|
| Szczytowe zużycie pamięci (peak working set) | 0,95 GB | 0,58 GB |
| Czas obliczeń | 154 s | 141 s |

Oszacowania dla całego wydruku po zmianach:

| Wielkość | Wartość |
|---|---|
| Pamięć RAM | 6–7 GB (szacunek) |
| Historia na dysku, `HISTORY_INTERVAL` 10 s | ok. 19 GB (szacunek) |
| Historia na dysku, `HISTORY_INTERVAL` 120 s | ok. 1,6 GB (szacunek) |

### 5.5. Analiza liczby kroków czasowych

W ramach tego etapu przeanalizowano zależność liczby kroków cieplnych dla całego wydruku od zadanej długości kroku `SIMULATION_TIME_STEP`:

| `SIMULATION_TIME_STEP` | Liczba kroków cieplnych |
|---|---|
| 0,5 s | 24 947 |
| 1 s | 17 880 |
| 2 s | 14 461 |
| 5 s | 11 981 |
| 10 s | 11 289 |
| 30 s | 11 074 |

Liczba kroków nie maleje proporcjonalnie do wzrostu $\Delta t$ i dąży do wartości ok. 11 000. Przyczyną jest 5495 kroków odpowiadających ruchom jałowym (*travel*): każda zmiana rodzaju ruchu ekstruzja ↔ ruch jałowy wymuszała zamknięcie bieżącego kroku, niezależnie od zadanej długości kroku. Obserwacja ta stała się podstawą etapu 5.

### 5.6. Wnioski i ograniczenia

Oszacowane zapotrzebowanie na pamięć dla całego wydruku zmieściło się w pamięci dostępnej na stanowisku, a historia została przeniesiona na dysk. Przy okazji czas obliczeń zmniejszył się o 13 s dzięki wektoryzacji. Czas obliczeń całego wydruku pozostał jednak bardzo długi, a dominującym składnikiem był czas rozwiązania układu metodą CG na procesorze.

---

## 6. Etap 4: metoda gradientów sprzężonych na GPU (commit `fd80212`)

### 6.1. Problem

Koszt jednego kroku metodą CG na procesorze rośnie wraz z liczbą niewiadomych i dla rozmiarów występujących w drugiej połowie wydruku sięga kilku sekund (tabela 6.4). Metoda CG składa się głównie z mnożeń rzadkiej macierzy przez wektor i operacji wektorowych, które dobrze się zrównoleglają i są ograniczone przepustowością pamięci, co czyni je odpowiednimi do wykonania na procesorze graficznym.

### 6.2. Przebieg prac i wprowadzone zmiany

**Pierwsza wersja** utrzymywała na GPU kopie macierzy aktualizowane przyrostowo (przesyłanie jedynie zmian w danym kroku). Pierwsze uruchomienie trwało 261,7 s wobec 147,5 s na CPU przy zużyciu 9,5 GB pamięci RAM. Diagnoza wykazała dwie przyczyny:

- pula pamięci biblioteki CuPy rosła w każdym kroku, ponieważ rozmiary macierzy zmieniają się co krok i zwolnione bloki nie mogły zostać ponownie wykorzystane (6,9 GB przy 126 tys. niewiadomych); w systemie Windows w trybie sterownika WDDM nadmiar pamięci karty był przenoszony do pamięci systemowej;
- czas 261,7 s obejmował jednorazową kompilację jąder CUDA; przy wypełnionej pamięci podręcznej jąder wariant przyrostowy trwał 109,7 s, a wariant z ponownym przesyłaniem macierzy w każdym kroku 104,3 s.

**Wersja docelowa:**

1. W każdym kroku na GPU przesyłane są macierze $\mathbf{H}_{ff}$ i $\mathbf{C}_{ff}$, a macierz układu $\mathbf{A} = \mathbf{H}_{ff} + \mathbf{C}_{ff}/\Delta t$ tworzona jest na karcie (skalowanie $\mathbf{C}_{ff}$ wykonywane jest w miejscu, bez dodatkowej kopii).
2. Po każdym rozwiązaniu zwalniana jest cała pula pamięci CuPy (`free_all_blocks`), co zapobiega jej narastaniu.
3. GPU wykorzystywane jest dopiero powyżej 100 000 niewiadomych; poniżej tej wartości narzut przesyłania przewyższa zysk (tabela 6.4).
4. Agregacja macierzy oraz obliczanie prawej strony układu pozostają na CPU.
5. Dodano parametr `SOLVER_DEVICE` (`auto`/`cpu`/`gpu`) z automatycznym powrotem do CPU, gdy CuPy lub CUDA nie są dostępne, oraz statystyki czasu i liczby iteracji CG.

### 6.3. Weryfikacja poprawności

Wyniki obliczeń na GPU porównano z wynikami na CPU dla pierwszych 1000 s przypadku głównego: maks. $\lvert\Delta T\rvert$ = 3,3 · 10⁻¹³ K.

### 6.4. Pomiary

Czas jednego kroku w zależności od liczby niewiadomych:

| Liczba niewiadomych | CPU | GPU |
|---|---|---|
| 43 tys. | 19 ms | 37 ms |
| 110 tys. | 48 ms | 40 ms |
| 327 tys. | 478 ms | 107 ms |
| 781 tys. | 1401 ms | 180 ms |
| 1,79 mln | 3,16 s | 0,32 s |

Dla 1,79 mln niewiadomych CG wykonało 36 iteracji; pomiar GPU w tym wierszu nie obejmuje przesyłania macierzy (macierze znajdowały się już w pamięci karty).

Pierwsze 1000 s przypadku głównego:

| Wielkość | CPU | GPU |
|---|---|---|
| Czas całkowity | 139,8 s | 80,7 s |
| Czas rozwiązywania układów | 111,6 s | 50,3 s |
| Czas agregacji | ok. 19 s | ok. 19 s |
| Zużycie pamięci RAM | 0,66 GB | 1,31 GB |

Koszt kroku na GPU dla dużych rozmiarów modelu:

| Liczba węzłów | Agregacja (CPU) | Krok GPU (z przesłaniem macierzy i prawą stroną na CPU) |
|---|---|---|
| 1,9 mln | 321 ms | 670 ms |
| 4,77 mln | 726 ms | 1154 ms |

Oszacowanie czasu obliczeń całego wydruku:

| Wariant | Czas |
|---|---|
| CPU | 30–40 h (szacunek) |
| GPU | 7–9 h (szacunek) |

Wcześniejsze oszacowanie dla CPU na poziomie 15–20 h, oparte na danych z pierwszych 1000 s, okazało się zaniżone, ponieważ nie uwzględniało wzrostu kosztu kroku wraz z rozmiarem układu.

### 6.5. Wnioski i ograniczenia

Dla dużych układów rozwiązanie CG na GPU jest kilkukrotnie szybsze niż na CPU (dla 1,79 mln niewiadomych blisko dziesięciokrotnie). Kluczowe dla wydajności okazało się jawne zarządzanie pamięcią karty: pozostawienie tego mechanizmowi puli CuPy przy zmiennych rozmiarach macierzy prowadziło do przepełnienia pamięci karty i spowolnienia obliczeń. Ograniczeniem wersji docelowej jest przesyłanie pełnych macierzy w każdym kroku oraz wykonywanie agregacji i obliczania prawej strony na CPU; dla dużych modeli części te stanowią znaczącą część kosztu kroku (tabela powyżej).

---

## 7. Etap 5: łączenie ruchów jałowych z sąsiednimi krokami (commit `2d12394`)

### 7.1. Problem

Jak wykazano w punkcie 5.5, liczba kroków cieplnych dla całego wydruku jest ograniczona od dołu przez 5495 kroków ruchów jałowych, wynikających z zamykania kroku przy każdej zmianie rodzaju ruchu. Ruchy jałowe są zwykle krótkie, a mimo to każdy z nich wymagał osobnego rozwiązania układu równań.

### 7.2. Wprowadzone zmiany

Funkcja `iter_process_steps` (plik `fem3d/g_code_translation.py`) otrzymała tryb `merge_travel`, w którym ruchy grupowane są wyłącznie według czasu: krok jest zamykany, gdy skumulowany czas ruchów osiągnie zadaną wartość $\Delta t$, niezależnie od ich rodzaju. Krótkie ruchy jałowe dołączają w ten sposób do sąsiedniego kroku ekstruzji. Krok zawierający co najmniej jeden ruch z ekstruzją traktowany jest jako krok ekstruzji, przy czym materiał nakładany jest wyłącznie przez ruchy z ekstruzją. Tryb włączany jest parametrem `MERGE_TRAVEL 1` w pliku ustawień `config/simulation_settings.txt`. Dodano testy jednostkowe podziału na kroki z łączeniem i bez łączenia (`tests/test_process_steps.py`).

### 7.3. Weryfikacja

Zmiana ta nie jest równoważna matematycznie wersji poprzedniej, ponieważ zmienia podział osi czasu na kroki. Porównano pola temperatury w chwili $t = 1000$ s dla obu wariantów:

| Miara różnicy pola temperatury w $t$ = 1000 s | Wartość |
|---|---|
| Średnia | 0,21 K |
| 99. percentyl | 5,8 K |
| Maksimum | 46,6 K |

Największe różnice występują w otoczeniu najnowszego materiału, gdzie temperatura zmienia się najszybciej, a przesunięcie chwili aktywacji elementu w obrębie kroku ma największy wpływ.

### 7.4. Pomiary

Liczba kroków cieplnych dla całego wydruku:

| `SIMULATION_TIME_STEP` | Bez łączenia | Z łączeniem |
|---|---|---|
| 1 s | 17 880 | 9 606 |
| 2 s | 14 461 | 5 405 |

Pierwsze 1000 s przypadku głównego (GPU):

| Wielkość | Bez łączenia | Z łączeniem |
|---|---|---|
| Liczba kroków cieplnych | 752 | 686 |
| Czas obliczeń | 83,7 s | 73,6 s |

Pierwsza warstwa zawiera niewiele ruchów jałowych, dlatego zysk w pierwszych 1000 s jest mniejszy niż wynikałoby to z redukcji liczby kroków dla całego wydruku. Czas wariantu bez łączenia (83,7 s) różni się od wyniku z etapu 4 (80,7 s) przy tej samej konfiguracji; różnica ta odzwierciedla rozrzut czasu między kolejnymi uruchomieniami.

Oszacowanie czasu obliczeń całego wydruku na GPU: ok. 4–5 h (szacunek).

### 7.5. Wnioski i ograniczenia

Łączenie ruchów jałowych prawie dwukrotnie zmniejsza liczbę kroków cieplnych dla całego wydruku przy $\Delta t$ = 1 s, kosztem lokalnej różnicy pola temperatury w pobliżu świeżo nałożonego materiału. Średnia różnica pola jest niewielka, natomiast wartości maksymalne wskazują, że w analizach dotyczących historii temperatury pojedynczej ścieżki w chwili jej nakładania należy rozważyć wyłączenie tego trybu lub zmniejszenie $\Delta t$.

---

## 8. Etap 6: macierze na GPU między krokami, prawa strona na GPU (commit `2eca64b`)

### 8.1. Problem

Po etapie 4 w każdym kroku na GPU przesyłane były pełne macierze $\mathbf{H}_{ff}$ i $\mathbf{C}_{ff}$, a prawa strona układu obliczana była na CPU. Dla dużych modeli części wykonywane na CPU oraz przesyłanie danych stanowiły znaczącą część kosztu kroku: dla 4,77 mln węzłów agregacja trwała 726 ms, a krok GPU wraz z przesłaniem macierzy i prawą stroną 1154 ms (punkt 6.4). Ponieważ elementy są wyłącznie dodawane, zmiana macierzy w jednym kroku jest niewielka w porównaniu z ich rozmiarem, więc ponowne przesyłanie całych macierzy jest nadmiarowe.

### 8.2. Wprowadzone zmiany

Zmiany dotyczą pliku `fem3d/sparse_thermal.py`:

1. **Jednorazowe przesłanie macierzy.** Gdy liczba niewiadomych po raz pierwszy przekroczy 100 000, macierze $\mathbf{H}_{ff}$ i $\mathbf{C}_{ff}$ są przesyłane na GPU jednorazowo, a ich kopie w pamięci operacyjnej są usuwane.
2. **Przyrostowa aktualizacja na GPU.** W kolejnych krokach na kartę przesyłane są jedynie przyrosty macierzy z danego kroku (wkład nowych elementów oraz ścian odsłoniętych i przykrytych), które są dodawane do macierzy już na GPU.
3. **Prawa strona na GPU.** Iloczyn $\frac{1}{\Delta t}\mathbf{C}_{ff}\mathbf{T}_{0,f}$ obliczany jest na GPU. Na CPU pozostaje jedynie niewielki człon związany ze sprzężeniem ze stołem:
   $$
   \mathbf{P}_f - \mathbf{H}_{fd}\,\mathbf{T}_{\text{bed}} + \frac{1}{\Delta t}\,\mathbf{C}_{fd}\left(\mathbf{T}_{0,d} - \mathbf{T}_{\text{bed}}\right).
   $$
4. **Warunkowe tworzenie macierzy układu.** Macierz $\mathbf{A} = \mathbf{H}_{ff} + \mathbf{C}_{ff}/\Delta t$ tworzona jest na GPU tylko wtedy, gdy wolna pamięć karty przekracza 2,5-krotność rozmiaru macierzy $\mathbf{C}_{ff}$. W przeciwnym przypadku CG stosuje $\mathbf{H}_{ff}$ i $\mathbf{C}_{ff}$ osobno (dwa mnożenia rzadkiej macierzy przez wektor na iterację), co zmniejsza zapotrzebowanie na pamięć kosztem większej liczby operacji.
5. **Zwalnianie puli pamięci.** Pula pamięci CuPy jest opróżniana po każdym kroku, analogicznie do etapu 4.

### 8.3. Weryfikacja poprawności

Wyniki porównano z wersją z etapu 5 dla pierwszych 1000 s przypadku głównego (445 617 węzłów w $t$ = 1000 s): maks. $\lvert\Delta T\rvert$ = 2,3 · 10⁻¹³ K. Liczba iteracji CG w tym przedziale wyniosła 15 201 wobec 15 204 w wersji poprzedniej. Wyniki obu wersji są więc zgodne z dokładnością do błędów zaokrągleń.

### 8.4. Pomiary

Pierwsze 1000 s przypadku głównego (GPU, `MERGE_TRAVEL 1`):

| Wielkość | Etap 5 | Etap 6 |
|---|---|---|
| Czas całkowity | 73,6 s | 62,9 s (−15%) |
| Czas rozwiązywania układów | 46,4 s | 40,2 s |
| Czas agregacji | 18,6 s | 15,4 s |
| Łączna liczba iteracji CG | 15 204 | 15 201 |
| Pamięć kopii $\mathbf{H}$ + $\mathbf{C}$ na GPU | – | 160 MB |

Koszt kroku dla dużych rozmiarów modelu (kroki bez łączenia ruchów jałowych, $\Delta t$ = 1 s, jak w punkcie 6.4; średnia z 10 kroków po jednorazowym przesłaniu macierzy):

| Wielkość | 1,91 mln węzłów: etap 4 | 1,91 mln węzłów: etap 6 | 4,80 mln węzłów: etap 4 | 4,80 mln węzłów: etap 6 |
|---|---|---|---|---|
| Agregacja | 321 ms | 120 ms | 726 ms | 214 ms |
| Krok GPU (z prawą stroną) | 670 ms | 454 ms | 1154 ms | 704 ms |
| Łącznie | ok. 0,99 s | ok. 0,58 s (−42%) | ok. 1,89 s | ok. 0,92 s (−51%) |
| Iteracje CG | – | 57 | – | 32 |
| Pamięć $\mathbf{H}$ + $\mathbf{C}$ na GPU | – | 853 MB | – | 2377 MB |
| Zajęta pamięć karty | – | 2,22 GB | – | 3,97 GB |

Wartości dla etapu 4 pochodzą z punktu 6.4, gdzie podano je dla 1,9 mln i 4,77 mln węzłów. Zajętość pamięci karty odczytano funkcją `cudaMemGetInfo` dla całego urządzenia, obejmuje więc również kontekst CUDA i pamięć wykorzystywaną przez pulpit systemu.

Oszacowanie czasu obliczeń całego wydruku na GPU: ok. 2–2,5 h (szacunek), wobec ok. 4–5 h po etapie 5 (szacunek). Oszacowanie przyjmuje liniową zależność kosztu kroku od liczby węzłów $a + b\,n$, dopasowaną do dwóch powyższych punktów pomiarowych, oraz średnią liczbę ok. 3,9 mln węzłów w 9606 krokach. Oszacowanie to zweryfikowano późniejszym obliczeniem pełnego wydruku: zmierzony czas wyniósł 2 h 15 min (rozdział 12).

### 8.5. Wnioski i ograniczenia

Utrzymywanie macierzy na GPU między krokami i przesyłanie jedynie przyrostów usuwa koszt ponownego przesyłania pełnych macierzy, a obliczanie prawej strony na GPU ogranicza pracę wykonywaną na CPU. Zysk rośnie wraz z rozmiarem modelu (−42% dla 1,91 mln i −51% dla 4,80 mln węzłów), ponieważ koszt przesyłania pełnych macierzy jest proporcjonalny do ich rozmiaru, a przyrosty w jednym kroku mają rozmiar w przybliżeniu stały. Ograniczeniem jest pamięć karty: macierze dla całego wydruku muszą mieścić się w 8 GB pamięci GPU, a gdy brakuje miejsca na macierz $\mathbf{A}$, CG wykonuje dwa mnożenia macierz–wektor na iterację. Szacowany czas obliczeń całego wydruku potwierdził pomiar (2 h 15 min, rozdział 12).

---

## 9. Etap 7: przyspieszenie wizualizacji (VTK/GPU) (commit `b7798a3`)

### 9.1. Problem

Wraz ze wzrostem rozmiaru wyników wąskim gardłem stało się przeglądanie wyników, a nie same obliczenia. Pomiary wykonano dla ostatniej klatki ($t$ = 5000 s) wyniku `output/results/65x5base_5000s.npz` (punkt 14.4): 1 867 805 aktywnych elementów, 2 785 534 węzłów i 1 817 588 odsłoniętych ścian elementów.

Panel 3D oparty na bibliotece matplotlib rysował każdą ścianę jako osobny wielokąt, w całości na CPU. Limit 150 000 podczworokątów nie mógł zadziałać, ponieważ każda ściana wymaga co najmniej jednego czworokąta.

| Operacja (matplotlib) | Czas |
|---|---|
| Wyszukiwanie ścian zewnętrznych | 2,48 s |
| Podział na podczworokąty i interpolacja temperatur | 1,53 s |
| Budowa obiektu `Poly3DCollection` | 4,64 s |
| Rysowanie rysunku (Agg) | 12,71 s |
| **Łącznie na klatkę** | **ok. 21 s** |

Każdy obrót widoku wymagał pełnego ponownego rysowania (12,71 s), co w praktyce uniemożliwiało interaktywne oglądanie części.

**Analiza pomocnicza.** Wypełnienie (*flood fill*) powietrza połączonego z otoczeniem wykazało, że w chwili $t$ = 5000 s jedynie 578 570 z 1 817 588 odsłoniętych ścian (31,8%) styka się z powietrzem zewnętrznym. Pozostałe leżą wewnątrz rzadkiego wypełnienia (*infill*) pod górną warstwą podstawy. W chwili $t \approx 2000$ s, gdy wypełnienie jest jeszcze otwarte od góry, osiągalne z zewnątrz jest 100% ścian. Pomijanie ścian niewidocznych z zewnątrz nie zostało zaimplementowane; w nowym rozwiązaniu wszystkie ściany przetwarzane są przez GPU, a zasłonięte ściany odrzuca bufor głębokości (*z-buffer*).

### 9.2. Wprowadzone zmiany

1. **Nowy moduł `fem3d/render3d.py` (klasa `PyVistaView3D`).** Odsłonięte ściany tworzą jedną powierzchnię VTK (`PolyData`), której punktami są węzły siatki MES. Temperatury węzłowe są interpolowane wewnątrz każdej ściany przez GPU (*interpolate before map*). Nieliniową skalę barw odtwarza 256-elementowa liniowa tablica barw (*lookup table*), próbkowana przez tę samą normalizację `PowerNorm` ($\gamma = 0{,}5$) i mapę barw `turbo` co w widoku matplotlib opisanym w punkcie 11.2.
2. **Renderowanie poza ekranem.** VTK renderuje obraz poza ekranem (PyVista 0.49.1, VTK 9.7.1, RTX 2060 SUPER), a gotowy obraz wyświetlany jest w panelu 3D rysunku matplotlib (`imshow`). Widok z góry, pasek skali barw, tytuł oraz eksport PNG/GIF pozostały bez zmian.
3. **Ograniczenie przebudowy geometrii.** Powierzchnia budowana jest od nowa tylko przy zmianie liczby aktywnych elementów; w pozostałych przypadkach aktualizowane są jedynie wartości skalarne (temperatury).
4. **Interakcja.** Przeciągnięcie myszą obraca widok, a kółko myszy przybliża go. Ponownie renderowany i przenoszony (*blit*) jest wyłącznie panel 3D, bez przerysowywania całego rysunku.
5. **Oświetlenie.** Przyjęto składową otoczenia 0,45, rozproszoną 0,6 i zwierciadlaną 0, aby barwy ścian pozostawały zbliżone do barw paska skali.
6. **Wybór renderera.** Parametr `--renderer` (`auto`/`pyvista`/`matplotlib`); dotychczasowy widok matplotlib pozostaje rozwiązaniem zapasowym w przypadku braku biblioteki PyVista.
7. **Szybsze wyszukiwanie ścian zewnętrznych.** Funkcja `exterior_faces()` (plik `fem3d/visualization.py`) korzysta z gęstej siatki zajętości wokseli obejmującej prostopadłościan otaczający część, zamiast posortowanych kluczy i wyszukiwania binarnego (`searchsorted`), i zwraca tablice indeksów zamiast listy krotek.

### 9.3. Weryfikacja poprawności

Zmiany dotyczą wyłącznie prezentacji wyników i nie wpływają na wartości temperatur. Testy jednostkowe zakończyły się powodzeniem (8 z 8). Wygenerowane obrazy sprawdzono wizualnie: dla $t$ = 5000 s widoczne są ścianki części, a dla $t \approx 2000$ s – siatka wypełnienia, zgodna z widokiem z góry. Eksport GIF/PNG działa z oboma rendererami. W oknie przeglądarki wyników (Tk) przeciągnięcie myszą obracało kamerę zgodnie z oczekiwaniami.

### 9.4. Pomiary

Ta sama klatka ($t$ = 5000 s) na tym samym komputerze:

| Operacja | Przed (matplotlib) | Po (VTK) |
|---|---|---|
| Wyszukiwanie ścian zewnętrznych | 2,48 s | 0,41 s |
| Inicjalizacja sceny VTK | – | 0,97 s |
| Nowa klatka (nowa geometria: budowa powierzchni i renderowanie) | ok. 21 s | 1,37–1,40 s |
| Pełne rysowanie rysunku (Agg) | 12,71 s | 0,30 s |
| Obrót widoku (renderowanie i przeniesienie panelu) | 12,71 s | 60 ms (średnia z 10, poza ekranem); 66 ms (średnia z 15, w oknie Tk) |
| Otwarcie przeglądarki z pierwszą klatką | – | 2,95 s |
| Przejście do poprzedniej klatki | – | 1,60 s |

Czas wyświetlenia klatki skrócił się z ok. 21 s do ok. 1,4–1,7 s (ok. 13-krotnie), a czas obrotu widoku z 12,7 s do 0,06 s (ok. 200-krotnie).

### 9.5. Wnioski i ograniczenia

Przeniesienie rasteryzacji i interpolacji temperatur na GPU umożliwiło interaktywne oglądanie wyników o rozmiarze rzędu 2 mln elementów. Nadal rysowane są wszystkie odsłonięte ściany, łącznie z wnętrzem rzadkiego wypełnienia, dlatego wyświetlenie nowej klatki dużej części trwa ok. 1 s. Pomijanie ścian niestykających się z powietrzem zewnętrznym mogłoby dla części zamkniętych ograniczyć liczbę ścian do ok. 32% (punkt 9.1). Panel 3D nie wyświetla osi współrzędnych (są one dostępne w widoku z góry).

---

## 10. Etap 8: obniżenie progu solvera bezpośredniego (commit `6e25782`)

### 10.1. Problem

Od etapu 1 układy o rozmiarze do 20 000 niewiadomych rozwiązywano solverem bezpośrednim (`spsolve`, biblioteka SuperLU). Macierz układu zmienia się w każdym kroku, więc faktoryzacja wykonywana jest za każdym razem od nowa, a w bryle trójwymiarowej jej koszt szybko rośnie z liczbą niewiadomych wskutek wypełnienia (*fill-in*) czynników rozkładu.

W przypadku głównym problem był niewidoczny, ponieważ duży wydruk szybko przekracza ten próg. Ujawnił go nowy przypadek testowy „klepsydra" (`gcode/test_hourglass_prusa.gcode`; w chwili opracowania tego punktu plik nie był jeszcze włączony do repozytorium): 72 warstwy, 24 448 elementów i 28 361 węzłów. Przez większość wydruku układ miał poniżej 20 000 niewiadomych, a jeden krok trwał ok. 2–2,5 s, czyli dłużej niż krok na GPU dla 4,80 mln węzłów w przypadku głównym (punkt 8.4).

### 10.2. Wprowadzone zmiany

Próg stosowania solvera bezpośredniego (`_DIRECT_SOLVE_MAX` w pliku `fem3d/sparse_thermal.py`) obniżono z 20 000 do 1000 niewiadomych. Powyżej tej wartości stosowana jest metoda CG w postaci opisanej w punkcie 3.2. Próg użycia GPU (100 000 niewiadomych) oraz tolerancja względna CG ($10^{-10}$) pozostały bez zmian. Obecny dobór solvera przedstawia tabela:

| Liczba niewiadomych | Solver |
|---|---|
| do 1000 | bezpośredni (`spsolve`) |
| od 1000 do 100 000 | CG na CPU |
| od 100 000 | CG na GPU (na CPU, jeżeli GPU nie jest dostępne) |

### 10.3. Weryfikacja poprawności

| Porównanie | Maks. $\lvert\Delta T\rvert$ |
|---|---|
| Klepsydra: CG vs solver bezpośredni dla tych samych układów równań, 18 sprawdzonych kroków | 1,4 · 10⁻⁶ K |
| `test_box` (3051 węzłów): cała symulacja przed zmianą i po zmianie, wszystkie zapisane stany | 1,5 · 10⁻⁵ K |
| `test_square` (96 węzłów): cała symulacja przed zmianą i po zmianie | 0 (nadal solver bezpośredni) |

Różnice są pomijalne w stosunku do zakresu temperatur w modelu. Wartość 1,5 · 10⁻⁵ K jest tego samego rzędu co rozdzielczość formatu `float32`, w którym zapisywana jest historia temperatur. Wszystkie 11 testów jednostkowych zakończyło się powodzeniem.

### 10.4. Pomiary

Czas rozwiązania tych samych układów równań obiema metodami na CPU (klepsydra; ostatnią kolumnę obliczono z czasów zmierzonych):

| Krok | Liczba niewiadomych | Solver bezpośredni | CG | Iteracje CG | Stosunek czasów |
|---|---|---|---|---|---|
| 25 | 2 408 | 0,014 s | 0,0059 s | 28 | ok. 2 |
| 50 | 4 805 | 0,089 s | 0,0044 s | 21 | ok. 20 |
| 100 | 9 570 | 0,629 s | 0,0103 s | 27 | ok. 61 |
| 150 | 13 288 | 1,471 s | 0,0204 s | 26 | ok. 72 |
| 250 | 16 648 | 2,479 s | 0,0190 s | 21 | ok. 130 |
| 350 | 17 993 | 2,459 s | 0,0187 s | 20 | ok. 131 |
| 375 | 18 941 | 2,463 s | 0,0310 s | 27 | ok. 79 |

Dla układów o rozmiarze 232–961 niewiadomych czasy obu metod były zbliżone i wynosiły ok. 1–3 ms.

Czas całych symulacji:

| Przypadek | Przed zmianą | Po zmianie |
|---|---|---|
| `test_box` (3051 węzłów) | 0,7 s | 0,3 s |
| Klepsydra (ok. 440 s wydruku) | brak pomiaru przy tych samych ustawieniach | 12,8 s, w tym solver 10,7 s |

Symulację klepsydry wykonano w 512 krokach (13 554 iteracje CG) przy docelowej długości kroku 2 s, przewodności 0,13 W/(m·K), `ALPHA` 20 i bez zapisu historii na dysk. Wcześniejszy przebieg tego przypadku, sprzed zmiany progu, trwał 725 s, lecz wykonano go przy innych ustawieniach (685 kroków, krok 1 s, przewodność 0,25 W/(m·K), `ALPHA` 120, zapis historii w każdym kroku). Czasów tych nie można więc bezpośrednio porównywać, a ich iloraz nie jest miarą przyspieszenia.

### 10.5. Wnioski i ograniczenia

W zbadanym przypadku metoda CG była szybsza od solvera bezpośredniego już przy ok. 2400 niewiadomych, a przy ok. 17 000–18 000 niewiadomych ok. 130-krotnie. Zmiana ma największe znaczenie dla małych części, w których liczba niewiadomych przez znaczną część wydruku pozostaje między 1000 a 20 000.

Wpływu zmiany na obliczenie pełnego wydruku przypadku głównego nie zmierzono. Oczekuje się go jedynie na początku symulacji, dopóki układ ma poniżej 20 000 niewiadomych. Wyniki przedstawione w rozdziale 12 uzyskano z poprzednim progiem. Położenia punktu zrównania obu metod między 961 a 2408 niewiadomymi nie badano; na jego krańcach rozwiązanie układu trwa od ok. 1 do 14 ms, więc dokładna wartość progu ma niewielkie znaczenie.

---

## 11. Zmiany niezwiązane z wydajnością

Rozdział opisuje zmiany, które nie skracają czasu obliczeń, lecz zwiększają niezawodność długotrwałych obliczeń, czytelność wyników oraz przejrzystość kodu. Ze względu na ich charakter nie zostały one ujęte jako kolejne etapy optymalizacji.

### 11.1. Okresowe punkty kontrolne historii (commit `b91a725`)

**Problem.** W formacie v3 (etap 3) temperatury węzłowe są dopisywane do pliku `<nazwa>.T.f32` w trakcie obliczeń, natomiast plik metadanych `.npz` (geometria, czasy i zakresy temperatur poszczególnych stanów) zapisywany był dopiero po zakończeniu symulacji. Przerwanie procesu powodowało więc, że zapisane temperatury nie mogły zostać wczytane. Sytuacja taka wystąpiła podczas obliczeń pierwszych 5000 s przypadku głównego: proces został przerwany wskutek ponownego uruchomienia aplikacji, z której go uruchomiono, w chwili symulacji $t \approx 4435$ s. Na dysku pozostało 414 zapisanych stanów (556 458 415 wartości `float32`), lecz bez metadanych.

**Odtworzenie danych.** Metadane odtworzono, powtarzając aktywację elementów (topologię) dla kolejnych kroków bez rozwiązywania układu równań. Poprawność odtworzenia potwierdzono dokładną zgodnością łącznej liczby wartości w pliku temperatur z liczbą wynikającą z odtworzonych liczb węzłów oraz temperaturą 60 °C na węzłach stołu we wszystkich stanach.

**Wprowadzone zmiany.** Metoda `checkpoint()` klasy `SimulationHistory` (plik `fem3d/simulation_history.py`) opróżnia bufor pliku temperatur, wymusza jego zapis na dysk i zapisuje plik metadanych `.npz` dla wszystkich dotychczasowych stanów (bez kompresji, aby ograniczyć czas zapisu; końcowy zapis jest kompresowany). Każdy zapis pliku `.npz` odbywa się atomowo: najpierw do pliku tymczasowego, a następnie przez zamianę nazwy (`os.replace`), dzięki czemu przerwanie w trakcie zapisu nie pozostawia uszkodzonego pliku. Punkty kontrolne wykonywane są co `CHECKPOINT_INTERVAL` sekund czasu rzeczywistego (domyślnie 300 s; 0 oznacza zapis wyłącznie na końcu).

**Weryfikacja.** Symulację celowo przerwano po wykonaniu trzech punktów kontrolnych; historia wczytała się poprawnie z 35 stanami do chwili $t$ = 370,7 s. Przy późniejszym, niezamierzonym przerwaniu obliczeń (wyłączenie komputera) zachowano 330 stanów do chwili $t$ = 3543 s.

Po wprowadzeniu zmiany obliczenie pierwszych 5000 s przypadku głównego zostało wykonane w całości (1258 s, 468 stanów; punkt 14.4).

### 11.2. Czytelność wizualizacji temperatury (commit `0f0560f`)

**Problem.** Przy domyślnej mapie barw materiał ostygły do temperatury bliskiej otoczenia zlewał się z czarnym końcem skali, a liniowa skala barw przeznaczała większość kolorów na zakres wysokich temperatur, występujących jedynie w niewielkim otoczeniu dyszy.

**Wprowadzone zmiany** (plik `fem3d/visualization.py`):

1. Domyślna mapa barw `turbo` z pominiętym końcem bliskim czerni.
2. Nieliniowa normalizacja skali barw `PowerNorm` z wykładnikiem $\gamma = 0{,}5$ (parametr `--gamma`; $\gamma = 1$ oznacza skalę liniową), która rozciąga zakres barw w obszarze niskich temperatur, gdzie znajduje się większość ostygłej części.
3. Obcinanie temperatur do zakresu skali przed normalizacją, wykonywane jawnie; zastosowanie normalizacji z wbudowanym obcinaniem powodowało błędne podziałki na pasku skali barw.
4. Cieniowanie ścian w widoku 3D zależne od ich orientacji, dzięki czemu ściany górne i boczne o tej samej temperaturze pozostają rozróżnialne.

Zmiany dotyczą wyłącznie prezentacji wyników i nie wpływają na wartości temperatur.

### 11.3. Reorganizacja struktury repozytorium (commit `f1f6dd8`)

Kod symulacji przeniesiono z katalogu `FEM_simulation/3D/` do pakietu `fem3d/` z importami względnymi. Plik `MES_Classes_3D.py` zmieniono na `fem3d/mes_classes_3d.py`; importy odwoływały się wcześniej do nazwy pisanej małymi literami, co działało wyłącznie w systemach plików nierozróżniających wielkości liter. Nową strukturę przedstawia tabela:

| Katalog / plik | Zawartość |
|---|---|
| `fem3d/` | Pakiet symulacji (`full_simulation.py`, `sparse_thermal.py`, `g_code_translation.py`, `simulation_history.py`, `visualization.py`, `mes_classes_3d.py`, `gui.py` – dawny `main.py`) |
| `fem3d/paths.py` | Ścieżki katalogów projektu |
| `config/` | Pliki ustawień: `simulation_settings.txt` oraz nowy `test_square_settings.txt` (elementy 5 mm dla przypadku pomocniczego) |
| `gcode/` | Pliki wejściowe G-code |
| `output/results/` | Wyniki symulacji (wyłączone z repozytorium) |
| `output/renders/` | Wygenerowane obrazy |
| `tests/` | Testy jednostkowe (pytest) |
| `legacy/` | Kod dwuwymiarowy oraz pierwotny gęsty solver 3D (etap 0) |

Punkty wejścia programu:

| Polecenie | Funkcja |
|---|---|
| `python main.py` lub `python -m fem3d` | Interfejs graficzny |
| `python -m fem3d.full_simulation` | Symulacja z wiersza poleceń |
| `python -m fem3d.visualization` | Przeglądanie zapisanych wyników |

Historia zapisywana przez wersję wierszowoleceniową domyślnie trafia, tak jak w interfejsie graficznym, do pliku `output/results/<nazwa pliku G-code>.npz`. Dodano także opis programu w języku angielskim (`README.md`).

### 11.4. Sterowanie prędkością odtwarzania (commit `18a84b1`)

**Problem.** Przeglądarka wyników odtwarzała kolejne stany ze stałą przerwą 400 ms, do której dochodził czas rysowania klatki (dla dużej części z rendererem VTK ok. 1,4 s), co dawało ok. jednej klatki na sekundę. Odtworzenie wyniku 5000 s przypadku głównego (468 stanów) trwało kilka minut, a eksport GIF zawsze obejmował wszystkie 468 klatek.

**Wprowadzone zmiany.** W pliku `fem3d/visualization.py` dodano zegar odtwarzania, który odtwarza wynik z prędkością będącą wielokrotnością rzeczywistego czasu wydruku: 10×, 30×, 60×, 120×, 300×, 600×, 1200× lub „każda klatka" (tak szybko, jak pozwala rysowanie). Wyświetlany jest ostatni stan, którego czas symulacji został osiągnięty po upływie czasu rzeczywistego pomnożonego przez prędkość; gdy rysowanie jest wolniejsze od zadanego tempa, klatki są pomijane. Domyślnie wybierana jest ta z dostępnych prędkości, przy której odtworzenie całego wyniku trwa najbliżej 30 s. Prędkość ustawia się w interfejsie graficznym (pole z szacowanym czasem odtwarzania), klawiszami +/− w przeglądarce matplotlib oraz parametrem `--speed` w wierszu poleceń. Eksport animacji próbkuje stany z wybraną prędkością przy co najwyżej 10 klatkach na sekundę; przy małych prędkościach liczba klatek na sekundę jest obniżana, tak aby zachować tempo bez powtarzania stanów. Funkcja `save_animation()` przyjmuje listę klatek. Dodano testy `tests/test_playback.py` (łącznie 11 testów zakończonych powodzeniem).

**Pomiary** (wynik 5000 s przypadku głównego, 468 stanów co 10 s czasu wydruku). Domyślna prędkość wynosi 120×, co daje ok. 42 s odtwarzania całego wyniku. W interfejsie graficznym przy 600× całe 5000 s odtworzono w 10,5 s, rysując 13 klatek (pozostałe pominięto); przy 60× odtworzono 701 s wydruku w 12,2 s, tj. z prędkością 57× – różnica wynika z czasu rysowania pierwszej klatki.

| Prędkość | Klatki GIF | Klatki na sekundę | Długość animacji |
|---|---|---|---|
| każda klatka | 468 | 10 | 46,8 s |
| 10× | 454 | 0,94 | 484 s (zakładane 499 s) |
| 60× | 454 | 5,63 | 80,6 s (zakładane 83,2 s) |
| 120× | 417 | 10 | 41,7 s |
| 300× | 168 | 10 | 16,8 s |
| 600× | 85 | 10 | 8,5 s |
| 1200× | 43 | 10 | 4,3 s |

---

## 12. Obliczenie pełnego wydruku

Rozdział przedstawia wyniki pierwszego obliczenia całego wydruku przypadku głównego, wykonanego po wprowadzeniu etapów 1–7, a przed obniżeniem progu solvera bezpośredniego (etap 8). Zastępują one wcześniejsze szacunki czasu obliczeń pełnego wydruku (punkty 6.4, 7.4 i 8.4), które w tych punktach pozostawiono jako szacunki z danego etapu prac.

### 12.1. Konfiguracja

| Parametr | Wartość |
|---|---|
| Zakres | cały G-code, oś czasu wydruku 12 049 s (ok. 3 h 21 min) |
| Liczba kroków procesu | 9606 (`MERGE_TRAVEL 1`, $\Delta t$ = 1 s) |
| Solver | `SOLVER_DEVICE gpu` – CG w bibliotece CuPy, macierze przechowywane na GPU między krokami (etap 6) |
| Zapis historii | `HISTORY_INTERVAL` 30 s, punkty kontrolne co 300 s |
| Sprzęt | stanowisko z punktu 1.2 |

### 12.2. Wyniki

| Wielkość | Wartość |
|---|---|
| Czas obliczeń (wall time) | 8123 s = 2 h 15 min (pętla symulacji 8096 s) |
| Stosunek czasu obliczeń do czasu wydruku | ok. 0,67 |
| Rozwiązywanie układów | 5104 s (63%) |
| Agregacja | 2279 s (28%) |
| Pozostałe (przetwarzanie G-code, zapis historii) | ok. 9% |
| Łączna liczba iteracji CG | 343 251 (średnio ok. 36 na krok, maks. 55) |
| Aktywne elementy / węzły na końcu | 4 912 716 / 7 458 578 |
| Tablice modelu na końcu | 593 MB |
| Szczytowe zużycie pamięci RAM (peak working set) | 2,87 GB |
| Szczytowa pamięć zadeklarowana (peak commit) | 11,2 GB (na końcu obliczeń) |
| Pamięć GPU na końcu | ok. 8,6 GB |
| Historia | 395 stanów; 5,75 GB temperatur `float32` (`.T.f32`) i 94 MB metadanych `.npz` |
| Zakres temperatur w całym obliczeniu | 10,6–152,1 °C |

Średni czas rozwiązania układu w jednym kroku rośnie w przybliżeniu liniowo z rozmiarem siatki:

| Kroki | Liczba węzłów | Średni czas rozwiązania kroku |
|---|---|---|
| 0–1000 | ≤ 0,9 mln | 0,13 s |
| 1000–3000 | ok. 2,5 mln | 0,44 s |
| 3000–6000 | ok. 4,8 mln | 0,80 s |
| 6000–9000 | ok. 7,1 mln | 1,27 s |
| końcowe | 7,46 mln | 1,54 s |

Liczba iteracji CG w żadnym kroku nie przekroczyła 55, co potwierdza, że start od pola z poprzedniego kroku w połączeniu z preconditionerem Jacobiego (etap 1) pozostaje skuteczny w całym zakresie rozmiarów układu.

Wizualizacja wyniku: pojedyncza klatka PNG (widok 3D VTK i widok z góry) generowana jest w 6–9 s łącznie z wczytaniem danych, a animacja GIF przy prędkości 1200× (ok. 100 klatek, 3,9 MB) – w 237 s.

### 12.3. Porównanie z szacunkami

| Wielkość | Szacunek | Pomiar |
|---|---|---|
| Czas obliczeń na GPU | ok. 2–2,5 h po etapie 6 (punkt 8.4) | 2 h 15 min |
| Stosunek do czasu wydruku | ok. 0,6–0,75 (punkt 14.4) | ok. 0,67 |
| Pamięć RAM | 6–7 GB po etapie 3 (punkt 5.4) | 2,87 GB peak working set; 11,2 GB peak commit |

Zmierzony czas obliczeń mieści się w przedziale oszacowanym po etapie 6. Dla porównania, szacunek dla wariantu CPU z etapu 4 wynosił 30–40 h (punkt 6.4), a solver gęsty (etap 0) był dla tego przypadku niewykonalny ze względu na pamięć. Historii nie da się bezpośrednio porównać z szacunkami z punktu 5.4, ponieważ obliczenie wykonano z innym odstępem zapisu (30 s).

### 12.4. Wnioski i ograniczenia

Cały wydruk o czasie 3 h 21 min został zasymulowany w 2 h 15 min na pojedynczym komputerze stacjonarnym, tj. szybciej niż trwa sam wydruk. Rozwiązywanie układów pozostaje dominującym składnikiem (63%), a agregacja na CPU stanowi 28% czasu. Pamięć karty graficznej (ok. 8,6 GB raportowane na końcu przy karcie 8 GB) osiągnęła granicę możliwości, więc dla części o większej liczbie elementów karta ta nie wystarczy bez dalszych zmian (np. zgrubiania siatki starszego materiału, punkt 14.5). Zakres temperatur obejmuje wartości poniżej temperatury otoczenia (20 °C); są one, podobnie jak przeregulowanie, artefaktem spójnej macierzy pojemności (rozdział 13, pozycja 1).

---

## 13. Znane ograniczenia modelu i dalsze kierunki prac

1. **Przeregulowanie temperatury przy spójnej macierzy pojemności.** Stosowana spójna (*consistent*) macierz pojemności $\mathbf{C}$ powoduje w pierwszych 150 s wydruku lokalne przekroczenie temperatury do 257,5 °C, tj. powyżej temperatury dyszy (230 °C). Jest to znana cecha spójnej macierzy pojemności przy skokowych zmianach temperatury, prowadząca do naruszenia zasady maksimum. Zastosowanie macierzy skupionej (*lumped*, diagonalnej) ogranicza maksimum do 206,1 °C. Zmiana ta nie została jeszcze wprowadzona do solvera.
2. **Element niepodparty z linii czyszczącej.** Linia czyszcząca dyszy (*purge*) drukarki Prusa Core One na wysokości $Z$ = 1,0 mm tworzy pojedynczy element bez połączenia z resztą wydruku i ze stołem, który stygnie do temperatury otoczenia (20 °C). Nie wpływa on na pozostałą część rozwiązania, ale zaburza skalę barw i statystyki minimalnej temperatury.
3. **Części wykonywane na CPU.** Po przeniesieniu rozwiązania układu na GPU wąskim gardłem stały się agregacja macierzy, obliczanie prawej strony i przesyłanie danych na kartę (punkt 6.4). Etap 6 ograniczył te koszty (punkt 8.4), jednak agregacja przyrostów macierzy nadal wykonywana jest na CPU.
4. **Pamięć karty graficznej.** Przy obliczeniu całego wydruku pamięć GPU osiągnęła granicę pojemności karty 8 GB (rozdział 12); większe części wymagają karty o większej pamięci lub zmniejszenia liczby niewiadomych.
5. **Temperatury poniżej temperatury otoczenia.** W obliczeniu całego wydruku wystąpiło minimum 10,6 °C, poniżej temperatury otoczenia 20 °C; jest to, podobnie jak przeregulowanie z pozycji 1, artefakt spójnej macierzy pojemności.

---

## 14. Porównanie z rozwiązaniami komercyjnymi i literaturą

Niniejszy rozdział zestawia przyjęte w pracy założenia dyskretyzacji – w szczególności rozmiar elementu względem szerokości ścieżki (ekstrudatu) i wysokości warstwy – z praktyką stosowaną w oprogramowaniu komercyjnym oraz w literaturze naukowej, a także omawia stosowane tam metody ograniczania kosztu obliczeń. Przegląd opiera się na dokumentacji producentów i publikacjach wymienionych w bibliografii (punkt 14.7). W przypadkach, w których źródło nie zostało zweryfikowane bezpośrednio, zaznaczono to w tekście.

W niniejszej pracy przyjęto element o wymiarach 0,45 × 0,45 × 0,2 mm, tj. o szerokości równej szerokości ekstruzji i wysokości równej wysokości warstwy; jeden element odpowiada więc fragmentowi jednej ścieżki w jednej warstwie, a aktywacja elementów jest binarna (element nieaktywny albo w całości aktywny).

### 14.1. Oprogramowanie komercyjne

**Abaqus (Dassault Systèmes, moduł AM Modeler / AM plug-in, procesy FDM i LDED).** Przekrój ścieżki modelowany jest jako prostokąt, którego szerokość i wysokość podawane są w tabeli parametrów `ABQ_AM_MaterialDeposition_Bead` [2]. Elementy aktywowane są na podstawie przecięcia ścieżki narzędzia z siatką (*toolpath–mesh intersection*), dzięki czemu siatka nie musi odwzorowywać przebiegu ścieżki [2]. Należy zaznaczyć, że strona dokumentacji [2] zwróciła przy próbie dostępu błąd HTTP 403, a przytoczone informacje o tabeli parametrów ścieżki pochodzą ze streszczeń tej strony w wynikach wyszukiwania i nie zostały zweryfikowane w pełnym tekście. Abaqus/Standard umożliwia częściową aktywację elementów bryłowych: dodawany ułamek objętości elementu może być dowolny, a uśrednione (zhomogenizowane) zmienne stanu wyznaczane są regułą mieszanin [1, 3]. Dokumentacja ostrzega, że zbyt małe ułamki objętości mogą prowadzić do osobliwości numerycznej [1]. Starsza dokumentacja (z 2017 r.) dopuszczała wyłącznie aktywację binarną 0/1. Częściowa aktywacja oznacza, że elementy mogą być większe od przekroju ścieżki i wypełniane częściowo.

**Ansys Additive (Workbench Additive, proces metalowy PBF – stapianie w złożu proszku).** Stosowane są tzw. superwarstwy (*super layers*): jedna warstwa elementów reprezentuje 10–20 fizycznych warstw proszku, co dla warstw o grubości 25 µm odpowiada elementom o wysokości 0,25–0,5 mm [4]. Czas obliczeń szacowany jest zależnością [4]
$$
t_{\text{obl}} \approx t_{\text{sym}} \cdot \left(\frac{h_{\text{siatki}}}{h_{\text{warstwy}}}\right)^{0{,}33},
$$
gdzie $h_{\text{siatki}}$ jest wysokością warstwy elementów, a $h_{\text{warstwy}}$ – grubością nakładanej warstwy. Wszystkie warstwy elementów muszą mieć jednakową wysokość [5]. Adaptacyjna siatka typu *octree* (*AM octree adaptive meshing*) łączy w uprzednio nałożonych warstwach 8 sześciennych wokseli w jeden [6]. Workbench Additive nagrzewa jednocześnie całe grupy warstw, natomiast Additive Print modeluje proces punkt po punkcie wzdłuż wektorów skanowania [4]. Informacje pochodzą ze streszczeń stron dokumentacji [4–6] w wynikach wyszukiwania. Należy podkreślić różnicę skali: warstwy w procesach metalowych mają grubość 20–50 µm, więc bezwzględna wysokość elementu jest porównywalna z przyjętą w niniejszej pracy wartością 0,2 mm lub od niej większa.

**Autodesk Netfabb Local Simulation (procesy metalowe).** Stosowana jest prostopadłościenna siatka wokselowa [7]. Parametr *layers per element* określa najmniejszy rozmiar elementu, np. 0,04 mm × 5 = 0,20 mm; wersja Utility LT dopuszcza co najwyżej 20 warstw na element [7]. Parametr *coarsening generations* określa łączenie małych elementów w większe [8]. Zalecana reguła praktyczna to co najmniej 2 elementy na grubości ścianki, przy czym grubość elementu nie powinna przekraczać połowy grubości najcieńszej ścianki; zalecane jest również przeprowadzenie analizy zbieżności siatki [9].

### 14.2. Literatura dotycząca procesu FFF/FDM

**Moritzer i Hecker (2022)** [10] przeprowadzili symulację procesu FDM w programie Abaqus 2019 z modułem AM, metodą aktywacji elementów (*birth–death*), dla sześcianu o boku 15 mm. Siatka standardowa miała wymiary 0,45 mm w płaszczyźnie x-y (szerokość ścieżki) i 0,2 mm w kierunku z (wysokość warstwy), a więc identyczne z przyjętymi w niniejszej pracy. Badano warianty o wysokości elementu równej 2-, 3- i 5-krotności wysokości warstwy oraz o wymiarze w płaszczyźnie x-y równym 0,5 i 0,2 szerokości ścieżki; wariantu 0,2 nie udało się obliczyć z powodu niewystarczającej pamięci RAM. Rozdzielczość siatki miała istotny wpływ na wyniki; największe odchylenie w kierunku x wykazał wariant z trzema warstwami na element. Wielkość przyrostu czasowego nie miała istotnego wpływu na wyniki. Czas obliczeń rósł liniowo z liczbą elementów, a obliczenia na 40 wątkach procesora były wolniejsze niż na jednym wątku. Autorzy stwierdzają, że takie podejście nie jest właściwe do precyzyjnego przewidywania odchyłek geometrycznych.

**Ramos, Mittermeier i Kiendl (2022)** [11] stosowali program Ansys Mechanical APDL 19.2 i elementy SOLID70; domyślny rozmiar elementu odpowiadał szerokości ekstrudowanego filamentu i wysokości warstwy, a przed wszystkimi symulacjami przeprowadzono analizy zbieżności.

**Ramos, Mittermeier i Kiendl (2023)** [12] w tym samym środowisku (Ansys Mechanical APDL 19.2, SOLID70) przyjęli szerokość elementu równą szerokości filamentu (0,5 mm), długość równą szerokości i wysokość równą wysokości warstwy (0,2 mm), dla PLA, temperatury dyszy 210 °C i stołu 60 °C. Zastosowali hybrydową aktywację elementów oraz adaptacyjne, sterowane oszacowaniem błędu zgrubianie siatki w starszym materiale, ze współczynnikiem 2 w kierunkach x, y i z na każdy poziom zgrubienia. Samo przesiatkowanie zmniejszyło czas obliczeń do 50% czasu modelu domyślnego, a przesiatkowanie połączone ze zgrubianiem – do 19%, przy odchyleniach temperatury rzędu 5%. Test obejmował 62 720 kroków czasowych.

**Zeng i in. (2019)** [13] (Ford we współpracy z LSTC) stosowali program LS-DYNA. Zwracają uwagę, że w siatce wokselowej rozmiar elementu jest w dużej mierze wyznaczony przez wysokość warstwy. Zamiast tego zastosowali aktywację stanu materiału sterowaną warunkiem `*BOUNDARY_TEMPERATURE_TRAJECTORY`, który uniezależnia siatkę od ścieżki druku. Zastosowano siatkę dopasowaną do geometrii części, której rozmiar w płaszczyźnie druku może być znacznie większy niż w kierunku narastania, co istotnie zmniejsza liczbę elementów. Przyjęto jedną warstwę elementów na jedną drukowaną warstwę (0,4 mm) przy szerokości ścieżki 0,3 mm. Autorzy zauważają również, że większość szybkich metod łączy warstwy, co pomija większość wpływów procesowych.

### 14.3. Zestawienie

| Narzędzie / praca | Proces | Rozmiar elementu względem ścieżki i warstwy | Metoda ograniczenia kosztu obliczeń | Źródło |
|---|---|---|---|---|
| Niniejsza praca | FFF (PLA) | 0,45 × 0,45 × 0,2 mm = szerokość ekstruzji × wysokość warstwy | Solver rzadki, układ zredukowany, CG na GPU, łączenie ruchów jałowych (etapy 1–6) | – |
| Abaqus AM | FDM, LDED | Dowolny; częściowa aktywacja dopuszcza elementy większe od ścieżki | Aktywacja przez przecięcie ścieżki z siatką, częściowa aktywacja | [1–3] |
| Ansys Workbench Additive | metal PBF | 10–20 warstw na element (0,25–0,5 mm przy warstwie 25 µm) | Superwarstwy, siatka *octree* (8 wokseli → 1) | [4–6] |
| Autodesk Netfabb | metal | *Layers per element*, do 20 warstw w Utility LT | Siatka wokselowa, *coarsening generations* | [7–9] |
| Moritzer, Hecker 2022 | FDM | Standard 0,45 × 0,2 mm; warianty 2–5 warstw na element | Badanie wpływu zgrubienia (wynik: istotny wpływ) | [10] |
| Ramos i in. 2022 | FFF | Szerokość filamentu × wysokość warstwy | – | [11] |
| Ramos i in. 2023 | FFF (PLA) | 0,5 × 0,5 × 0,2 mm | Przesiatkowanie i adaptacyjne zgrubianie (19% czasu) | [12] |
| Zeng i in. 2019 | FFF | Jedna warstwa elementów na warstwę 0,4 mm, ścieżka 0,3 mm; w płaszczyźnie większe | Siatka dopasowana niezależna od ścieżki | [13] |

### 14.4. Czas obliczeń względem czasu wydruku

Opublikowanych danych umożliwiających porównanie czasu obliczeń z czasem rzeczywistego wydruku jest niewiele. Większość prac podaje czasy względne (w odniesieniu do własnego modelu bazowego) albo nie podaje ich wcale, a wyniki silnie zależą od sprzętu, rozdzielczości siatki i stopnia szczegółowości modelu. Poniższe porównanie ma zatem wyłącznie charakter orientacyjny.

**Wynik niniejszej pracy (pomiar z 20.10.2026).** Obliczono pierwsze 5000 s wydruku przypadku głównego na GPU (RTX 2060 SUPER, Ryzen 5 5600), z `MERGE_TRAVEL 1`, $\Delta t$ = 1 s i `HISTORY_INTERVAL` 10 s:

| Wielkość | Wartość |
|---|---|
| Czas obliczeń (wall time) | 1258 s (21 min); z uruchomieniem i zapisem wyników 21 min 17 s |
| Odwzorowany czas wydruku | 5000 s (83 min) |
| Stosunek czasu obliczeń do czasu wydruku | ok. 0,25–0,26 (ok. 4 razy szybciej niż wydruk) |
| Aktywne elementy / węzły na końcu | 1 867 805 / 2 785 534 |
| Wysokość części na końcu | 11,6 mm (podstawa 6,4 mm i ok. 5 mm ścianek) |
| Liczba zapisanych stanów | 468 |
| Czas rozwiązywania układów / agregacji | 830 s / 332 s |
| Łączna liczba iteracji CG | 120 795 |

Koszt kroku rośnie wraz z rozmiarem części, więc stosunek ten nie przenosi się na cały wydruk. Obliczenie pełnego wydruku (oś czasu 12 049 s, 7 458 578 węzłów na końcu) trwało 8123 s (2 h 15 min), co odpowiada stosunkowi ok. 0,67 (pomiar, rozdział 12).

**Dane z literatury i od producentów:**

- Gamdha i in. [15] (Iowa State University) – wokselowa/oktalna (*octree*) MES sterowana kodem G, biblioteka PETSc, do 256 procesorów. Przy wokselach 0,28 mm (równych wysokości warstwy): Stanford Bunny – 48 min obliczeń wobec 148 min wydruku (stosunek ok. 0,32), 3D Benchy – 55 min wobec 96 min (ok. 0,57). Końcowa liczba stopni swobody ok. 2,0–2,7 mln jest porównywalna z 2,8 mln węzłów w powyższym pomiarze, jednak obliczenia prowadzono na klastrze HPC. Autorzy wskazują obliczenia szybsze od rzeczywistego czasu druku jako jeden z głównych celów pracy. Przytaczają też pracę Baigesa i in. (adaptacyjna MES na siatce *octree* dla AM), w której ok. 100 kroków czasowych trwało ok. 500 min (dane cytowane za [15], źródło pierwotne nie zostało przeanalizowane).
- Ramos i in. [12] podają wyłącznie czasy względne (zgrubianie: 0,16–0,35 czasu modelu domyślnego, 62 720 kroków czasowych), bez odniesienia do czasu wydruku.
- Moritzer i Hecker [10] podają liniowy wzrost czasu obliczeń z liczbą elementów, lecz wartości liczbowe przedstawiono jedynie na wykresie; w tekście nie odnaleziono odniesienia do czasu wydruku.
- Aibuild [16] (producent oprogramowania dla wielkoformatowego druku z ekstruzją) podaje w materiałach marketingowych wyniki „wewnętrznych testów": ok. 100 h dla ogólnego programu MES, ok. 30 h dla programu MES dedykowanego AM i ok. 4 h dla własnego rozwiązania GPU w chmurze, bez wskazania części ani czasu jej wydruku (wspomniano jedynie ogólnie o wydrukach wielkoformatowych trwających 20 h). Danych tych nie należy traktować jako porównania naukowego.
- Dla kontekstu, w innym procesie (metalowy PBF): symulacje w skali całej części z odwzorowaniem ścieżek skanowania trwają od kilku godzin do ok. tygodnia [17]; Denlinger i in. raportowali ok. 15 h obliczeń cieplnych dla części o 107 warstwach na 16 rdzeniach (dane cytowane za [18]).
- Nie odnaleziono opublikowanych czasów obliczeń w odniesieniu do czasu wydruku dla programów Abaqus AM Modeler (FDM), Digimat-AM (FFF), Ansys i Netfabb. Raport projektu PADICTON (CORDIS) dotyczący Digimat-AM podaje jedynie, że nowy solver iteracyjny skrócił czas symulacji cieplnej o 30% [19].

**Wniosek.** Ze względu na niewielką liczbę porównywalnych danych oraz silną zależność od sprzętu, siatki i modelu porównanie ma charakter wyłącznie orientacyjny. W tych granicach symulacja opracowana w niniejszej pracy przebiega szybciej niż rzeczywisty wydruk (stosunek ok. 0,25–0,26 zmierzony dla pierwszych 5000 s i ok. 0,67 zmierzony dla całego wydruku). Mieści się to w zakresie jedynej bezpośrednio porównywalnej pracy dotyczącej FFF (0,32–0,57 [15]), przy czym wynik uzyskano na pojedynczym komputerze stacjonarnym z konsumencką kartą graficzną, a nie na klastrze z 256 procesorami.

### 14.5. Wnioski

1. Przyjęty w niniejszej pracy element o wymiarach szerokość ekstruzji × wysokość warstwy (0,45 × 0,2 mm) odpowiada typowej praktyce w badaniach procesu FFF [11–13] oraz standardowej konfiguracji z pracy Moritzera i Heckera [10].
2. Komercyjne narzędzia do procesów metalowych rutynowo łączą 10–20 warstw w jednym elemencie [4, 7], jednak warstwy w tych procesach są około dziesięciokrotnie cieńsze. Dla procesu FFF Moritzer i Hecker wykazali, że elementy obejmujące kilka warstw zmieniają wyniki [10]; bezpośrednie przeniesienie tego podejścia na FFF nie jest więc uzasadnione bez analizy zbieżności.
3. Elementy większe od przekroju ścieżki w płaszczyźnie druku są możliwe przy częściowej aktywacji elementów (Abaqus [1]) lub przy siatce dopasowanej do części, niezależnej od ścieżki (LS-DYNA [13]). Wymaga to jednak odejścia od binarnej aktywacji stosowanej w niniejszej pracy.
4. Najskuteczniejszym sposobem przyspieszenia obliczeń, stosowanym zarówno w oprogramowaniu komercyjnym, jak i w literaturze, jest utrzymywanie drobnej siatki w otoczeniu dyszy i zgrubianie siatki w starszym materiale (siatka *octree* w Ansys [6], *coarsening generations* w Netfabb [8], adaptacyjne zgrubianie w pracy Ramosa i in. – 19% czasu obliczeń [12]). Stanowi to naturalny kolejny etap rozwoju solvera opisanego w niniejszej pracy.

### 14.6. Ograniczenia przeglądu

- Program Digimat-AM (MSC/Hexagon) obsługuje proces FFF z siatką wokselową za pośrednictwem solvera Marc, jednak nie odnaleziono opisu ustawień siatki dla procesu FFF.
- Nie odnaleziono opisu ustawień siatki w programie Simufact Additive.
- Pełny tekst pracy Cattenone i in. (2019) dotyczącej symulacji odkształceń w procesie FDM w programie Abaqus (J. Manuf. Sci. Eng.) nie został przeanalizowany [14].
- Dane o czasie obliczeń względem czasu wydruku są nieliczne i niejednorodne (punkt 14.4); nie odnaleziono takich danych dla programów komercyjnych do procesu FFF.
- Część informacji o dokumentacji Abaqus [2] i Ansys [4–6] pochodzi ze streszczeń w wynikach wyszukiwania, a nie z bezpośredniej lektury pełnych stron dokumentacji.

### 14.7. Bibliografia

1. Dassault Systèmes, Dokumentacja programu Abaqus 2025, rozdział dotyczący aktywacji elementów. https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-elemactivation.htm
2. Dassault Systèmes, Dokumentacja programu Abaqus 2024, rozdział dotyczący technik specjalnych dla wytwarzania przyrostowego (LDED). https://docs.software.vt.edu/abaqusv2024/English/SIMACAEANLRefMap/simaanl-c-amspecialpurpose-lded.htm (strona niedostępna przy próbie odczytu – HTTP 403; informacje ze streszczeń w wynikach wyszukiwania)
3. Dassault Systèmes, Dokumentacja programu Abaqus 2024, procedura użytkownika UEPACTIVATIONVOL. https://docs.software.vt.edu/abaqusv2024/English/SIMACAESUBRefMap/simasub-c-uepactivationvol.htm
4. Ansys, Inc., Dokumentacja Ansys Additive 2024 R2, wytwarzanie przyrostowe w środowisku Workbench. https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/add_ag/add_ag_AM_in_WB.html
5. Ansys, Inc., Dokumentacja Ansys Additive 2024 R2, ustawienia siatki. https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/add_ag/apply_mesh_controls_wowiz.html
6. Ansys, Inc., Dokumentacja Ansys Additive 2024 R2, adaptacyjna siatka typu octree. https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/add_ag/add_ag_adv_top_octree.html
7. Autodesk, Dokumentacja Netfabb Local Simulation 2019 (Utility), parametr layers per element. https://help.autodesk.com/cloudhelp/2019/ENU/NTFABLS-Utility-Help/files/GUID-C579FA00-7436-49BE-9CDE-019D161F024C.htm
8. Autodesk, Dokumentacja Netfabb Local Simulation 2024, parametr coarsening generations. https://help.autodesk.com/cloudhelp/2024/ENU/NTFABLS-Help/files/GUID-18CE242B-84BB-4562-9F89-0CF53226A5FF.htm
9. Autodesk, *Mesh convergence using Autodesk Netfabb Simulation*, Autodesk Advanced Manufacturing Blog, 8.12.2020. https://blogs.autodesk.com/advanced-manufacturing/2020/12/08/mesh-convergence-using-autodesk-netfabb-simulation
10. Moritzer E., Hecker F., *Validation and comparison of FEM-simulation results of the fused deposition modeling process under consideration of different mesh resolutions*, Proceedings of the Solid Freeform Fabrication Symposium, 2022. https://utw10945.utweb.utexas.edu/sites/default/files/2022/Validation%20and%20Comparison%20of%20Fem-Simulation%20Result.pdf
11. Ramos N., Mittermeier C., Kiendl J., *Experimental and numerical investigations on heat transfer in fused filament fabrication 3D-printed specimens*, The International Journal of Advanced Manufacturing Technology 118 (2022) 1367–1381. https://arxiv.org/abs/2305.04307
12. Ramos N., Mittermeier C., Kiendl J., *Efficient simulation of the heat transfer in fused filament fabrication*, Journal of Manufacturing Processes 94 (2023) 550–563 (open access, CC BY). https://athene-forschung.unibw.de/doc/144991/144991.pdf
13. Zeng D., Rebandt M., Lacaria G., Lee E., Su X., Zheng J., Zhu X., *Numerical simulation of the temperature history for plastic parts in fused filament fabrication (FFF) process*, Proceedings of the Solid Freeform Fabrication Symposium, 2019. https://utw10945.utweb.utexas.edu/sites/default/files/2019/106%20Numerical%20Simulation%20of%20the%20Temperature%20History%20fo.pdf
14. Cattenone A. i in., praca dotycząca symulacji odkształceń w procesie FDM w programie Abaqus, Journal of Manufacturing Science and Engineering, 2019 (pełny tekst nie został przeanalizowany). https://iris.unipv.it/handle/11571/1248608
15. Gamdha D., Saurabh K., Ganapathysubramanian B., Krishnamurthy A., *High-Resolution Thermal Simulation Framework for Extrusion-based Additive Manufacturing of Complex Geometries*, arXiv:2305.07120. https://arxiv.org/abs/2305.07120
16. Aibuild, *Finite element thermal simulation* (materiały producenta). https://ai-build.com/resources/finite-element-thermal-simulation/
17. Praca dotycząca metody STEAM symulacji procesu metalowego PBF, Additive Manufacturing, 2026. https://www.sciencedirect.com/science/article/pii/S2214860426000163
18. Praca w czasopiśmie Additive Manufacturing cytująca wyniki Denlingera i in. https://www.sciencedirect.com/science/article/abs/pii/S2214860420311040
19. CORDIS, projekt PADICTON (nr 864819), sprawozdanie. https://cordis.europa.eu/project/id/864819/reporting/fr

---

## 15. Podsumowanie

| Etap | Commit | Problem | Zmiana | Weryfikacja (maks. $\lvert\Delta T\rvert$) | Efekt (pierwsze 1000 s przypadku głównego, o ile nie zaznaczono inaczej) |
|---|---|---|---|---|---|
| 0 | – | Gęste macierze: ok. 48,6 PB dla całej siatki (szacunek) | Stan wyjściowy; poprawka utraty ostatniej warstwy | – | Niewykonalne dla przypadku głównego |
| 1 | `c50be5b` | Rozmiar układu, macierze rzadkie z natury | Solver rzadki, leniwa aktywacja, przyrostowa agregacja, eliminacja węzłów stołu, CG z prekondycjonerem Jacobiego; korekta reguły konwekcji | 1,7 · 10⁻¹³ K vs solver gęsty; 7 · 10⁻⁸ K CG vs bezpośredni | 155 s, 0,95 GB |
| 2 | `a056a8a` / `81fe5f8` | Pomijanie łuków G2/G3 | Podział łuków na odcinki liniowe | Testy jednostkowe; identyczny wynik dla przypadku bez łuków | 173 339 → 495 292 ruchów; 154 s |
| 3 | `e82b9be` | Pamięć dla całego wydruku ok. 13–15 GB + 17 GB historii (szacunek) | Układ zredukowany, `LinearOperator`, tablice `int32`, wektoryzacja, historia strumieniowana na dysk | 6 · 10⁻¹⁴ K bezpośredni; 1,3 · 10⁻⁹ K CG | 141 s, 0,58 GB; cały wydruk 6–7 GB RAM (szacunek) |
| 4 | `fd80212` | Koszt CG na CPU dla dużych układów | CG na GPU (CuPy) powyżej 100 tys. niewiadomych, zwalnianie puli pamięci po każdym kroku | 3,3 · 10⁻¹³ K GPU vs CPU | 139,8 s → 80,7 s; krok 1,79 mln niewiadomych 3,16 s → 0,32 s; cały wydruk 30–40 h → 7–9 h (szacunek) |
| 5 | `2d12394` | 5495 kroków ruchów jałowych | Łączenie ruchów jałowych z sąsiednimi krokami | Zmiana modelu: średnio 0,21 K, 99. percentyl 5,8 K, maks. 46,6 K w $t$ = 1000 s | 752 → 686 kroków, 83,7 s → 73,6 s; cały wydruk 17 880 → 9 606 kroków; ok. 4–5 h (szacunek) |
| 6 | `2eca64b` | Pełne przesyłanie macierzy w każdym kroku, prawa strona i agregacja na CPU | Macierze na GPU między krokami, przesyłanie przyrostów, prawa strona na GPU, warunkowe tworzenie $\mathbf{A}$ | 2,3 · 10⁻¹³ K vs etap 5 | 73,6 s → 62,9 s; krok 4,80 mln węzłów ok. 1,89 s → 0,92 s; cały wydruk zmierzony: 2 h 15 min (szacunek 2–2,5 h) |
| 7 | `b7798a3` | Wizualizacja na CPU (matplotlib): ok. 21 s na klatkę, 12,7 s na obrót (klatka $t$ = 5000 s, 1,82 mln ścian) | Renderowanie VTK/PyVista na GPU, interpolacja temperatur na GPU, przebudowa geometrii tylko przy nowych elementach, szybsze wyszukiwanie ścian | Testy jednostkowe 8/8; kontrola wizualna; wartości temperatur bez zmian | Klatka ok. 21 s → 1,4–1,7 s; obrót 12,7 s → 0,06 s; wyszukiwanie ścian 2,48 s → 0,41 s |
| 8 | `6e25782` | Faktoryzacja w każdym kroku dla układów do 20 000 niewiadomych: ok. 2–2,5 s na krok (klepsydra) | Próg solvera bezpośredniego 20 000 → 1000 niewiadomych, powyżej CG | 1,4 · 10⁻⁶ K CG vs bezpośredni; 1,5 · 10⁻⁵ K dla całej symulacji `test_box` | Klepsydra: układ 16 648 niewiadomych 2,479 s → 0,019 s; `test_box` 0,7 s → 0,3 s; wpływ na pełny wydruk niezmierzony |
