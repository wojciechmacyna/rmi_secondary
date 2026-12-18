# Praca lnżynierska — indeks wyuczony

Projekt zawiera implementację indeksu RMI (Recursive Model Index), programy
eksperymentalne oraz testy.

## Wymagania

- CMake 3.15 lub nowszy
- Git i połączenie z internetem podczas pierwszej konfiguracji (CMake pobiera
  biblioteki TLX, Matplot++ i GoogleTest)
- kompilator C++ obsługujący C++23
- LibTorch, dystrybucja PyTorch dla C++
- biblioteki: dlib, Armadillo, cereal, ensmallen i mlpack
- Gnuplot, wymagany przez Matplot++ do renderowania wykresów i zapisu plików
  PNG

## Instalacja i kompilacja w Ubuntu

Zainstaluj wymagane pakiety systemowe:

```bash
sudo apt update
sudo apt install -y build-essential cmake git clang libdlib-dev \
  libarmadillo-dev libcereal-dev libensmallen-dev libmlpack-dev gnuplot
```

Po instalacji można sprawdzić Gnuplot poleceniem:

```bash
gnuplot --version
```

Pobierz i rozpakuj LibTorch odpowiedni dla swojego systemu, architektury
i kompilatora ze [strony PyTorch](https://pytorch.org/). Następnie, w katalogu
głównym repozytorium, skonfiguruj i zbuduj projekt. Zastąp przykładową ścieżkę
katalogiem, w którym rozpakowano LibTorch:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/libtorch"
cmake --build build --config Release
```

Konfiguracja CMake szuka również LibTorch w `/opt/libtorch`. Alternatywnie
można użyć presetu `linux-clang-release`, który buduje wersję Release
kompilatorem Clang i zakłada, że LibTorch znajduje się w `/opt/libtorch`:

```bash
cmake --preset linux-clang-release
cmake --build --preset linux-clang-release
```

## Uruchamianie programów eksperymentalnych

Polecenia poniżej zakładają, że kompilacja zakończyła się powodzeniem i są
uruchamiane z katalogu głównego repozytorium. Programy znajdują się w
`build/apps/`.

### `search_experiments`

```bash
./build/apps/search_experiments
```

Podstawowy eksperyment wydajności RMI. Buduje indeks dla 20 milionów kluczy
o rozkładzie jednostajnym, normalnym i lognormalnym, a następnie wykonuje po
100 000 losowych wyszukiwań dla każdego rozkładu. Program mierzy czas budowy,
średni czas pojedynczego zapytania, liczbę znalezionych kluczy i maksymalny błąd
położenia dla każdego liścia.

Po zakończeniu zapisuje `search_experiments_build_time.png` oraz
`search_experiments_lookup_time.png` w bieżącym katalogu. Rozmiar danych i listę
rozkładów można zmienić na początku
[`apps/search_experiments/search_experiments.cpp`](apps/search_experiments/search_experiments.cpp).

### `build_times`

```bash
./build/apps/build_times
```

Dla rozkładów jednostajnego, normalnego i lognormalnego oraz zbiorów od 10 000
do 10 000 000 unikalnych kluczy porównuje RMI, drzewo B+ TLX i
`std::multimap`. Każda konfiguracja jest wykonywana dziesięć razy po 100 000
losowych zapytań. Wyniki są uśredniane i zawierają czas budowy oraz średni czas
wyszukiwania.

Zapisuje osobne wykresy czasu budowy i wyszukiwania dla każdego rozkładu
(`build_experiments_build_time_<rozkład>.png` oraz
`build_experiments_search_time_<rozkład>.png`). Rozmiary danych, liczba powtórzeń
i liczba zapytań są zdefiniowane na początku
[`apps/builds_experiments/build_times.cpp`](apps/builds_experiments/build_times.cpp).

### `workload_experiment`

```bash
./build/apps/workload_experiment
```

Eksperyment budowy i wyszukiwania dla dwóch milionów nieposortowanych kluczy
z rozkładów jednostajnego, normalnego, lognormalnego i Zipfa. Oddzielnie mierzy
czas sortowania, czas treningu i całkowity czas budowy, a następnie wykonuje
milion wyszukiwań.

Raportuje także ważony średni błąd przewidywanej pozycji liścia i globalny
maksymalny błąd liścia. Zapisuje do bieżącego katalogu wykresy całkowitego czasu
budowy, średniego czasu zapytań i błędu przewidywania:
`workload_build_time.png`, `workload_query_time.png` oraz
`workload_prediction_error.png`. Parametry obciążenia znajdują się na początku
[`apps/workload_experiment.cpp`](apps/workload_experiment.cpp).

### `mutation_experiment`

```bash
./build/apps/mutation_experiment
```

Testuje podstawowe operacje mutujące RMI po początkowej budowie. Eksperyment
tworzy indeks z dwóch milionów kluczy, następnie wstawia, aktualizuje pozycję
oraz usuwa po milionie rekordów dla każdego rozkładu. Jest uruchamiany dla
rozkładów jednostajnego, normalnego, lognormalnego i wykładniczego.

Dla każdej operacji wypisuje czas modyfikacji i średni czas wyszukiwania.
Weryfikuje również, że wstawione i zaktualizowane klucze są dostępne, a usunięte
klucze nie są już zwracane. Konfigurację można zmienić na początku
[`apps/search_experiments/mutation_experiment.cpp`](apps/search_experiments/mutation_experiment.cpp).

### `retrain_experiment`

```bash
./build/apps/retrain_experiment
```

Porównuje dwa podejścia do utrzymania RMI podczas zmian danych: buforowanie
samych operacji oraz buforowanie z przebudową (retrain) w tle. Obciążenie składa
się z bazowego zbioru dwóch milionów kluczy i pięciu rund, z których każda
dodaje, aktualizuje i usuwa po 200 000 rekordów. Eksperyment działa dla danych
normalnych i Zipfa i wykonuje po 500 000 zapytań na etap.

Program mierzy czas wstawiania, aktualizacji i usuwania oraz czas wyszukiwania
po każdej rundzie. Zapisuje dwa wykresy dla każdego rozkładu:
`<rozklad>_retrain_query_time.png` i `<rozklad>_retrain_costs.png`.
Parametry obciążenia i liczby rund znajdują się na początku
[`apps/retrain_experiment.cpp`](apps/retrain_experiment.cpp).

### `sequence_insert_experiment`

```bash
./build/apps/sequence_insert_experiment
```

Buduje indeks dla 20 milionów kluczy, a następnie wykonuje pięć kolejnych rund
wstawiania po pięć milionów kluczy. Po treningu początkowym i po każdej rundzie
mierzy średni czas wstawienia pojedynczego klucza, średni czas wyszukiwania i
liczbę poprawnie znalezionych kluczy.

Kod benchmarku obsługuje rozkłady jednostajny, normalny, lognormalny i
wykładniczy. Domyślnie włączone są rundy dla rozkładów lognormalnego i
wykładniczego; pozostałe rozkłady można włączyć w funkcji `main` w
[`apps/search_experiments/sequence_insert_experiment.cpp`](apps/search_experiments/sequence_insert_experiment.cpp).

### `sequence_insert_comparison`

```bash
./build/apps/sequence_insert_comparison
```

Wykonuje takie samo sekwencyjne obciążenie w RMI, drzewie B+ TLX i
`std::multimap`. Indeks początkowy ma dwa miliony kluczy, po czym następuje pięć
rund wstawiania po 500 000 kluczy. Eksperyment porównuje początkowy czas
budowy, średni czas wstawienia pojedynczego klucza i średni czas wyszukiwania
przy dwóch milionach losowych zapytań na etap.

Domyślnie wykonywany jest dla rozkładów jednostajnego, normalnego i
lognormalnego i zapisuje wykresy porównania wyszukiwania oraz wstawiania dla
każdego rozkładu, np. `Normal_search_comparison.png` i
`Normal_insert_comparison.png`. Konfigurację można zmienić w
[`apps/search_experiments/sequence_insert_comparison.cpp`](apps/search_experiments/sequence_insert_comparison.cpp).

### `rmi_structure_experiment`

```bash
./build/apps/rmi_structure_experiment
```

Automatycznie porównuje konfiguracje RMI o dwóch lub trzech warstwach,
uwzględniając liczbę liści, rodzinę modeli i jej parametry oraz rozkład danych.
Liczba warstw obejmuje liście: 2 oznacza korzeń i liście, a 3 — korzeń, warstwę
środkową i liście. Testowane są regresja liniowa, drzewa decyzyjne, splajny
liniowe i sześcienne oraz sieci neuronowe.

Domyślnie używany jest zbiór 100 000 kluczy, 100 000 zapytań i trzy powtórzenia
dla rozkładów jednostajnego, normalnego, lognormalnego i wykładniczego. Wyniki
zawierają średni czas budowy, średni czas wyszukiwania i liczbę poprawnych
zapytań. Ponieważ eksperyment sprawdza wiele kombinacji struktur i modeli, może
działać długo.

Wyniki są zapisywane do `rmi_structure_results.csv` w bieżącym katalogu.
Można podać inną ścieżkę jako pierwszy argument:

```bash
./build/apps/rmi_structure_experiment wyniki/struktury.csv
```

Parametry `rmi_structure_experiment`, m.in. liczbę kluczy, zapytań i powtórzeń,
testowane struktury, rodziny modeli, ich parametry, rozkłady oraz domyślną
ścieżkę CSV, można zmienić w
[`apps/structure_experiments/rmi_structure_config.hpp`](apps/structure_experiments/rmi_structure_config.hpp).

### `insert_tests`

```bash
./build/apps/insert_tests
```

Mały test integracyjny operacji dynamicznych RMI. Buduje indeks z 10 000 kluczy,
następnie sprawdza widoczność 1000 buforowanych wstawień przed opróżnieniem
bufora, aktualizuje 500 pozycji i usuwa 500 kluczy. Na końcu czeka na schedulera
i ponownie weryfikuje stan wszystkich kluczy po opróżnieniu bufora.

Program wypisuje czas wstawiania i czas oczekiwania na schedulera oraz kończy
się kodem błędu, jeśli operacja lub weryfikacja nie powiedzie się.

## Testy

Uruchom testy GoogleTest po skonfigurowaniu i zbudowaniu projektu:

```bash
ctest --test-dir build --output-on-failure
```

## Domyślna konfiguracja RMI używana przez eksperymenty

Domyślną konfigurację RMI dla benchmarków opartych na `make_rmi()` zmienisz
w jednym miejscu: w funkcji
`experiments::make_rmi(bool use_scheduler, bool use_monotonic_models)` w
[`apps/experiments_config/experiment_config.cpp`](apps/experiments_config/experiment_config.cpp).
W tej funkcji ustawiasz:

- rozmiary warstw: `{1, 100}` (korzeń i 100 modeli warstwy pośredniej),
- liczbę liści: `100`,
- fabrykę modeli: `LinearRegressionModel` w korzeniu i liściach oraz
  `LinearSplineModel` w warstwie pośredniej,
- typ bufora liści: `BPTreeBuffer`.

Wywołanie `make_rmi()` domyślnie włącza scheduler i wyłącza tryb monotonicznych
modeli. Te opcje można zmienić argumentami tej samej funkcji. Zmiana fabryki
modeli, bufora lub układu drzewa w jej implementacji pozwala dostosować domyślny
indeks używany przez te eksperymenty bez szukania osobnych konfiguracji
w każdym pliku benchmarku.

Nie dotyczy to `rmi_structure_experiment`, który celowo buduje wiele różnych
konfiguracji i ma osobne ustawienia w
[`apps/structure_experiments/rmi_structure_config.hpp`](apps/structure_experiments/rmi_structure_config.hpp).
Domyślnie testuje drzewa dwu- i trójwarstwowe z 64, 256, 512 i 1024 liśćmi oraz
4, 16, 32 i 64 modelami warstwy środkowej. Kombinacje, w których rozmiar
warstwy środkowej jest większy lub równy liczbie liści, są pomijane.

## Budowanie drzewa RMI

`RMITreeBuilder` przygotowuje wskazane warstwy modeli i liście. W
`set_layer_sizes` podaje się liczbę modeli w każdej warstwie wewnętrznej:
pierwsza wartość musi wynosić `1` (model korzenia). `set_leaf_count` ustawia
liczbę liści. Fabryka modeli otrzymuje indeks warstwy zaczynający się od `0`;
indeks `layer_sizes.size()` oznacza modele liści. Fabryki muszą zwracać nowy,
niepusty obiekt dla każdego wywołania. Poniższy przykład tworzy korzeń z
regresją liniową, 16 modeli sieci neuronowej w drugiej warstwie i 64 liście z
regresją liniową:

```cpp
#include "rmi/RMIBuilder.hpp"

RMITree tree = RMITreeBuilder()
    .set_layer_sizes({1, 16})
    .set_leaf_count(64)
    .set_model_factory([](std::size_t layer_idx) -> std::unique_ptr<Model> {
        if (layer_idx == 0) {
            return std::make_unique<LinearRegressionModel>();
        }
        if (layer_idx == 1) {
            return std::make_unique<NNModel>(32, 4, 0.001F, 100);
        }
        return std::make_unique<LinearRegressionModel>(); // modele liści
    })
    .set_buffer_factory([] {
        return std::make_unique<BPTreeBuffer>();
    })
    .build();

tree.train(sorted_keys); // sorted_keys: posortowane klucze typu key_type
```

W powyższym przykładzie indeks `layer_idx` wynosi `0` dla korzenia, `1` dla
drugiej warstwy wewnętrznej i `2` dla liści. Jeśli modele wewnętrzne poza
korzeniem zachowują kolejność kluczy(LinearRegression i LinearSpline), można dodać
`.set_use_monotonic_models(true)` przed `.build()`. W przeciwnym razie należy
pozostawić domyślne `false`, aby drzewo sortowało zbiory treningowe
przydzielone do liści.

### Parametry konstruktorów modeli

- `LinearRegressionModel()` — regresja liniowa; nie przyjmuje parametrów.
- `NNModel(batch_size, num_epochs, learning_rate, num_points)` — sieć
  neuronowa. Parametry określają rozmiar paczki treningowej, liczbę epok,
  współczynnik uczenia i liczbę równomiernie próbkowanych punktów danych
  treningowych. Wartości domyślne to odpowiednio `32`, `4`, `0.001` i `100`.
- `DecisionTreeModel(min_leaf_size, min_gain_split, max_depth)` — drzewo
  decyzyjne. Parametry określają minimalną liczbę próbek w liściu, minimalny
  przyrost jakości wymagany do podziału i maksymalną głębokość. Wartości
  domyślne to `10`, `1e-7` i `5`.
- `RandomForestModel(num_trees, min_samples_per_leaf)` — las losowy. Parametry
  określają liczbę drzew i minimalną liczbę próbek w liściu; domyślnie `10` i
  `1`.
- `LinearSplineModel(num_lines)` — liczba odcinków liniowych (segmentów
  splajnu); domyślnie `100` - wybiera z danych treningowych określoną liczbę punktów.
- `CubicSplineModel(num_splines)` — liczba splajnów sześciennych; domyślnie
  `100` - wybiera z danych treningowych określoną liczbę punktów

Przykładowo, aby skonfigurować liczbę epok sieci neuronowej albo głębokość
drzewa, przekaż parametry w fabryce:

```cpp
return std::make_unique<NNModel>(64, 10, 0.0005F, 128);
// albo:
return std::make_unique<DecisionTreeModel>(20, 1e-6, 8);
```

Pierwsza warstwa wewnętrzna musi zawierać dokładnie jeden model, a każda
warstwa i kolekcja liści muszą być niepuste. Przed wywołaniem `build()` trzeba
ustawić fabryki modeli i buforów. Fabryka estymatorów kosztu jest opcjonalna:
bez niej builder tworzy dla każdego liścia `LinearCostEstimator`. Estymator
można też zmienić dla pojedynczego liścia za pomocą `Leaf::set_estimator`.
