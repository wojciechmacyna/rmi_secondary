#!/usr/bin/env bash
set -euo pipefail

# Katalog główny repozytorium (tam, gdzie leży ten skrypt)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

HOST_RAW="$(hostname -s 2>/dev/null || hostname)"
HOST_TAG="$(printf '%s' "$HOST_RAW" | tr -cd 'A-Za-z0-9._-')"
HOST_TAG="${HOST_TAG:-unknown_host}"

BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build_${HOST_TAG}}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/ablation_results/${HOST_TAG}}"
LOG_DIR="$OUT_DIR/logs"

detect_jobs() {
    if command -v nproc >/dev/null 2>&1; then
        nproc
    elif command -v getconf >/dev/null 2>&1; then
        getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4
    else
        echo 4
    fi
}

JOBS="${JOBS:-$(detect_jobs)}"
SKIP_PLOTS="${SKIP_PLOTS:-0}"   # 1 => dodaje -DRMI_SKIP_PLOTS (używane w sequence_insert_comparison)
SKIP_HEAVY="${SKIP_HEAVY:-0}"   # 1 => pomija sequence_insert_experiment (20M -> 45M kluczy)

if [[ "$SKIP_PLOTS" != "0" && "$SKIP_PLOTS" != "1" ]]; then
    echo "BŁĄD: SKIP_PLOTS musi mieć wartość 0 lub 1 (otrzymano: '$SKIP_PLOTS')." >&2
    exit 1
fi
if [[ "$SKIP_HEAVY" != "0" && "$SKIP_HEAVY" != "1" ]]; then
    echo "BŁĄD: SKIP_HEAVY musi mieć wartość 0 lub 1 (otrzymano: '$SKIP_HEAVY')." >&2
    exit 1
fi

canonical_dir() {
    (cd "$1" 2>/dev/null && pwd -P) || printf '%s\n' "${1%/}"
}

# Zwraca katalog główny LibTorcha (ten, pod którym jest share/cmake/Torch/TorchConfig.cmake),
# a w nietypowym układzie katalog zawierający Torch/TorchConfig.cmake.
normalize_libtorch_dir() {
    local raw="${1%/}"
    [[ -n "$raw" ]] || return 1

    if [[ -f "$raw/share/cmake/Torch/TorchConfig.cmake" ]]; then
        canonical_dir "$raw"
        return 0
    fi
    if [[ -f "$raw/Torch/TorchConfig.cmake" ]]; then
        local root="${raw%/share/cmake}"
        if [[ "$root" != "$raw" && -f "$root/share/cmake/Torch/TorchConfig.cmake" ]]; then
            canonical_dir "$root"
            return 0
        fi
        canonical_dir "$raw"
        return 0
    fi
    return 1
}

probe_python_torch() {
    local py_bin="$1"
    local prefix
    command -v "$py_bin" >/dev/null 2>&1 || return 1
    prefix="$("$py_bin" -c 'import torch; print(torch.utils.cmake_prefix_path)' 2>/dev/null || true)"
    [[ -n "$prefix" ]] || return 1
    normalize_libtorch_dir "$prefix"
}

LIBTORCH_SOURCE=""
DETECTED_TORCH=""

if [[ -n "${LIBTORCH_DIR:-}" ]]; then
    if ! DETECTED_TORCH="$(normalize_libtorch_dir "$LIBTORCH_DIR")"; then
        echo "BŁĄD: podany LIBTORCH_DIR='$LIBTORCH_DIR' nie zawiera TorchConfig.cmake." >&2
        exit 1
    fi
    LIBTORCH_SOURCE="env (LIBTORCH_DIR)"
else
    for candidate in "/opt/libtorch" "$HOME/opt/libtorch"; do
        if DETECTED_TORCH="$(normalize_libtorch_dir "$candidate")"; then
            LIBTORCH_SOURCE="standalone ($candidate)"
            break
        fi
    done

    if [[ -z "$DETECTED_TORCH" ]]; then
        for py_bin in python python3; do
            if DETECTED_TORCH="$(probe_python_torch "$py_bin")"; then
                LIBTORCH_SOURCE="python ($py_bin)"
                echo "UWAGA: nie znaleziono samodzielnego LibTorcha; używam paczki torch z $py_bin: $DETECTED_TORCH" >&2
                break
            fi
        done
    fi
fi

if [[ -z "$DETECTED_TORCH" ]]; then
    echo "BŁĄD: nie udało się wykryć LibTorcha (sprawdzono /opt/libtorch, \$HOME/opt/libtorch, python/python3)." >&2
    echo "Ustaw zmienną LIBTORCH_DIR=/sciezka/do/libtorch i uruchom ponownie." >&2
    exit 1
fi

LIBTORCH_DIR="$DETECTED_TORCH"

# Uzupełnienie LD_LIBRARY_PATH, aby binarki zawsze znalazły libtorch*.so (nawet bez RPATH)
TORCH_LIB_DIRS=""
for lib_sub in "$LIBTORCH_DIR/lib" "$LIBTORCH_DIR/lib64"; do
    if [[ -d "$lib_sub" ]]; then
        lib_sub_canon="$(canonical_dir "$lib_sub")"
        export LD_LIBRARY_PATH="${lib_sub_canon}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        TORCH_LIB_DIRS="${TORCH_LIB_DIRS:+$TORCH_LIB_DIRS:}$lib_sub_canon"
    fi
done

# Jawne flagi C++ (gwarantują bezpieczne przełączanie SKIP_PLOTS=0 <-> 1 bez śmieci w CMakeCache.txt)
BASE_CXX_FLAGS="${CXXFLAGS:-}"
if [[ "$SKIP_PLOTS" == "1" ]]; then
    TARGET_CXX_FLAGS="${BASE_CXX_FLAGS:+$BASE_CXX_FLAGS }-DRMI_SKIP_PLOTS"
else
    TARGET_CXX_FLAGS="$BASE_CXX_FLAGS"
fi

mkdir -p "$OUT_DIR" "$LOG_DIR"

ENV_FILE="$OUT_DIR/environment.txt"
SUMMARY_FILE="$OUT_DIR/summary.tsv"

# 1. Zapis specyfikacji sprzętu i środowiska
{
    echo "=== Timestamp ==="
    date --iso-8601=seconds 2>/dev/null || date -u +"%Y-%m-%dT%H:%M:%SZ"
    echo
    echo "=== Host / Kernel / OS ==="
    echo "HOST_TAG: $HOST_TAG"
    hostname
    uname -a
    [[ -f /etc/os-release ]] && grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release || true
    echo
    echo "=== CPU & Cache ==="
    if command -v lscpu >/dev/null 2>&1; then
        lscpu | grep -iE "Architecture|Model name|Nazwa modelu|CPU\(s\):|Thread|Core|Socket|MHz|L[123] cache|Cache L[123]:|L[123]:" || lscpu
    else
        echo "lscpu niedostępny (rdzenie/wątki: $JOBS)"
    fi
    if [[ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
        echo "CPU governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    fi
    echo
    echo "=== Memory ==="
    if command -v free >/dev/null 2>&1; then
        free -h
    else
        echo "free niedostępny"
    fi
    echo
    echo "=== Toolchain & Config ==="
    command -v g++ >/dev/null 2>&1 && g++ --version | head -n 1 || echo "g++: niedostępny"
    command -v cmake >/dev/null 2>&1 && cmake --version | head -n 1 || echo "cmake: niedostępny"
    command -v gnuplot >/dev/null 2>&1 && gnuplot --version || echo "gnuplot: niedostępny"
    command -v perf >/dev/null 2>&1 && perf --version || echo "perf: niedostępny"
    echo "LibTorch: $LIBTORCH_DIR (source: $LIBTORCH_SOURCE)"
    echo "Torch lib dirs: ${TORCH_LIB_DIRS:-<nie znaleziono>}"
    echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-<empty>}"
    echo "BUILD_DIR: $BUILD_DIR"
    echo "OUT_DIR: $OUT_DIR"
    echo "CMAKE_CXX_FLAGS: ${TARGET_CXX_FLAGS:-<empty>}"
    echo "Jobs: $JOBS | SKIP_PLOTS=$SKIP_PLOTS | SKIP_HEAVY=$SKIP_HEAVY"
    echo
    echo "=== Repo State ==="
    if git -C "$ROOT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        echo "Commit: $(git -C "$ROOT_DIR" rev-parse --short HEAD)"
        git -C "$ROOT_DIR" status --short || true
    else
        echo "Brak repozytorium git"
    fi
    echo
    echo "=== RMI Compile Hints ==="
    echo "RMI_ABLATION_LEAF_COUNT (env): ${RMI_ABLATION_LEAF_COUNT:-<unset>}"
    grep -rn "RMI_ABLATION_LEAF_COUNT" "$ROOT_DIR/src" "$ROOT_DIR/apps" "$ROOT_DIR/include" "$ROOT_DIR/CMakeLists.txt" 2>/dev/null | head -n 20 || true
} > "$ENV_FILE"

echo "Zapisano specyfikację środowiska: $ENV_FILE"
echo "Host: $HOST_TAG | LibTorch: $LIBTORCH_DIR ($LIBTORCH_SOURCE)"
echo "BUILD_DIR=$BUILD_DIR | OUT_DIR=$OUT_DIR | SKIP_PLOTS=$SKIP_PLOTS | SKIP_HEAVY=$SKIP_HEAVY"

# 2. Sprawdzenie zgodności istniejącego CMakeCache.txt z wykrytym LibTorchem
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    cached_torch_dir="$(grep -E '^Torch_DIR:PATH=' "$BUILD_DIR/CMakeCache.txt" | head -n 1 | cut -d= -f2- || true)"
    if [[ -n "$cached_torch_dir" ]]; then
        cached_torch_canon="$(canonical_dir "$cached_torch_dir")"
        if [[ "$cached_torch_canon" != "$LIBTORCH_DIR" && "$cached_torch_canon" != "$LIBTORCH_DIR"/* ]]; then
            echo "Wykryto inny Torch_DIR w cache ($cached_torch_canon) -> czyszczę $BUILD_DIR/CMakeCache.txt"
            rm -f "$BUILD_DIR/CMakeCache.txt"
        fi
    fi
fi

# 3. Konfiguracja CMake (Release)
CMAKE_ARGS=(
    -S "$ROOT_DIR"
    -B "$BUILD_DIR"
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_PREFIX_PATH="$LIBTORCH_DIR"
    -DCMAKE_CXX_FLAGS="$TARGET_CXX_FLAGS"
)

echo "=== Konfiguracja CMake ==="
cmake "${CMAKE_ARGS[@]}" | tee "$LOG_DIR/cmake_configure.log"

# Pobranie listy dostępnych targetów (obsługuje Makefiles i Ninja)
AVAILABLE_TARGETS="$(
    cmake --build "$BUILD_DIR" --target help 2>/dev/null \
        | sed -E 's/^\.\.\.[[:space:]]+//; s/:.*$//; s/[[:space:]]+$//' \
        | sed 's#^.*/##' \
        | sort -u
)"

resolve_target() {
    local candidates_csv="$1"
    local cand
    IFS=',' read -r -a cands <<< "$candidates_csv"
    for cand in "${cands[@]}"; do
        if grep -Fxq "$cand" <<< "$AVAILABLE_TARGETS"; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

find_binary() {
    local target="$1"
    local candidate
    for candidate in "$BUILD_DIR/apps/$target" "$BUILD_DIR/$target"; do
        if [[ -x "$candidate" && ! -d "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    find "$BUILD_DIR" -maxdepth 4 -type f -perm -u+x -name "$target" 2>/dev/null | head -n 1
}

# Format wpisu: "etykieta|lista_csv|kandydaci_targetów_cmake|czy_ciężki(0/1)"
EXPERIMENTS=(
    "insert_experiment|insert_experiment_results.csv|insert_experiment,insert_experiments|0"
    "search_experiments|search_experiments_results.csv,search_experiments_leaves.csv|search_experiments,search_experiment|0"
    "build_experiments|build_experiments_results.csv|build_experiments,build_experiment|0"
    "mutation_experiments|mutation_experiments_results.csv|mutation_experiments,mutation_experiment|0"
    "retrain_strategy|retrain_strategy_results.csv|retrain_strategy_experiment,retrain_strategy_experiments,retrain_strategy,retrain_experiments,retrain_experiment|0"
    "workload_experiment|workload_results.csv|workload_experiment,workload_experiments|0"
    "sequence_insert_comparison|sequence_insert_results.csv|sequence_insert_comparison|0"
    "sequence_insert_experiment|sequence_insert_experiment_results.csv|sequence_insert_experiment,sequence_insert_experiments,sequence_insert|1"
)

printf "experiment\ttarget\tstatus\texit_code\telapsed_s\tcsv_files\n" > "$SUMMARY_FILE"

OVERALL_OK=1
UNMATCHED=0

for entry in "${EXPERIMENTS[@]}"; do
    IFS='|' read -r label expected_csvs candidates is_heavy <<< "$entry"

    if [[ "$is_heavy" == "1" && "$SKIP_HEAVY" == "1" ]]; then
        echo -e "\n=== [$label] POMINIĘTO (SKIP_HEAVY=1) ==="
        printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$label" "-" "SKIPPED" "-" "0" "-" >> "$SUMMARY_FILE"
        continue
    fi

    if ! target="$(resolve_target "$candidates")"; then
        echo -e "\n=== [$label] NIE ZNALEZIONO TARGETU (szukano: $candidates) ===" >&2
        printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$label" "-" "TARGET_NOT_FOUND" "-" "0" "-" >> "$SUMMARY_FILE"
        UNMATCHED=1
        OVERALL_OK=0
        continue
    fi

    echo -e "\n=== [$label] Budowanie targetu: $target ==="
    build_log="$LOG_DIR/${label}_build.log"
    set +e
    cmake --build "$BUILD_DIR" --target "$target" -j"$JOBS" 2>&1 | tee "$build_log"
    build_rc="${PIPESTATUS[0]}"
    set -e

    if [[ "$build_rc" -ne 0 ]]; then
        echo "[$label] BŁĄD KOMPILACJI (exit=$build_rc). Log: $build_log" >&2
        printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$label" "$target" "BUILD_FAIL" "$build_rc" "0" "-" >> "$SUMMARY_FILE"
        OVERALL_OK=0
        continue
    fi

    bin="$(find_binary "$target")"
    if [[ -z "$bin" || ! -x "$bin" ]]; then
        echo "[$label] NIE ZNALEZIONO BINARKI po buildzie targetu $target" >&2
        printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$label" "$target" "BIN_NOT_FOUND" "-" "0" "-" >> "$SUMMARY_FILE"
        OVERALL_OK=0
        continue
    fi

    echo "=== [$label] Uruchamianie: $bin (cwd=$OUT_DIR) ==="
    run_log="$LOG_DIR/${label}_run.log"
    start_ts="$(date +%s)"
    set +e
    (cd "$OUT_DIR" && "$bin") 2>&1 | tee "$run_log"
    run_rc="${PIPESTATUS[0]}"
    set -e
    elapsed="$(( $(date +%s) - start_ts ))"

    # Weryfikacja utworzonych plików CSV niezależnie od kodu wyjścia (np. po błędzie matplot)
    csv_status=()
    csv_ok=1
    IFS=',' read -r -a csvs <<< "$expected_csvs"
    for csv_name in "${csvs[@]}"; do
        if [[ -s "$OUT_DIR/$csv_name" ]]; then
            lines="$(wc -l < "$OUT_DIR/$csv_name" | tr -d ' ')"
            csv_status+=("${csv_name}:${lines}L")
        else
            csv_status+=("${csv_name}:MISSING")
            csv_ok=0
        fi
    done
    csv_summary="$(IFS=';'; echo "${csv_status[*]}")"

    if [[ "$run_rc" -eq 0 && "$csv_ok" -eq 1 ]]; then
        status="OK"
    elif [[ "$run_rc" -ne 0 && "$csv_ok" -eq 1 ]]; then
        status="RUN_FAIL_WITH_CSV"
        OVERALL_OK=0
    else
        status="FAIL"
        OVERALL_OK=0
    fi

    echo "[$label] Zakończono: status=$status exit=$run_rc czas=${elapsed}s CSV=[$csv_summary]"
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$label" "$target" "$status" "$run_rc" "$elapsed" "$csv_summary" >> "$SUMMARY_FILE"
done

echo -e "\n=== Podsumowanie ($OUT_DIR) ==="
if command -v column >/dev/null 2>&1; then
    column -t -s $'\t' "$SUMMARY_FILE"
else
    cat "$SUMMARY_FILE"
fi

if [[ "$UNMATCHED" -eq 1 ]]; then
    echo -e "\nDostępne targety CMake (dopisz właściwą nazwę w tablicy EXPERIMENTS):"
    echo "$AVAILABLE_TARGETS" | tr '\n' ' '
    echo
fi

echo -e "\nWygenerowane pliki CSV w $OUT_DIR:"
ls -lh "$OUT_DIR"/*.csv 2>/dev/null || echo "(brak)"

[[ "$OVERALL_OK" -eq 1 ]]