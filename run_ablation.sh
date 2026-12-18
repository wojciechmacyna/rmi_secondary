#!/usr/bin/env bash
set -euo pipefail

mkdir -p ablation_results
cp sequence_insert_results_move_only.csv ablation_results/00_base.csv

restore_flags() {
    cmake -B build -DCMAKE_CXX_FLAGS="" >/dev/null 2>&1 || true
    echo "Przywrócono CMAKE_CXX_FLAGS=''"
}
trap restore_flags EXIT

run_case() {
    local tag="$1"
    local extra="$2"
    echo "=== [$(date +%H:%M:%S)] ${tag}: ${extra} ==="
    cmake -B build -DCMAKE_CXX_FLAGS="${extra}" >/dev/null
    cmake --build build --target sequence_insert_comparison -j"$(nproc)"
    ./build/apps/sequence_insert_comparison >/dev/null
    cp sequence_insert_results.csv "ablation_results/${tag}.csv"
    grep -E "^Uniform,RMI,(0|5)," "ablation_results/${tag}.csv" || true
}

NO_SCHED="-DRMI_DISABLE_SCHEDULER -DRMI_SKIP_PLOTS"
NO_LOCK="${NO_SCHED} -DRMI_DISABLE_SEARCH_LOCK"
NO_HEAT="-DRMI_DISABLE_SEARCH_HEAT"
NO_EMA="-DRMI_DISABLE_SEARCH_EMA"
NO_SYNC="${NO_LOCK} ${NO_HEAT} ${NO_EMA}"

run_case "01_nosched"                 "${NO_SCHED}"
run_case "02_nosched_no_lock"         "${NO_LOCK}"
run_case "03_nosched_no_lock_no_heat" "${NO_LOCK} ${NO_HEAT}"
run_case "04_nosched_no_sync_L100"    "${NO_SYNC}"
run_case "05_nosched_no_sync_L1000"   "${NO_SYNC} -DRMI_ABLATION_LEAF_COUNT=1000"
run_case "06_nosched_no_sync_L10000"  "${NO_SYNC} -DRMI_ABLATION_LEAF_COUNT=10000"
run_case "07_nosched_no_sync_1k_10k"  "${NO_SYNC} -DRMI_ABLATION_LAYER1=1000 -DRMI_ABLATION_LEAF_COUNT=10000"

echo "=== [$(date +%H:%M:%S)] Gotowe ==="
