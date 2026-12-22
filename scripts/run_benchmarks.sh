#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT_DIR}/build/matmul_bench"
OUT_DIR="${ROOT_DIR}/results"
OUT_CSV="${OUT_DIR}/benchmark.csv"

QUICK_MODE=0
if [[ "${1:-}" == "--quick" ]]; then
    QUICK_MODE=1
fi

if [[ ! -x "${BIN}" ]]; then
    echo "Binary not found at ${BIN}. Building first..."
    make -C "${ROOT_DIR}" build
fi

mkdir -p "${OUT_DIR}"

if [[ "${QUICK_MODE}" -eq 1 ]]; then
    echo "=== Running QUICK benchmark suite (approx. 20-30s) ==="
    SCALING_N=512
    TILE_N=512
    AFFINITY_N=512
    SIZE_LIST=(128 256 512 1024)
    TRIALS=3
    WARMUP=1
    POOL_TRIALS=10
    COOLDOWN=0
else
    echo "=== Running FULL benchmark suite for OS Report ==="
    SCALING_N=1024
    TILE_N=1024
    AFFINITY_N=1024
    SIZE_LIST=(128 256 512 1024 2048)
    TRIALS=5
    WARMUP=1
    POOL_TRIALS=15
    COOLDOWN=1
fi

# Write header with experiment tag column
HEADER="$("${BIN}" --algo seq_ikj --size 16 --warmup 0 --trials 1 --csv-header | head -n 1)"
echo "experiment,${HEADER}" > "${OUT_CSV}"

run_case() {
    local exp="$1"
    local algo="$2"
    local size="$3"
    local threads="$4"
    local block="$5"
    local affinity="$6"
    local trials="$7"

    printf "  [%-13s] %-21s N=%-4s T=%-2s B=%-3s aff=%-8s ... " \
        "${exp}" "${algo}" "${size}" "${threads}" "${block}" "${affinity}"

    local row
    row="$("${BIN}" \
        --algo "${algo}" \
        --size "${size}" \
        --threads "${threads}" \
        --block "${block}" \
        --affinity "${affinity}" \
        --warmup "${WARMUP}" \
        --trials "${trials}" \
        --csv)"

    echo "${exp},${row}" >> "${OUT_CSV}"

    local med gflops
    med="$(echo "${row}" | awk -F',' '{print $7}')"
    gflops="$(echo "${row}" | awk -F',' '{print $12}')"
    printf "%8.2f ms | %6.2f GFLOPS\n" "${med}" "${gflops}"

    if [[ "${COOLDOWN}" -gt 0 && "${size}" -ge 1024 ]]; then
        sleep 0.5
    fi
}

echo ""
echo "[1/5] Experiment: Thread Scaling (N=${SCALING_N}, T=1..32)"
for algo in pthread_naive pthread_ikj pthread_tiled pthread_pool pthread_false_sharing; do
    for t in 1 2 4 6 8 16 32; do
        # False sharing with 16/32 threads on N=1024 is deliberately slow; cap trials for speed
        local_trials="${TRIALS}"
        if [[ "${algo}" == "pthread_false_sharing" && "${SCALING_N}" -ge 1024 ]]; then
            local_trials=2
        fi
        run_case "scaling" "${algo}" "${SCALING_N}" "${t}" 32 "physical" "${local_trials}"
    done
done

echo ""
echo "[2/5] Experiment: Matrix Size Scaling (T=4)"
for n in "${SIZE_LIST[@]}"; do
    for algo in seq_naive seq_ikj seq_tiled pthread_ikj pthread_tiled pthread_pool; do
        # Skip naive sequential at N=2048 to keep total runtime reasonable (~2+ min otherwise)
        if [[ "${algo}" == "seq_naive" && "${n}" -ge 2048 ]]; then
            continue
        fi
        t=4
        if [[ "${algo}" == seq_* ]]; then
            t=1
        fi
        run_case "matrix_size" "${algo}" "${n}" "${t}" 32 "physical" "${TRIALS}"
    done
done

echo ""
echo "[3/5] Experiment: Cache Tile Size Sensitivity (N=${TILE_N}, T=4)"
for b in 8 16 32 64 128 256; do
    run_case "tile_size" "pthread_tiled" "${TILE_N}" 4 "${b}" "physical" "${TRIALS}"
done

echo ""
echo "[4/5] Experiment: CPU Affinity Policy (N=${AFFINITY_N}, none vs physical vs packed SMT)"
for aff in none physical packed; do
    for t in 2 4 6 8; do
        run_case "affinity" "pthread_tiled" "${AFFINITY_N}" "${t}" 32 "${aff}" "${TRIALS}"
    done
done

echo ""
echo "[5/5] Experiment: Thread Pool vs Spawn-per-Run Overhead (T=4)"
for n in 64 128 256 512; do
    run_case "pool_overhead" "pthread_tiled" "${n}" 4 32 "physical" "${POOL_TRIALS}"
    run_case "pool_overhead" "pthread_pool"  "${n}" 4 32 "physical" "${POOL_TRIALS}"
done

echo ""
echo "Benchmark complete! Saved to: ${OUT_CSV}"
echo "Generate charts with: python3 scripts/plot_results.py"
