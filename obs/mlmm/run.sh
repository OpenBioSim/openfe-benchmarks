#!/usr/bin/env bash
# Usage: ./run.sh <edge dir> <config> [leg ...]
#   RUNTIME="100 ps" OUT=smoke ./run.sh obs_output/jacs_set/bace/rbfe/CAT-13o~CAT-13f ani2x free
# EXTRA passes more options to somd2, e.g. EXTRA="--timestep 2fs".
# Runs three replicates of each leg (default: bound and free) with obs/mlmm/<config>.yaml,
# writing to ${OUT:-mlmm_output}/<edge>/<config>/<leg>/rep<n>.

set -euo pipefail

edge=$(realpath "$1")
config="$(dirname "$(realpath "$0")")/$2.yaml"
shift 2
if (( $# )); then legs=("$@"); else legs=(bound free); fi

OUT="${OUT:-mlmm_output}"
REPS="${REPS:-3}"
runtime=()
[[ -n "${RUNTIME:-}" ]] && runtime=(--runtime "${RUNTIME}")

export SIRE_SHARED_CUDA_CONTEXT=1

for leg in "${legs[@]}"; do
    for rep in $(seq 1 "${REPS}"); do
        out="${OUT}/$(basename "${edge}")/$(basename "${config}" .yaml)/${leg}/rep${rep}"
        mkdir -p "${out}"
        restart=--overwrite
        [[ -e "${out}/repex_state.pkl" ]] && restart=--restart
        echo "=== ${out} ==="
        somd2 "${edge}/${leg}_lambda_0.bss" --perturbed-system "${edge}/${leg}_lambda_1.bss" \
            --config "${config}" --output-directory "${out}" "${runtime[@]}" ${EXTRA:-} ${restart} \
            2>&1 | tee -a "${out}.log"
    done
done
