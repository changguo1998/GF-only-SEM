#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
export PYTHONPATH="$PWD" PATH="$PWD/bin:$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 GF_SOURCE_DEPTH_M=100 GF_BIN_DIR="$PWD/bin"
root=$PWD
mkdir -p tmp
for name in "$@"; do
    if [[ "$name" == interface ]]; then
        python results/elastic/interface.py
        continue
    fi
    script=full.py
    if [[ "$name" == strata-* ]]; then script=case.py; fi
    work=$(mktemp -d "$root/tmp/$name.XXXXXXXX")
    echo "$work"
    cd "$work"
    mkdir -p log wavefields/z
    python "$root/results/elastic/$script" prepare "$name"
    gf_solver_elastic_cuda --direction z
    python "$root/results/elastic/$script" extract "$name"
    cd "$root"
    rm -r -- "$work"
done
