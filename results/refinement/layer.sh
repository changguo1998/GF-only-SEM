#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
export PYTHONPATH="$PWD" PATH="$PWD/bin:$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 GF_SOURCE_DEPTH_M=100
root=$PWD
mkdir -p tmp/refine
for layers in 1 2 4; do
    work=$(mktemp -d "$root/tmp/refine/layer$layers.XXXXXXXX")
    echo "$work"
    cd "$work"
    mkdir -p log wavefields/z
    python "$root/results/refinement/layer.py" prepare "$layers"
    gf_solver_elastic_cuda --direction z
    python "$root/results/refinement/layer.py" extract "$layers"
    cd "$root"
    rm -r -- "$work"
done
python results/refinement/layer.py
