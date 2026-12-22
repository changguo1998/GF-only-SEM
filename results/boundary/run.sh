#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
export PYTHONPATH="$PWD" PATH="$PWD/bin:$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 GF_SOURCE_DEPTH_M=100 GF_BIN_DIR="$PWD/bin"
root=$PWD
mkdir -p tmp/boundary
for name in "$@"; do
    work=$(mktemp -d "$root/tmp/boundary/$name.XXXXXXXX")
    echo "$work"
    cd "$work"
    mkdir -p log wavefields/z
    python "$root/results/boundary/case.py" prepare "$name"
    case "$name" in
        mpi*|*-750-*|*-500-*|*-5-6)
            OMP_NUM_THREADS=1 mpirun --oversubscribe --bind-to none -n 16 gf_solver_elastic_mpi --direction z ;;
        *) gf_solver_elastic_cuda --direction z ;;
    esac
    python "$root/results/boundary/case.py" extract "$name"
    cd "$root"
    rm -r -- "$work"
done
