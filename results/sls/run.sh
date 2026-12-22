#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
root=$PWD
export GF_BIN_DIR="$root/bin" PATH="$root/bin:$root/.venv/bin:$PATH" PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
mkdir -p tmp/sls
for name in "$@"; do
    case "$name" in
        shear) direction=y ;;
        bulk|joint|bulk_wide|joint_wide) direction=x ;;
        halfspace|layer|loh3) direction=z ;;
        *) exit 2 ;;
    esac
    work=$(mktemp -d "$root/tmp/sls/$name.XXXXXXXX")
    cd "$work"
    mkdir -p log "wavefields/$direction"
    python "$root/results/sls/case.py" prepare "$name"
    gf_solver_viscoelastic_cuda --direction "$direction"
    python "$root/results/sls/case.py" extract "$name"
    cd "$root"
    rm -r -- "$work"
done
