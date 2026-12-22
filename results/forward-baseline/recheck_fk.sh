#!/usr/bin/env bash
# Run from the repository root with the layer PyFK and project environments installed.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=results/forward-baseline
mkdir -p tmp/fk
for name in loh3 loh1 layer layer-shallow-source layered-50x50x25 layer-surface-source-cpp; do
    export name
    work=tmp/fk/$name
    mkdir "$work"
    count=6
    case "$name" in
        loh*) count=3 ;;
        layered-*) count=5 ;;
    esac
    {
        for ((i=0; i<count; i++)); do
            echo final "$i"
            echo coarse "$i"
            echo cutoff "$i"
            if [[ $name == loh3 ]]; then echo unaligned "$i"; fi
            if [[ $name == layer-surface-source-cpp ]]; then echo depth "$i"; fi
        done
    } | xargs -n2 -P 12 bash -c "FK_VARIANT=\$1 examples/layer/.venv/bin/python -B results/forward-baseline/surface.py \$name \$2 > tmp/fk/\$name/\$1-\$2.log" _
    cat "$work"/final-*.log > "$base/$name/reference.log"
    .venv/bin/python -B "$base/fk_check.py" "$name"
    rm -r -- "$work"
done
.venv/bin/python -B "$base/loh3_response.py"
.venv/bin/python -B "$base/verify.py"
