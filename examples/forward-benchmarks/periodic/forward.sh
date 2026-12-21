#!/usr/bin/env bash
set -euo pipefail
case_dir=$(cd "$(dirname "$0")" && pwd)
"${CXX:-c++}" -std=c++17 -fsyntax-only -I"$case_dir/../../../preprocess/include" \
    "$case_dir/config_user.cpp"
if [[ ${1:-} == --check ]]; then exit 0; fi
echo "Periodic boundaries, plane-wave initial fields and prescribed time steps are unsupported." >&2
exit 2
