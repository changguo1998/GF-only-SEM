#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

prepare_source() {
    local name=$1 remote=$2 revision=$3 patch="$PWD/patches/$1.patch"
    if [[ ! -e $name ]]; then
        git init -q "$name"
        git -C "$name" remote add origin "$remote"
    fi
    [[ $(git -C "$name" remote get-url origin) == "$remote" ]]
    if ! git -C "$name" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$name" fetch --depth 1 origin "$revision"
        git -C "$name" checkout -q --detach "$revision"
    fi
    [[ $(git -C "$name" rev-parse HEAD) == "$revision" ]]
    if ! git -C "$name" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$name" apply --check "$patch"
        git -C "$name" apply "$patch"
    fi
    printf "%s %s\n" "$name" "$revision"
}

prepare_source SeisCL https://github.com/gfabieno/SeisCL.git 3a52b6869c0042b225173504949dea8e4674472e
prepare_source PyFK https://github.com/ziyixi/pyfk.git c7b24274e270d4f2207b5d0b15cd8796f377e152
