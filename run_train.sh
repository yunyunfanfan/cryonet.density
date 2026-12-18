#!/bin/sh
set -eu
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <manifest.jsonl> <out_dir> [training options]" >&2
    exit 1
fi

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
manifest=$1
out_dir=$2
shift 2
set -- "$root/train_v2.py" --manifest "$manifest" --output-dir "$out_dir" "$@"
if [ "${NPROC_PER_NODE:-1}" = 1 ]; then
    exec python "$@"
fi
exec torchrun --master_addr=127.0.0.1 --nproc_per_node="$NPROC_PER_NODE" "$@"
