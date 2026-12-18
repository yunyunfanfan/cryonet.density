#!/bin/sh
set -eu
if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <input.pdb|input.cif> <resolution> <out_dir> [--checkpoint FILE] [--seed N]" >&2
    exit 1
fi

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
input=$1
resolution=$2
out_dir=$3
shift 3
exec python "$root/main.py" "$input" "$resolution" --output-dir "$out_dir" "$@"
