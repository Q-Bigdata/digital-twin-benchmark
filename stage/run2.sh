#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export SRC="${SRC:-$PWD}"
test -f "$SRC/out_surr/surrogate_M1.pt" || { echo "Run the full baseline benchmark first."; exit 3; }
for variant in M1pre M2preE3 M2preE4; do
    for seed in 0 1 2; do python bench2.py out_revision surr "$variant" "$seed"; done
done
for regime in T1 T2 T3; do python bench2.py out_revision masked "$regime"; done
python bench2.py out_revision fid
python bench2.py out_revision design
python bench2.py out_revision calib T1
python bench2.py out_revision calib T2
for regime in T1 T2 T3; do python bench2.py out_revision eval "$regime"; done
