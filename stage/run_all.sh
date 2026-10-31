#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
python bench.py out_surr --surrogates-only
for regime in T1 T2 T3 CV0 CV1 CV2 CV3 CV4 LOMO_Equal LOMO_Mixed LOMO_Prop LOMO_Interp LOMO_M1 LOMO_M2; do
    python bench.py "out_${regime}" --regime "$regime" --surrdir out_surr
done
