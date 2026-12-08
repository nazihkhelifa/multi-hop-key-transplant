#!/bin/bash
# Run the four donor -> recipient pairs one after another (each uses all THREADS cores).
# Expects ../data/facts.json and ../data/keys_{qwen05,smol360,qwen15}.npz from extract.py.
set -e
cd "$(dirname "$0")"
export HF_HOME=${HF_HOME:-$PWD/../models} THREADS=${THREADS:-4}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
PY=${PY:-../venv/bin/python}
for pair in "qwen05 smol360" "smol360 qwen05" "qwen15 qwen05" "qwen15 smol360"; do
  set -- $pair
  $PY -u swap.py $1 $2 ../results/${1}_to_${2}.json > ../results/${1}_to_${2}.log 2>&1
done
