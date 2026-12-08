#!/bin/sh
# Main protocol: grid.jsonl, 11 runs of 1-9 s each on one laptop CPU core (floors 0, 0.1, 0.3 in four settings); losses must match the stored values.
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl --threads 1
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
