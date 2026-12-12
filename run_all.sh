#!/usr/bin/env bash
# Full reproduction of the surrogate experiments (about 55 min on one CPU core). Everything is resumable.
set -e
python scripts/make_reported_tables.py && python scripts/verify_reported_tables.py
python experiments.py main                 # Tables 4-7, 9 (5 datasets x 5 seeds x 7 methods)
python experiments.py seq                  # Table 8 / Fig. 8 (T=10 sequential requests, ToFU)
python experiments.py sens_alpha           # Table 10 (alpha)
python experiments.py sens_seq --seeds 42 137 271   # Table 10 (gamma, lambda; 3 seeds)
python experiments.py scal                 # Table 11
python experiments.py noniid               # Table 12
python experiments.py lzkv --datasets ToFU VisDrone # LZKV completeness / soundness
python experiments.py tables               # Tables incl. Table 13 significance, Theorems 1-2
