#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-d128
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_d128_gqa.c -o /tmp/d128 -lm
OMP_NUM_THREADS=2 /tmp/d128; echo "exit=$?"
