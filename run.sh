#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-d128
gcc -O3 -march=native -ffp-contract=off -fopenmp -c xp_d128_gqa.c -o /tmp/xp_d128_gqa.o
gcc -O3 -mavx512f -mavx512bw -mavx512vnni -c xp512_d128.c -o /tmp/xp512_d128.o
gcc -fopenmp /tmp/xp_d128_gqa.o /tmp/xp512_d128.o -o /tmp/d128 -lm
OMP_NUM_THREADS=2 /tmp/d128; echo "exit=$?"
