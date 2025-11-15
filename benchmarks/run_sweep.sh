#!/bin/bash
# Sweep matrix sizes and log results

mkdir -p results

for N in 256 512 768 1024 1536 2048
do
    echo "Running size $N"
    ./matmul $N >> results/bench_${N}.txt
    python3 sweep.py $N
done
