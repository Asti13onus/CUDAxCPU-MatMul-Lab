import sys
import csv
import subprocess
from datetime import datetime

N = int(sys.argv[1])
outfile = f"results/matmul_{N}.csv"

# parse output from run_sweep.sh appended logs
with open(f"results/bench_{N}.txt") as f:
    data = f.read().strip().split("\n")

rows = []
for line in data:
    if "ms" in line:
        parts = line.split()
        kernel = parts[0]
        time_ms = float(parts[-2])
        rows.append([N, kernel, time_ms])

with open(outfile, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["N", "kernel", "time_ms", "timestamp"])
    for r in rows:
        r.append(datetime.now().isoformat())
        w.writerow(r)

print("Wrote", outfile)
