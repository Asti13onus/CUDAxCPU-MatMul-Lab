import subprocess
import re
import csv
import os
import sys

# --- Configuration ---
EXECUTABLE = "./matmul"
OUTPUT_FILE = "matmul_benchmark_results.csv"

# Sweep parameters
N_VALUES = [512, 1024, 2048, 4096, 8192]
TILE_VALUES = [8, 16, 32]
REPEATS = 5

# Regular expression to extract performance metrics from a single output line.
# Captures: 1.Time Value, 2.Time Unit (s or ms), 3.GFLOPS Value, 4.Max Error Value
METRICS_RE = re.compile(
    r'.*:\s*(\d+\.?\d*)\s*(s|ms).*GFLOPS\s*=\s*(\d+\.?\d*).*max_err\s*=\s*([\d\.eE+-]+)'
)

def parse_and_log(N, tile, kernel_name, line, writer):
    """Parses a single benchmark line and writes the data to the CSV writer."""
    match = METRICS_RE.search(line)
    if match:
        time_value, time_unit, gflops, max_err = match.groups()
        
        # Log: N,Tile,Kernel,Time,Unit,GFLOPS,Max_Error
        writer.writerow({
            'N': N,
            'Tile': tile,
            'Kernel': kernel_name,
            'Time': time_value,
            'Unit': time_unit,
            'GFLOPS': gflops,
            'Max_Error': max_err
        })
        return True
    return False

def run_sweep():
    """Runs the full benchmark sweep and logs results."""
    if not os.path.exists(EXECUTABLE):
        print(f"Error: Executable '{EXECUTABLE}' not found. Please build the project.")
        sys.exit(1)

    print(f"Starting matrix multiplication benchmark sweep. Results will be saved to {OUTPUT_FILE}")

    # Open CSV file for writing
    with open(OUTPUT_FILE, 'w', newline='') as csvfile:
        fieldnames = ['N', 'Tile', 'Kernel', 'Time', 'Unit', 'GFLOPS', 'Max_Error']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        # Flag to track if CPU results for the current N have been logged
        logged_cpu_for_n = set()

        for N in N_VALUES:
            print(f"\n--- Running N={N} ---")
            
            for TILE in TILE_VALUES:
                print(f"  Running N={N}, Tile={TILE}...")

                try:
                    # Execute the C++ program
                    command = [EXECUTABLE, "--size", str(N), "--tile", str(TILE), "--repeats", str(REPEATS)]
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        check=True
                    )
                    output = result.stdout
                except subprocess.CalledProcessError as e:
                    print(f"Error running benchmark for N={N}, Tile={TILE}: {e.stderr}")
                    continue
                except FileNotFoundError:
                    # This should be caught by the initial check, but good practice to handle.
                    print(f"Error: Executable '{EXECUTABLE}' not found.")
                    sys.exit(1)

                # Split output into lines for easy processing
                lines = output.splitlines()
                
                # --- CPU Benchmarks (Log only once per N, using any TILE run) ---
                if N not in logged_cpu_for_n:
                    
                    # 1. CPU Reference (Naive or Blocked)
                    if N <= 1024:
                        ref_line = next((line for line in lines if "CPU Naive (Ref)" in line), None)
                        if ref_line:
                            print(f"    Logging CPU Naive (Ref) for N={N}...")
                            parse_and_log(N, "NA", "CPU Naive (Ref)", ref_line, writer)
                    else:
                        ref_line = next((line for line in lines if "CPU Blocked (Ref)" in line), None)
                        if ref_line:
                            print(f"    Skipping CPU Naive reference (N > 1024). Logging CPU Blocked (Ref) for N={N}...")
                            parse_and_log(N, "NA", "CPU Blocked (Ref)", ref_line, writer)

                    # 2. CPU Blocked Benchmark
                    blocked_line = next((line for line in lines if "CPU Blocked " in line and "Ref" not in line), None)
                    if blocked_line:
                        print(f"    Logging CPU Blocked for N={N}...")
                        parse_and_log(N, "NA", "CPU Blocked", blocked_line, writer)
                    
                    # 3. CPU OpenMP Benchmark
                    omp_line = next((line for line in lines if "CPU OpenMP" in line), None)
                    if omp_line:
                        print(f"    Logging CPU OpenMP for N={N}...")
                        parse_and_log(N, "NA", "CPU OpenMP", omp_line, writer)

                    logged_cpu_for_n.add(N)
                
                # --- GPU Benchmarks (Log for every TILE size) ---
                
                # 4. GPU Naive
                naive_line = next((line for line in lines if "GPU Naive" in line), None)
                if naive_line:
                    parse_and_log(N, TILE, "GPU Naive", naive_line, writer)
                
                # 5. GPU Warp Shuffle
                shuffle_line = next((line for line in lines if "GPU Warp Shuf" in line), None)
                if shuffle_line:
                    parse_and_log(N, TILE, "GPU Warp Shuf", shuffle_line, writer)
                
                # 6. GPU Tiled Transposed
                tiled_line = next((line for line in lines if "GPU Tiled Tr" in line), None)
                if tiled_line:
                    parse_and_log(N, TILE, "GPU Tiled Tr", tiled_line, writer)

    print("\n--- Sweep Complete ---")
    print(f"Benchmark data written to {OUTPUT_FILE}")

if __name__ == "__main__":
    run_sweep()
