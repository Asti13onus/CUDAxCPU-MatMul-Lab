#!/bin/bash

# Configuration
EXECUTABLE="./matmul"
OUTPUT_FILE="matmul_benchmark_results.csv"

# Sweep parameters
N_VALUES=(512 1024 2048 4096 8192)
TILE_VALUES=(8 16 32)
REPEATS=5

# --- Setup ---

# Check if the executable exists
if [ ! -x "$EXECUTABLE" ]; then
    echo "Error: Executable '$EXECUTABLE' not found or not executable."
    echo "Please ensure you have built your project and the executable is in the current directory."
    exit 1
fi

# Initialize CSV file with headers
echo "N,Tile,Kernel,Time,Unit,GFLOPS,Max_Error" > "$OUTPUT_FILE"
echo "Starting matrix multiplication benchmark sweep. Results will be saved to $OUTPUT_FILE"

# Function to parse a single line and append to CSV
# Args: N, TILE, KERNEL_NAME, LINE, TIME_UNIT ('s' or 'ms')
parse_and_log() {
    local N=$1
    local TILE=$2
    local KERNEL_NAME=$3
    local LINE=$4
    local UNIT=$5
    
    # Use sed to remove commas and then awk to parse the fields reliably.
    # After stripping commas, fields are: [KernelName] [:] [Time] [Unit] [GFLOPS] [=] [GFLOPS_Value] [max_err] [=] [Max_Error_Value]
    # Time is field 4, GFLOPS_Value is field 7, Max_Error_Value is field 10
    
    # Strip commas and replace "s" or "ms" with a space for cleaner awk parsing
    local STRIPPED_LINE=$(echo "$LINE" | sed 's/,//g' | sed 's/ms/ ms /g' | sed 's/ s / s /g')
    
    local TIME=$(echo "$STRIPPED_LINE" | awk '{print $4}')
    local GFLOPS=$(echo "$STRIPPED_LINE" | awk '{print $7}')
    local MAX_ERR=$(echo "$STRIPPED_LINE" | awk '{print $10}')
    
    # Log: N,Tile,Kernel,Time,Unit,GFLOPS,Max_Error
    echo "$N,$TILE,$KERNEL_NAME,$TIME,$UNIT,$GFLOPS,$MAX_ERR" >> "$OUTPUT_FILE"
}

# --- Main Sweep Loop ---

for N in "${N_VALUES[@]}"; do
    echo -e "\n--- Running N=$N ---"
    
    TILE_LOOP_VALUES=(${TILE_VALUES[@]})
    
    for TILE in "${TILE_LOOP_VALUES[@]}"; do
        
        echo "  Running N=$N, Tile=$TILE..."
        
        # Execute the benchmark and capture the output
        OUTPUT=$("$EXECUTABLE" --size "$N" --tile "$TILE" --repeats "$REPEATS")
        
        # --- CPU Benchmarks (Log only once per N, using the first TILE=8) ---
        if [[ "$TILE" -eq 8 ]]; then
            
            # 1. CPU Reference (Naive or Blocked)
            if [[ "$N" -le 1024 ]]; then
                LINE=$(echo "$OUTPUT" | grep "CPU Naive (Ref)")
                if [[ -n "$LINE" ]]; then
                    parse_and_log "$N" "NA" "CPU Naive (Ref)" "$LINE" "s"
                fi
            else
                LINE=$(echo "$OUTPUT" | grep "CPU Blocked (Ref)")
                if [[ -n "$LINE" ]]; then
                    echo "Skipping CPU Naive reference calculation (N > 1024). Using CPU Blocked instead."
                    parse_and_log "$N" "NA" "CPU Blocked (Ref)" "$LINE" "s"
                fi
            fi

            # 2. CPU Blocked Benchmark
            LINE=$(echo "$OUTPUT" | grep -E "^CPU Blocked\s")
            if [[ -n "$LINE" ]]; then
                parse_and_log "$N" "NA" "CPU Blocked" "$LINE" "s"
            fi
            
            # 3. CPU OpenMP Benchmark
            LINE=$(echo "$OUTPUT" | grep "CPU OpenMP")
            if [[ -n "$LINE" ]]; then
                parse_and_log "$N" "NA" "CPU OpenMP" "$LINE" "s"
            fi
        fi
        
        # --- GPU Benchmarks (Log for every TILE size) ---
        
        # 4. GPU Naive
        LINE=$(echo "$OUTPUT" | grep "GPU Naive")
        if [[ -n "$LINE" ]]; then
            parse_and_log "$N" "$TILE" "GPU Naive" "$LINE" "ms"
        fi
        
        # 5. GPU Warp Shuffle
        LINE=$(echo "$OUTPUT" | grep "GPU Warp Shuf")
        if [[ -n "$LINE" ]]; then
            parse_and_log "$N" "$TILE" "GPU Warp Shuf" "$LINE" "ms"
        fi
        
        # 6. GPU Tiled Transposed
        LINE=$(echo "$OUTPUT" | grep "GPU Tiled Tr")
        if [[ -n "$LINE" ]]; then
            parse_and_log "$N" "$TILE" "GPU Tiled Tr" "$LINE" "ms"
        fi
        
    done
done

echo -e "\n--- Sweep Complete ---"
echo "Benchmark data written to $OUTPUT_FILE"
