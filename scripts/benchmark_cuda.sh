#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

usage() {
    cat <<'USAGE'
Usage:
  benchmark_cuda.sh [--stage chain|lookup|both|tiled|fused] [--stock STOCK] [--cpu-only] CANDIDATE THREADS PIGZ_THREADS OUTPUT dist QUERY_LIST REF_LIST
  benchmark_cuda.sh [--stage chain|lookup|both|tiled|fused] [--stock STOCK] [--cpu-only] CANDIDATE THREADS PIGZ_THREADS OUTPUT triangle INPUT_LIST

CANDIDATE is the CUDA-enabled skani path or command. --stage overrides
SKANI_GPU_STAGE, which defaults to chain. --stock adds an unmodified skani
baseline. Relative sketch paths in the lists are resolved from the working
directory, as in skani. OUTPUT is an existing directory on scratch storage.
--cpu-only skips CUDA and requires --stock.
USAGE
}

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

cpu_only=0
stock=''
stage=${SKANI_GPU_STAGE:-chain}
while (( $# )); do
    case $1 in
        --cpu-only) cpu_only=1; shift ;;
        --stage)
            (( $# > 1 )) || die '--stage requires chain, lookup, both, tiled, or fused.'
            stage=$2
            shift 2
            ;;
        --stock)
            (( $# > 1 )) || die '--stock requires a binary path.'
            stock=$2
            shift 2
            ;;
        --help) usage; exit 0 ;;
        *) break ;;
    esac
done
if (( $# < 6 )); then
    usage >&2
    exit 2
fi

resolve_binary() {
    local path
    path=$(command -v -- "$1") || die "Cannot find binary: $1"
    [[ -f $path && -x $path ]] || die "Not an executable file: $path"
    realpath -- "$path"
}

case $stage in
    chain|lookup|both|tiled|fused) ;;
    *) die "Unknown CUDA stage: $stage" ;;
esac

if [[ -n $stock ]]; then
    stock=$(resolve_binary "$stock")
elif (( cpu_only )); then
    die '--cpu-only requires --stock.'
fi
candidate=$(resolve_binary "$1")
threads=$2
pigz_threads=$3
output=$(realpath -- "$4")
mode=$5
shift 5
[[ $threads =~ ^[1-9][0-9]*$ && $pigz_threads =~ ^[1-9][0-9]*$ ]] || die 'Thread counts must be positive integers.'
[[ -d $output && -w $output ]] || die "Output directory is not writable: $output"
command -v pigz >/dev/null || die 'pigz is required.'
case $mode in
    dist) (( $# == 2 )) || die 'dist requires a query list and a reference list.' ;;
    triangle) (( $# == 1 )) || die 'triangle requires one input list.' ;;
    *) die "Unknown mode: $mode" ;;
esac

run_dir=$(mktemp -d -- "$output/skani-benchmark.XXXXXX")
parity_dir=$(mktemp -d -- "$run_dir/parity.XXXXXX")
trap 'rm -rf -- "$parity_dir"' EXIT
printf 'Benchmark files: %s\n' "$run_dir" >&2

absolute_list() {
    local source=$1 destination=$2
    [[ -r $source && -f $source ]] || die "Cannot read list: $source"
    SKANI_INPUT_CWD=$PWD awk '
        { sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+$/, "") }
        !length { printf "Empty input path at line %d\n", NR > "/dev/stderr"; exit 1 }
        /^\// { print; next }
        { print ENVIRON["SKANI_INPUT_CWD"] "/" $0 }
        END { if (NR == 0) exit 1 }
    ' < "$source" > "$destination"
}

args=("$mode" -t "$threads" -s 0.01 --min-af 0)
if [[ $mode == dist ]]; then
    absolute_list "$1" "$run_dir/query.list"
    absolute_list "$2" "$run_dir/ref.list"
    args+=(--ql "$run_dir/query.list" --rl "$run_dir/ref.list")
    queries=$(wc -l < "$run_dir/query.list")
    refs=$(wc -l < "$run_dir/ref.list")
    nominal_pairs=$((queries * refs))
else
    absolute_list "$1" "$run_dir/input.list"
    args+=(-l "$run_dir/input.list")
    refs=$(wc -l < "$run_dir/input.list")
    nominal_pairs=$((refs * (refs - 1) / 2))
fi
(( nominal_pairs > 0 )) || die 'The input lists must provide at least one comparison.'

report=$run_dir/timings.tsv
timing_fields=(
    run gpu_stage elapsed_seconds nominal_pairs nominal_pairs_per_second
    cuda_lookups cuda_chain_chunks
    cuda_tile_lookup_launches cuda_tile_lookup_multipair_launches
    cuda_tile_lookup_query_keys cuda_tile_lookup_hits cuda_tile_lookup_sketch_arrays
    cuda_tile_chain_launches cuda_tile_chain_multipair_launches
    cuda_fused_launches cuda_fused_multipair_launches cuda_fused_pairs cuda_fused_fallback_pairs
    cuda_fused_bytes_uploaded cuda_fused_bytes_downloaded
)
write_timing_row() {
    local IFS=$'\t'
    printf '%s\n' "$*"
}
write_timing_row "${timing_fields[@]}" > "$report"

read_gpu_counter() {
    local label=$1 log=$2 counter_line
    if ! counter_line=$(grep -E "^skani: CUDA $label: [0-9]+$" "$log"); then
        cat -- "$log" >&2
        die "Missing CUDA counter: $label"
    fi
    printf '%s\n' "${counter_line##* }"
}

run_skani() {
    local label=$1 binary=$2 enable_gpu=$3 elapsed rate lookups=0 chunks=0 gpu_stage=-
    local lookup_launches=0 lookup_multipair=0 query_keys=0 hits=0 sketch_arrays=0
    local chain_launches=0 chain_multipair=0
    local fused_launches=0 fused_multipair=0 fused_pairs=0 fused_fallback=0
    local fused_upload=0 fused_download=0
    local dir=$run_dir/$label
    mkdir -- "$dir"
    printf 'Running %s\n' "$label" >&2
    if ! (
        cd -- "$dir"
        unset SKANI_PROFILE
        TIMEFORMAT='%3R'
        { time SKANI_GPU=$enable_gpu SKANI_GPU_STAGE=$stage "$binary" "${args[@]}" 2>skani.log \
            | pigz -p "$pigz_threads" >result.tsv.gz 2>pigz.log; } 2>elapsed.txt
    ); then
        cat -- "$dir/skani.log" "$dir/pigz.log" >&2
        die "Benchmark run failed: $label"
    fi
    if [[ $label == gpu ]]; then
        gpu_stage=$stage
        lookups=$(read_gpu_counter 'k-mer lookups completed' "$dir/skani.log")
        chunks=$(read_gpu_counter 'chaining chunks completed' "$dir/skani.log")
        if [[ $stage != chain && $lookups == 0 ]]; then
            die "GPU stage $stage completed no CUDA lookups."
        fi
        if [[ $stage != lookup && $chunks == 0 ]]; then
            die "GPU stage $stage completed no CUDA chaining chunks."
        fi
        if [[ ( $stage == chain && $lookups != 0 ) || ( $stage == lookup && $chunks != 0 ) ]]; then
            die "CUDA counters do not match the selected GPU stage: $stage"
        fi
        if [[ $stage == tiled ]]; then
            lookup_launches=$(read_gpu_counter 'tiled lookup launches completed' "$dir/skani.log")
            lookup_multipair=$(read_gpu_counter 'tiled lookup multipair launches completed' "$dir/skani.log")
            query_keys=$(read_gpu_counter 'tiled lookup query keys processed' "$dir/skani.log")
            hits=$(read_gpu_counter 'tiled lookup hits returned' "$dir/skani.log")
            sketch_arrays=$(read_gpu_counter 'tiled lookup sketch arrays uploaded' "$dir/skani.log")
            chain_launches=$(read_gpu_counter 'tiled chaining launches completed' "$dir/skani.log")
            chain_multipair=$(read_gpu_counter 'tiled chaining multipair launches completed' "$dir/skani.log")
            if (( lookup_multipair == 0 || chain_multipair == 0 )); then
                die 'Tiled mode requires a completed multipair launch for both lookup and chaining.'
            fi
            if (( lookup_multipair > lookup_launches || chain_multipair > chain_launches || hits > query_keys
                  || sketch_arrays < lookup_launches || sketch_arrays > 2 * lookups )); then
                die 'Tiled GPU counters are inconsistent.'
            fi
        fi
        if [[ $stage == fused ]]; then
            fused_launches=$(read_gpu_counter 'fused launches completed' "$dir/skani.log")
            fused_multipair=$(read_gpu_counter 'fused multipair launches completed' "$dir/skani.log")
            fused_pairs=$(read_gpu_counter 'fused pairs completed' "$dir/skani.log")
            fused_fallback=$(read_gpu_counter 'fused fallback pairs' "$dir/skani.log")
            fused_upload=$(read_gpu_counter 'fused bytes uploaded' "$dir/skani.log")
            fused_download=$(read_gpu_counter 'fused bytes downloaded' "$dir/skani.log")
            if (( fused_multipair == 0 || fused_pairs < 2 )); then
                die 'Fused mode requires a completed multipair fused dispatch.'
            fi
            if (( fused_multipair > fused_launches || fused_multipair > fused_pairs / 2 || fused_pairs > lookups
                  || fused_pairs + fused_fallback > nominal_pairs || fused_upload == 0 || fused_download == 0 )); then
                die 'Fused GPU counters are inconsistent.'
            fi
        fi
    fi
    read -r elapsed < "$dir/elapsed.txt"
    rate=$(awk -v seconds="$elapsed" -v pairs="$nominal_pairs" 'BEGIN {
        print (seconds > 0) ? sprintf("%.2f", pairs / seconds) : "NA";
    }')
    write_timing_row "$label" "$gpu_stage" "$elapsed" "$nominal_pairs" "$rate" "$lookups" "$chunks" \
        "$lookup_launches" "$lookup_multipair" "$query_keys" "$hits" "$sketch_arrays" "$chain_launches" "$chain_multipair" \
        "$fused_launches" "$fused_multipair" "$fused_pairs" "$fused_fallback" "$fused_upload" "$fused_download" \
        | tee -a "$report"
}

canonicalize() {
    local label=$1 path=$run_dir/$1/result.tsv.gz header
    if [[ $mode == dist ]]; then
        # Preserve the header, then sort every data row including duplicates.
        pigz -dc -p "$pigz_threads" -- "$path" | {
            IFS= read -r header || die "Missing dist header: $label"
            printf '%s\n' "$header"
            sort -S "${SKANI_BENCH_SORT_MEMORY:-1G}" -T "$parity_dir"
        }
    else
        # Matrix row and column positions carry meaning, so compare in order.
        [[ -s $run_dir/$label/skani_matrix.af ]] || die "Missing triangle AF matrix: $label"
        pigz -dc -p "$pigz_threads" -- "$path"
    fi
}

compare_to_cpu() {
    local label=$1
    if [[ $mode == triangle ]]; then
        cmp -- "$run_dir/cpu/skani_matrix.af" "$run_dir/$label/skani_matrix.af" || die "triangle AF matrix differs: cpu vs $label"
    fi
    canonicalize "$label" | cmp -- "$parity_dir/cpu.tsv" - || die "Comparison output differs: cpu vs $label"
    printf 'Output parity passed: cpu vs %s\n' "$label" >&2
}

run_skani cpu "$candidate" 0
if (( ! cpu_only )); then
    run_skani gpu "$candidate" 1
fi
if [[ -n $stock ]]; then
    run_skani stock "$stock" 0
fi

canonicalize cpu > "$parity_dir/cpu.tsv"
[[ -s $parity_dir/cpu.tsv ]] || die 'Missing CPU output.'
if (( ! cpu_only )); then
    compare_to_cpu gpu
fi
if [[ -n $stock ]]; then
    compare_to_cpu stock
fi
printf 'Timing table: %s\n' "$report" >&2
