#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

usage() {
    cat <<USAGE
Usage: $0 BASELINE CANDIDATE QUERY_LIST REF_LIST THREADS [SAMPLE_SIZE]
Run from the directory where relative assembly or sketch paths resolve.
Each list is capped at SAMPLE_SIZE evenly spaced entries (default 256).
Runs each binary once with output piped through pigz -c.
Requires pigz and GNU time (default /usr/bin/time, override with GNU_TIME).
USAGE
}

fail() { printf '%s\n' "$*" >&2; exit 1; }

if [[ $# == 1 && $1 == --help ]]; then
    usage
    exit 0
fi
if (( $# < 5 || $# > 6 )); then
    usage >&2
    exit 2
fi

baseline=$1
candidate=$2
query_list=$3
ref_list=$4
threads=$5
sample_size=${6-256}
gnu_time=${GNU_TIME:-/usr/bin/time}
[[ $threads =~ ^[1-9][0-9]*$ ]] || fail 'THREADS must be a positive integer.'
[[ $sample_size =~ ^[1-9][0-9]*$ ]] || fail 'SAMPLE_SIZE must be a positive integer.'
for executable in "$baseline" "$candidate" "$gnu_time" pigz; do
    command -v -- "$executable" >/dev/null || fail "Executable unavailable: $executable"
done
for list in "$query_list" "$ref_list"; do
    [[ -f $list && -r $list ]] || fail "Expected a readable list file: $list"
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/skani-dist-bench.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

sample_list() {
    local input=$1 output=$2 total
    total=$(awk 'END {print NR}' < "$input")
    (( total > 0 )) || fail "Empty list: $input"
    awk -v total="$total" -v limit="$sample_size" '
        BEGIN {
            count = (limit < total ? limit : total)
            next_row = (count == 1 ? int((total + 1) / 2) : 1)
        }
        NR == next_row {
            print $0
            if (++selected == count) exit
            next_row = 1 + int(selected * (total - 1) / (count - 1))
        }
    ' < "$input" > "$output"
}

run_one() {
    local label=$1 binary=$2 pipeline_wall dist_wall peak_rss
    if ! "$gnu_time" -f '%e' -o "$scratch/$label.pipeline.time" \
        bash -o pipefail -c '
            "$1" -f "%e %M" -o "$2.dist.time" \
                "$3" dist -t "$4" -s 0.01 --min-af 0 --ql "$5" --rl "$6" \
                2> "$2.log" | pigz -c > "$2.tsv.gz"
        ' bash "$gnu_time" "$scratch/$label" "$binary" "$threads" \
        "$scratch/query.list" "$scratch/ref.list"; then
        [[ ! -f $scratch/$label.log ]] || cat -- "$scratch/$label.log" >&2
        fail "$label skani/pigz pipeline failed."
    fi
    read -r pipeline_wall < "$scratch/$label.pipeline.time"
    read -r dist_wall peak_rss < "$scratch/$label.dist.time"
    printf '%s\t%s\t%s\t%s\n' "$label" "$pipeline_wall" "$dist_wall" "$peak_rss"
}

sort_result() {
    local label=$1
    # Keep the header in place and sort whole rows, retaining duplicate rows.
    pigz -dc -- "$scratch/$label.tsv.gz" | {
        IFS= read -r header && [[ -n $header ]] || fail "$label returned no TSV header."
        printf '%s\n' "$header"
        sort -T "$scratch"
    } > "$scratch/$label.sorted.tsv" || fail "Could not check $label output."
}

sample_list "$query_list" "$scratch/query.list"
sample_list "$ref_list" "$scratch/ref.list"
printf 'Sampled %s queries and %s references. skani uses %s threads.\n' \
    "$(awk 'END {print NR}' "$scratch/query.list")" \
    "$(awk 'END {print NR}' "$scratch/ref.list")" "$threads"
printf 'build\tpipeline_wall_s\tdist_wall_s\tdist_peak_rss_kib\n'
run_one baseline "$baseline"
run_one candidate "$candidate"

sort_result baseline
sort_result candidate
if ! cmp -s -- "$scratch/baseline.sorted.tsv" "$scratch/candidate.sorted.tsv"; then
    diff -u -- "$scratch/baseline.sorted.tsv" "$scratch/candidate.sorted.tsv" |
        sed -n '1,40p' >&2 || true
    fail 'Baseline and candidate TSV differ.'
fi
printf 'The headers and all %s data rows matched.\n' \
    "$(awk 'END {print NR - 1}' "$scratch/baseline.sorted.tsv")"
