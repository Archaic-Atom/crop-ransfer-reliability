#!/usr/bin/env bash
set -u

PROJECT="${PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PACKED="${PACKED:-/path/to/packed_lv_ee_common}"
SOURCE_SPLIT="${SOURCE_SPLIT:-/path/to/latvia/region_split.json}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-/path/to/latvia/source_best.pt}"
TARGET_SPLIT_ROOT="${TARGET_SPLIT_ROOT:-/path/to/spatial_folds}"
RUN_ROOT="${RUN_ROOT:-$PROJECT/runs/stability-1pct}"

folds=(EE001 EE008 EE00A EE004 EE009)
losses=(cross_entropy inverse_sqrt)
tasks=()

for loss in "${losses[@]}"; do
    for fold in "${folds[@]}"; do
        for seed in 0 1 2; do
            if [[ "$fold" == EE001 && "$seed" == 0 ]]; then
                continue
            fi
            tasks+=("${loss}:${fold}:${seed}")
        done
    done
done

mkdir -p "$RUN_ROOT/cross-entropy" "$RUN_ROOT/inverse-sqrt" "$RUN_ROOT/logs"

run_queue() {
    local gpu=$1
    local index=$gpu
    local loss fold seed label stem output log rc

    while (( index < ${#tasks[@]} )); do
        IFS=: read -r loss fold seed <<< "${tasks[$index]}"
        label=${loss//_/-}
        stem="spatial-${fold}-r001-seed${seed}"
        output="$RUN_ROOT/$label/$stem"
        log="$RUN_ROOT/logs/${label}-${stem}.log"
        rc="$RUN_ROOT/logs/${label}-${stem}.rc"

        if [[ -e "$output" || -e "$log" || -e "$rc" ]]; then
            echo "[COLLISION] gpu=$gpu loss=$loss fold=$fold seed=$seed"
            return 90
        fi

        echo "[START] gpu=$gpu loss=$loss fold=$fold seed=$seed"
        if env \
            CUDA_VISIBLE_DEVICES="$gpu" \
            PYTHONUNBUFFERED=1 \
            PYTHONDONTWRITEBYTECODE=1 \
            PYTHONPATH="$PROJECT/src" \
            python -m eurocrops_reliability.train \
            --packed-root "$PACKED" \
            --source-split "$SOURCE_SPLIT" \
            --target-split "$TARGET_SPLIT_ROOT/fold-${fold}/ratio-0.01.json" \
            --output-dir "$output" \
            --device cuda:0 \
            --seed "$seed" \
            --source-checkpoint "$SOURCE_CHECKPOINT" \
            --target-loss "$loss" > "$log" 2>&1; then
            printf '0\n' > "$rc"
            echo "[DONE] gpu=$gpu loss=$loss fold=$fold seed=$seed"
        else
            status=$?
            printf '%s\n' "$status" > "$rc"
            echo "[FAILED] gpu=$gpu loss=$loss fold=$fold seed=$seed rc=$status"
            return "$status"
        fi

        index=$((index + 8))
    done
}

queue_pids=()
for gpu in 0 1 2 3 4 5 6 7; do
    run_queue "$gpu" &
    queue_pids+=("$!")
done

batch_status=0
for queue_pid in "${queue_pids[@]}"; do
    if ! wait "$queue_pid"; then
        batch_status=1
    fi
done

printf '%s\n' "$batch_status" > "$RUN_ROOT/batch.rc"
echo "[BATCH-DONE] status=$batch_status"
exit "$batch_status"
