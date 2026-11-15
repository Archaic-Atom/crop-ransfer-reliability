#!/usr/bin/env bash
set -u

PROJECT="${PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PACKED="${PACKED:-/path/to/packed_lv_ee_common}"
SOURCE_SPLIT="${SOURCE_SPLIT:-/path/to/latvia/region_split.json}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-/path/to/latvia/source_best.pt}"
TARGET_SPLIT_ROOT="${TARGET_SPLIT_ROOT:-/path/to/budgeted_spatial_folds}"
RUN_ROOT="${RUN_ROOT:-$PROJECT/runs/dirpa-ce-pilot-1pct-v1}"

# Reference low-shot Estonia setting reported by Reuss et al. (2026).
DIRPA_ALPHA=0.5
DIRPA_TAU=5.0
read -r -a gpus <<< "${GPUS:-6 7}"

tasks=(
    "EE001:1"
    "EE001:2"
    "EE00A:1"
    "EE00A:2"
)

mkdir -p "$RUN_ROOT/logs"

run_task() {
    local gpu=$1
    local task=$2
    local fold seed stem output log rc status
    IFS=: read -r fold seed <<< "$task"
    stem="spatial-${fold}-r001-seed${seed}"
    output="$RUN_ROOT/ce-dirpa-a05-t5/$stem"
    log="$RUN_ROOT/logs/ce-dirpa-a05-t5-${stem}.log"
    rc="$RUN_ROOT/logs/ce-dirpa-a05-t5-${stem}.rc"

    if [[ -e "$output" || -e "$log" || -e "$rc" ]]; then
        echo "[COLLISION] gpu=$gpu fold=$fold seed=$seed"
        return 90
    fi

    mkdir -p "$RUN_ROOT/ce-dirpa-a05-t5"
    echo "[START] gpu=$gpu fold=$fold seed=$seed alpha=$DIRPA_ALPHA tau=$DIRPA_TAU"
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
        --target-loss cross_entropy \
        --dirpa-alpha "$DIRPA_ALPHA" \
        --dirpa-tau "$DIRPA_TAU" \
        --target-epochs 300 \
        --target-min-epochs 150 \
        --target-patience 50 > "$log" 2>&1; then
        printf '0\n' > "$rc"
        echo "[DONE] gpu=$gpu fold=$fold seed=$seed"
    else
        status=$?
        printf '%s\n' "$status" > "$rc"
        echo "[FAILED] gpu=$gpu fold=$fold seed=$seed rc=$status"
        return "$status"
    fi
}

worker() {
    local worker_index=$1
    local gpu=${gpus[$worker_index]}
    local task_index=$worker_index
    local status=0
    while (( task_index < ${#tasks[@]} )); do
        if ! run_task "$gpu" "${tasks[$task_index]}"; then
            status=1
        fi
        task_index=$((task_index + ${#gpus[@]}))
    done
    return "$status"
}

pids=()
for worker_index in "${!gpus[@]}"; do
    worker "$worker_index" &
    pids+=("$!")
done

batch_status=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        batch_status=1
    fi
done

printf '%s\n' "$batch_status" > "$RUN_ROOT/batch.rc"
echo "[BATCH-DONE] status=$batch_status"
exit "$batch_status"
