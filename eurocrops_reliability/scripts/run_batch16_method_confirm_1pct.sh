#!/usr/bin/env bash
set -u

PROJECT="${PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PACKED="${PACKED:-/path/to/packed_lv_ee_common}"
SOURCE_SPLIT="${SOURCE_SPLIT:-/path/to/latvia/region_split.json}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-/path/to/latvia/source_best.pt}"
TARGET_SPLIT_ROOT="${TARGET_SPLIT_ROOT:-/path/to/budgeted_spatial_folds}"
RUN_ROOT="${RUN_ROOT:-$PROJECT/runs/batch16-method-confirm-1pct-v1}"

read -r -a gpus <<< "${GPUS:-6 7}"

tasks=()
for method in inverse-sqrt-random ce-prototype; do
    for fold in EE001 EE00A; do
        for seed in 1 2; do
            tasks+=("$method:$fold:$seed")
        done
    done
done

mkdir -p "$RUN_ROOT/logs"

run_task() {
    local gpu=$1
    local task=$2
    local method fold seed stem output log rc status
    local -a method_args
    IFS=: read -r method fold seed <<< "$task"
    stem="spatial-${fold}-r001-seed${seed}"
    output="$RUN_ROOT/$method/$stem"
    log="$RUN_ROOT/logs/${method}-${stem}.log"
    rc="$RUN_ROOT/logs/${method}-${stem}.rc"

    if [[ -e "$output" || -e "$log" || -e "$rc" ]]; then
        echo "[COLLISION] gpu=$gpu method=$method fold=$fold seed=$seed"
        return 90
    fi

    case "$method" in
        inverse-sqrt-random)
            method_args=(--target-loss inverse_sqrt --target-head-init random)
            ;;
        ce-prototype)
            method_args=(--target-loss cross_entropy --target-head-init prototype)
            ;;
        *)
            echo "[INVALID-METHOD] $method"
            return 91
            ;;
    esac

    mkdir -p "$RUN_ROOT/$method"
    echo "[START] gpu=$gpu method=$method fold=$fold seed=$seed batch_size=16"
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
        --batch-size 16 \
        --target-epochs 300 \
        --target-min-epochs 150 \
        --target-patience 50 \
        "${method_args[@]}" > "$log" 2>&1; then
        printf '0\n' > "$rc"
        echo "[DONE] gpu=$gpu method=$method fold=$fold seed=$seed"
    else
        status=$?
        printf '%s\n' "$status" > "$rc"
        echo "[FAILED] gpu=$gpu method=$method fold=$fold seed=$seed rc=$status"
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
