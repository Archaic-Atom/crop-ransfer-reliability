#!/usr/bin/env bash
set -u

PROJECT="${PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PACKED="${PACKED:-/path/to/packed_lv_ee_common}"
SOURCE_SPLIT="${SOURCE_SPLIT:-/path/to/latvia/region_split.json}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-/path/to/latvia/source_best.pt}"
TARGET_SPLIT="${TARGET_SPLIT:-/path/to/budgeted_spatial_folds/fold-EE001/ratio-0.01.json}"
RUN_ROOT="${RUN_ROOT:-$PROJECT/runs/dirpa-weak-screen-1pct-v1}"

read -r -a gpus <<< "${GPUS:-6 7}"

tasks=(
    "0.5:0.5:a05:t05"
    "0.5:1.0:a05:t1"
    "1.0:0.5:a1:t05"
    "1.0:1.0:a1:t1"
    "3.0:0.5:a3:t05"
    "3.0:1.0:a3:t1"
)

mkdir -p "$RUN_ROOT/logs"

run_task() {
    local gpu=$1
    local task=$2
    local alpha tau alpha_label tau_label label stem output log rc status
    IFS=: read -r alpha tau alpha_label tau_label <<< "$task"
    label="ce-dirpa-${alpha_label}-${tau_label}"
    stem="spatial-EE001-r001-seed1"
    output="$RUN_ROOT/$label/$stem"
    log="$RUN_ROOT/logs/${label}-${stem}.log"
    rc="$RUN_ROOT/logs/${label}-${stem}.rc"

    if [[ -e "$output" || -e "$log" || -e "$rc" ]]; then
        echo "[COLLISION] gpu=$gpu alpha=$alpha tau=$tau"
        return 90
    fi

    mkdir -p "$RUN_ROOT/$label"
    echo "[START] gpu=$gpu alpha=$alpha tau=$tau batch_size=16"
    if env \
        CUDA_VISIBLE_DEVICES="$gpu" \
        PYTHONUNBUFFERED=1 \
        PYTHONDONTWRITEBYTECODE=1 \
        PYTHONPATH="$PROJECT/src" \
        python -m eurocrops_reliability.train \
        --packed-root "$PACKED" \
        --source-split "$SOURCE_SPLIT" \
        --target-split "$TARGET_SPLIT" \
        --output-dir "$output" \
        --device cuda:0 \
        --seed 1 \
        --source-checkpoint "$SOURCE_CHECKPOINT" \
        --target-loss cross_entropy \
        --dirpa-alpha "$alpha" \
        --dirpa-tau "$tau" \
        --batch-size 16 \
        --target-epochs 300 \
        --target-min-epochs 150 \
        --target-patience 50 > "$log" 2>&1; then
        printf '0\n' > "$rc"
        echo "[DONE] gpu=$gpu alpha=$alpha tau=$tau"
    else
        status=$?
        printf '%s\n' "$status" > "$rc"
        echo "[FAILED] gpu=$gpu alpha=$alpha tau=$tau rc=$status"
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

if (( batch_status == 0 )); then
    if ! PYTHONPATH="$PROJECT/src" python \
        "$PROJECT/scripts/select_dirpa_by_validation.py" \
        --root "$RUN_ROOT" \
        --output "$RUN_ROOT/validation_selection.json" \
        --expected-runs 6; then
        batch_status=1
    fi
fi

printf '%s\n' "$batch_status" > "$RUN_ROOT/batch.rc"
echo "[BATCH-DONE] status=$batch_status"
exit "$batch_status"
