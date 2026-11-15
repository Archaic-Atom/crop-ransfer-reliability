#!/usr/bin/env bash
set -uo pipefail

PROJECT="${PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PACKED="${PACKED:-/path/to/packed_lv_ee_common}"
SOURCE_SPLIT="${SOURCE_SPLIT:-/path/to/latvia/region_split.json}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-/path/to/latvia/source_best.pt}"
TARGET_SPLIT_ROOT="${TARGET_SPLIT_ROOT:-/path/to/budgeted_spatial_folds}"
RUN_ROOT="${RUN_ROOT:-$PROJECT/runs/estonia-ce-invsqrt-3budget-5fold-3seed-missing-v1}"

read -r -a gpus <<< "${GPUS:-0 1 2 3 4 5 6 7}"

ratios=(010 005 001)
methods=(ce inverse-sqrt)
folds=(EE001 EE004 EE008 EE009 EE00A)
seeds=(0 1 2)
tasks=()

is_reused_task() {
    local ratio_token=$1
    local fold=$2
    local seed=$3

    # These fold/seed cells already have batch-size-16 CE and inverse-sqrt
    # results in the locked 1%, 5%, and 10% confirmation runs.
    if [[ "$fold" == EE001 || "$fold" == EE00A ]]; then
        if [[ "$seed" == 1 || "$seed" == 2 ]]; then
            return 0
        fi
    fi
    return 1
}

for ratio_token in "${ratios[@]}"; do
    for fold in "${folds[@]}"; do
        for seed in "${seeds[@]}"; do
            if is_reused_task "$ratio_token" "$fold" "$seed"; then
                continue
            fi
            for method in "${methods[@]}"; do
                tasks+=("$method:$ratio_token:$fold:$seed")
            done
        done
    done
done

if (( ${#tasks[@]} != 66 )); then
    echo "[TASK-COUNT-ERROR] expected=66 actual=${#tasks[@]}"
    exit 93
fi

echo "[PLAN] tasks=${#tasks[@]} gpus=${gpus[*]} run_root=$RUN_ROOT"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%s\n' "${tasks[@]}"
    exit 0
fi

mkdir -p "$RUN_ROOT/logs"

run_task() {
    local gpu=$1
    local task=$2
    local method ratio_token ratio_value fold seed stem output log rc status
    local -a method_args
    IFS=: read -r method ratio_token fold seed <<< "$task"

    case "$ratio_token" in
        001) ratio_value=0.01 ;;
        005) ratio_value=0.05 ;;
        010) ratio_value=0.10 ;;
        *)
            echo "[INVALID-RATIO] $ratio_token"
            return 91
            ;;
    esac

    case "$method" in
        ce)
            method_args=(--target-loss cross_entropy --target-head-init random)
            ;;
        inverse-sqrt)
            method_args=(--target-loss inverse_sqrt --target-head-init random)
            ;;
        *)
            echo "[INVALID-METHOD] $method"
            return 92
            ;;
    esac

    stem="spatial-${fold}-r${ratio_token}-seed${seed}"
    output="$RUN_ROOT/ratio-$ratio_token/$method/$stem"
    log="$RUN_ROOT/logs/ratio-${ratio_token}-${method}-${stem}.log"
    rc="$RUN_ROOT/logs/ratio-${ratio_token}-${method}-${stem}.rc"

    if [[ -e "$output" || -e "$log" || -e "$rc" ]]; then
        echo "[COLLISION] gpu=$gpu ratio=$ratio_token method=$method fold=$fold seed=$seed"
        return 90
    fi

    mkdir -p "$RUN_ROOT/ratio-$ratio_token/$method"
    echo "[START] gpu=$gpu ratio=$ratio_token method=$method fold=$fold seed=$seed batch_size=16"
    if env \
        CUDA_VISIBLE_DEVICES="$gpu" \
        PYTHONUNBUFFERED=1 \
        PYTHONDONTWRITEBYTECODE=1 \
        PYTHONPATH="$PROJECT/src" \
        python -m eurocrops_reliability.train \
        --packed-root "$PACKED" \
        --source-split "$SOURCE_SPLIT" \
        --target-split "$TARGET_SPLIT_ROOT/fold-${fold}/ratio-${ratio_value}.json" \
        --output-dir "$output" \
        --device cuda:0 \
        --seed "$seed" \
        --source-checkpoint "$SOURCE_CHECKPOINT" \
        --batch-size 16 \
        --target-epochs 300 \
        --target-min-epochs 150 \
        --target-patience 50 \
        --prior-adjustment none \
        "${method_args[@]}" > "$log" 2>&1; then
        printf '0\n' > "$rc"
        echo "[DONE] gpu=$gpu ratio=$ratio_token method=$method fold=$fold seed=$seed"
    else
        status=$?
        printf '%s\n' "$status" > "$rc"
        echo "[FAILED] gpu=$gpu ratio=$ratio_token method=$method fold=$fold seed=$seed rc=$status"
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
