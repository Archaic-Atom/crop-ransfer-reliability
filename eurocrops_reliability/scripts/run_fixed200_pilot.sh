#!/usr/bin/env bash
set -u

PROJECT="${PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PACKED="${PACKED:-/path/to/packed_lv_ee_common}"
SOURCE_SPLIT="${SOURCE_SPLIT:-/path/to/latvia/region_split.json}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-/path/to/latvia/source_best.pt}"
TARGET_SPLIT_ROOT="${TARGET_SPLIT_ROOT:-/path/to/spatial_folds}"
RUN_ROOT="${RUN_ROOT:-$PROJECT/runs/pilot-fixed200}"

tasks=(
    "cross_entropy:EE001:1"
    "inverse_sqrt:EE001:1"
    "cross_entropy:EE001:2"
    "inverse_sqrt:EE001:2"
    "cross_entropy:EE00A:1"
    "inverse_sqrt:EE00A:1"
)

mkdir -p "$RUN_ROOT/cross-entropy" "$RUN_ROOT/inverse-sqrt" "$RUN_ROOT/logs"

run_task() {
    local gpu=$1
    local loss fold seed label stem output log rc status
    IFS=: read -r loss fold seed <<< "${tasks[$gpu]}"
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
        --target-loss "$loss" \
        --target-epochs 200 \
        --target-patience 200 > "$log" 2>&1; then
        printf '0\n' > "$rc"
        echo "[DONE] gpu=$gpu loss=$loss fold=$fold seed=$seed"
    else
        status=$?
        printf '%s\n' "$status" > "$rc"
        echo "[FAILED] gpu=$gpu loss=$loss fold=$fold seed=$seed rc=$status"
        return "$status"
    fi
}

pids=()
for gpu in 0 1 2 3 4 5; do
    run_task "$gpu" &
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
