#!/usr/bin/env bash
set -euo pipefail

PROJECT="${PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNS_ROOT="${RUNS_ROOT:-$PROJECT/runs}"
ESTONIA_ROOT=${ESTONIA_ROOT:-$RUNS_ROOT/estonia-strong-baselines-locked-v1}
PORTUGAL_ROOT=${PORTUGAL_ROOT:-$RUNS_ROOT/portugal-strong-baselines-locked-v1}
POLL_SECONDS=${POLL_SECONDS:-300}
GPUS=${GPUS:-0 1 2 3 4 5 6 7}

estonia_summary="$ESTONIA_ROOT/estonia-six-method-locked-summary.json"
joint_summary="$RUNS_ROOT/estonia-portugal-six-method-locked-summary.json"

for output in "$estonia_summary" "$joint_summary"; do
    if [[ -e "$output" ]]; then
        echo "[STOP] summary output already exists: $output"
        exit 80
    fi
done

echo "[WATCH] waiting_for=$ESTONIA_ROOT/batch.rc poll_seconds=$POLL_SECONDS"
while [[ ! -f "$ESTONIA_ROOT/batch.rc" ]]; do
    if [[ -f "$ESTONIA_ROOT/launcher.pid" ]]; then
        estonia_pid=$(<"$ESTONIA_ROOT/launcher.pid")
        if ! kill -0 "$estonia_pid" 2>/dev/null; then
            echo "[STOP] Estonia launcher exited without batch.rc pid=$estonia_pid"
            exit 81
        fi
    else
        echo "[STOP] missing Estonia launcher.pid"
        exit 82
    fi
    sleep "$POLL_SECONDS"
done

if [[ "$(<"$ESTONIA_ROOT/batch.rc")" != 0 ]]; then
    echo "[STOP] Estonia batch.rc is nonzero"
    exit 83
fi

echo "[AUDIT] target=estonia"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PROJECT/src" \
python "$PROJECT/scripts/summarize_strong_baselines.py" \
    --runs-root "$RUNS_ROOT" \
    --project-root "$PROJECT" \
    --targets estonia \
    --output "$estonia_summary"

if [[ -e "$PORTUGAL_ROOT" ]]; then
    echo "[STOP] Portugal run root already exists: $PORTUGAL_ROOT"
    exit 84
fi

mkdir -p "$PORTUGAL_ROOT"
echo "[LAUNCH] target=portugal root=$PORTUGAL_ROOT gpus=$GPUS"
env \
    TARGET=portugal \
    GPUS="$GPUS" \
    RUN_ROOT="$PORTUGAL_ROOT" \
    bash "$PROJECT/scripts/run_strong_baselines_locked.sh" \
    > "$PORTUGAL_ROOT/launcher.log" 2>&1 &
portugal_pid=$!
printf '%s\n' "$portugal_pid" > "$PORTUGAL_ROOT/launcher.pid"

set +e
wait "$portugal_pid"
portugal_status=$?
set -e
if (( portugal_status != 0 )); then
    echo "[STOP] Portugal launcher failed rc=$portugal_status"
    exit "$portugal_status"
fi

echo "[AUDIT] targets=estonia,portugal"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PROJECT/src" \
python "$PROJECT/scripts/summarize_strong_baselines.py" \
    --runs-root "$RUNS_ROOT" \
    --project-root "$PROJECT" \
    --targets estonia portugal \
    --output "$joint_summary"

echo "[COMPLETE] joint_summary=$joint_summary"
