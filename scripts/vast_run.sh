#!/usr/bin/env bash
# Train a grid of runs (scripts/grids.py) on a rented Linux GPU machine (e.g. vast.ai). From the repo root:
#
#     bash scripts/vast_run.sh budget             # set up, check, measure, then train everything
#     bash scripts/vast_run.sh budget --plan      # set up, check, measure, print the time estimate, stop
#     bash scripts/vast_run.sh budget --status    # progress and results so far
#
# Grids: budget (learning curves for the sample budgets), adaptive (the adaptive baseline).
# Training runs in the background: closing the terminal does not stop it. Running the script
# again continues where it stopped. When everything is done, the results are packed into
# quadnav_<grid>_results.tar.gz in the repo root; copy that file home, then destroy the
# machine, because it is billed until you do.
set -euo pipefail
cd "$(dirname "$0")/.."
GRID="${1:-}"
case "$GRID" in
    budget) OUT=runs/budget; TESTS="tests/test_ppo.py tests/test_embodiment.py tests/test_cross_embodiment.py" ;;
    adaptive) OUT=runs/adaptive; TESTS="tests/test_adaptive.py tests/test_embodiment.py" ;;
    *) echo "usage: bash scripts/vast_run.sh {budget|adaptive} [--plan|--status]"; exit 2 ;;
esac
MODE="${2:-}"
PY=.venv/bin/python
LOG=$OUT/grid.log
PIDFILE=$OUT/grid.pid
RESULTS=quadnav_${GRID}_results.tar.gz
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

if [ "$MODE" = "--status" ]; then
    running && echo "training is running" || echo "training is not running"
    [ -f "$LOG" ] && tail -n 15 "$LOG"
    if running; then
        echo "-- running now (latest evaluation of each)"
        for d in "$OUT"/*/; do
            case "$(basename "$d")" in bench|cache) continue ;; esac
            [ -f "$d/protocol.json" ] || [ ! -f "$d/log.txt" ] || \
                echo "$(basename "$d"): $(grep -a '^\[' "$d/log.txt" 2>/dev/null | tail -n 1 | grep -aoE '^\[ *[0-9]+\]|(train_succ|train_success|in_dist)[=:][^ ]+' | tr '\n' ' ')"
        done
    fi
    exec $PY -m scripts.grid "$GRID" --summary
fi

if [ "$MODE" = "--worker" ]; then  # started below, in the background
    status=0
    $PY -m scripts.grid "$GRID" || status=$?
    tar --exclude=tb --exclude=bench --exclude=episodes -czf "$RESULTS" "$OUT"
    if [ "$status" = 0 ]; then
        echo "ALL DONE. Copy $(pwd)/$RESULTS home, then destroy the machine."
    else
        echo "STOPPED WITH ERRORS (see above). What finished is in $(pwd)/$RESULTS."
    fi
    exit "$status"
fi

if running; then
    echo "already running; following its log (Ctrl-C stops only the view)"
    exec tail -n 20 -f --pid="$(cat "$PIDFILE")" "$LOG"
fi

echo "== environment"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen --extra baselines
mkdir -p "$OUT"
$PY -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot use the GPU: rent a machine with CUDA 12.8 or newer'; print('PyTorch', torch.__version__, 'on', torch.cuda.device_count(), 'GPU(s)')"

echo "== NVIDIA MPS (lets many runs share a GPU efficiently)"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/quadnav-mps CUDA_MPS_LOG_DIRECTORY=/tmp/quadnav-mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
probe() { timeout 90 $PY -c "import torch; x = torch.randn(512, 512, device='cuda'); assert torch.isfinite((x @ x).sum()).item()" >/dev/null 2>&1; }
command -v nvidia-cuda-mps-control >/dev/null && nvidia-cuda-mps-control -d >/dev/null 2>&1 || true
if [ -e "$CUDA_MPS_PIPE_DIRECTORY/control" ] && probe && probe; then
    echo "on"
else
    echo quit | timeout 10 nvidia-cuda-mps-control >/dev/null 2>&1 || true
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    echo "not available here; continuing without it"
fi

echo "== checks"
# shellcheck disable=SC2086
$PY -m pytest -q $TESTS

echo "== speed"
$PY -m scripts.grid "$GRID" --plan
[ "$MODE" = "--plan" ] && exit 0

echo "== training, in the background (log: $LOG)"
nohup setsid bash scripts/vast_run.sh "$GRID" --worker >"$LOG" 2>&1 </dev/null &
echo $! >"$PIDFILE"
echo "You can close this terminal. Check later with: bash scripts/vast_run.sh $GRID --status"
echo "Following the log now; Ctrl-C stops only the view (it ends by itself when training ends)."
sleep 1
exec tail -f --pid="$(cat "$PIDFILE")" "$LOG"
