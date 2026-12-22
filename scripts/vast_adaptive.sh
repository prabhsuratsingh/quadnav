#!/usr/bin/env bash
# The adaptive-baseline comparison on a rented Linux GPU machine (e.g. vast.ai). From the repo root:
#
#     bash scripts/vast_adaptive.sh            # set up, check, measure, then train everything
#     bash scripts/vast_adaptive.sh --plan     # set up, check, measure, print the time estimate, stop
#     bash scripts/vast_adaptive.sh --status   # progress and results so far
#
# Training runs in the background: closing the terminal does not stop it. Running the script
# again continues where it stopped. When everything is done, the results are packed into
# quadnav_adaptive_results.tar.gz in the repo root; copy that file home, then destroy the
# machine, because it is billed until you do.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=runs/adaptive/grid.log
PIDFILE=runs/adaptive/grid.pid
RESULTS=quadnav_adaptive_results.tar.gz
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

if [ "${1:-}" = "--status" ]; then
    running && echo "training is running" || echo "training is not running"
    [ -f "$LOG" ] && tail -n 15 "$LOG"
    if running; then
        echo "-- running now (latest evaluation of each)"
        for d in runs/adaptive/*k_*/; do
            [ -f "$d/protocol.json" ] || echo "$(basename "$d"): $(grep -a '^\[' "$d/log.txt" 2>/dev/null | tail -n 1 | grep -aoE '^\[ *[0-9]+\]|(train_success|in_dist|payload)=[^ ]+' | tr '\n' ' ')"
        done
    fi
    exec $PY -m scripts.run_adaptive_grid --summary
fi

if [ "${1:-}" = "--worker" ]; then  # started below, in the background
    status=0
    $PY -m scripts.run_adaptive_grid || status=$?
    tar --exclude=tb --exclude=bench -czf "$RESULTS" runs/adaptive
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
mkdir -p runs/adaptive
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
$PY -m pytest -q tests/test_adaptive.py tests/test_embodiment.py

echo "== speed"
$PY -m scripts.run_adaptive_grid --plan
[ "${1:-}" = "--plan" ] && exit 0

echo "== training, in the background (log: $LOG)"
nohup setsid bash scripts/vast_adaptive.sh --worker >"$LOG" 2>&1 </dev/null &
echo $! >"$PIDFILE"
echo "You can close this terminal. Check later with: bash scripts/vast_adaptive.sh --status"
echo "Following the log now; Ctrl-C stops only the view."
sleep 1
exec tail -f --pid="$(cat "$PIDFILE")" "$LOG"
