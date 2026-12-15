#!/usr/bin/env bash
# Run the three memory arms (none, prompt, lora) on one GPU machine and serve the results over HTTP.
# Made for a container started from a public PyTorch image. It needs no root, no git and no curl:
# only bash and python. Usage: bash run_on_gpu.sh [hands] [runs] [opponent] [arms]
# Opponents: calling_station, fit_or_fold, loose_aggressive. Arms: any of "none lora prompt".
# The first three-arm run was: run_on_gpu.sh 30 3 calling_station "none lora prompt"
# Results: http://<host>:8080/  (STATUS, one log per arm, model_server.log, then DONE or FAILED)
set -uo pipefail
HANDS=${1:-30}
RUNS=${2:-3}
OPPONENT=${3:-fit_or_fold}
ARMS=${4:-none lora}
BENCH=5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26    # benchmark commit, the one used in the Kaggle runs
HERE=$(cd "$(dirname "$0")" && pwd)
export HOME=/tmp/home                              # the image may run as a user with no writable home
OUT=/tmp/results
CLB=/tmp/continual-learning-bench-$BENCH
mkdir -p $HOME $OUT
export PATH=$HOME/.local/bin:$PATH
python -m http.server 8080 --directory $OUT > /dev/null 2>&1 &
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $OUT/STATUS; }
fail() { say "FAILED: $*"; touch $OUT/FAILED; sleep infinity; }
healthy() { python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:$1/health', timeout=3)" 2> /dev/null; }

say "start as $(id -un 2> /dev/null || id -u), hands=$HANDS runs=$RUNS opponent=$OPPONENT arms=$ARMS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> $OUT/STATUS 2>&1
say "install"
# The image marks its Python as externally managed (PEP 668). This container is thrown away after the run,
# so installing next to the image's own torch is fine.
python -m pip install -q --user --break-system-packages peft bitsandbytes accelerate lm-format-enforcer uv \
  > $OUT/install.log 2>&1 || fail "pip install"

# Two model servers on the one GPU, so two arms can run side by side. Each holds its own adapter.
start_server() {    # port
  PROMPT_TOKENS=${PROMPT_TOKENS:-40000} python $HERE/model_server.py $1 > $OUT/model_server_$1.log 2>&1 &
  local pid=$!
  for i in $(seq 1 180); do
    healthy $1 && return 0
    kill -0 $pid 2> /dev/null || fail "model server $1 stopped, see model_server_$1.log"
    sleep 5
  done
  fail "model server $1 did not start in 15 minutes"
}
say "start model servers"
start_server 8001    # the first start downloads the model; the second reuses the files
start_server 8002

say "fetch benchmark $BENCH"
python - <<PY >> $OUT/install.log 2>&1 || fail "download benchmark"
import io, tarfile, urllib.request
url = "https://github.com/pgasawa/continual-learning-bench/archive/$BENCH.tar.gz"
tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read())).extractall("/tmp")
PY
cd $CLB && uv sync -q --python 3.13 --extra poker >> $OUT/install.log 2>&1 || fail "uv sync"
cp -r $HERE/lora_online $CLB/src/systems/lora_online
mkdir -p $CLB/results && ln -sfn $CLB/results $OUT/clb_results    # traces are served while the arms run
python - <<PY
import json
json.dump({"id": "${OPPONENT}_$HANDS", "display_name": "$OPPONENT ($HANDS Hands)",
           "description": "Single-stage schedule against one opponent.", "tags": ["single_variant"],
           "run_defaults": {"runs": $RUNS, "max_workers": 1, "mode": "permute"},
           "stages": [{"variant": "$OPPONENT", "label": "$OPPONENT", "notify_change": False,
                       "schedule": {"num_instances": $HANDS, "seed": 42}}]},
          open("$CLB/src/tasks/exploitable_poker/schedules/${OPPONENT}_$HANDS.json", "w"), indent=2)
PY

run_arm() {    # arm port
  say "arm $1: start on server $2"
  uv run clbench run exploitable_poker --schedule ${OPPONENT}_$HANDS --system lora_online \
    --system-params "{\"memory\": \"$1\", \"name\": \"memory_$1\", \"url\": \"http://127.0.0.1:$2\"}" \
    --max-workers 1 --no-live-dashboard --no-live-server > $OUT/arm_$1.log 2>&1 \
    && say "arm $1: done" || say "arm $1: FAILED, see arm_$1.log"
  { echo "arm $1:"; grep -E "Final cumulative|Baseline reward total|cumulative_gain=" $OUT/arm_$1.log; } >> $OUT/STATUS
}
wants() { case " $ARMS " in *" $1 "*) return 0 ;; esac; return 1; }
PIDS=""
wants none && { run_arm none 8001 & PIDS="$PIDS $!"; }
wants lora && { run_arm lora 8002 & PIDS="$PIDS $!"; }
[ -n "$PIDS" ] && wait $PIDS    # a bare "wait" also waits for the model servers, which never exit
wants prompt && run_arm prompt 8001    # alone: its long prompts need the GPU memory for themselves
say "all arms finished"
touch $OUT/DONE
sleep infinity
