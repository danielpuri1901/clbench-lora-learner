#!/usr/bin/env bash
# Run the three memory arms (none, prompt, lora) on one GPU machine and serve the results over HTTP.
# Made for a container started from a public PyTorch image. Usage: bash run_on_gpu.sh [hands] [runs]
# Results: http://<host>:8080/  (one log per arm, STATUS, model_server.log, DONE or FAILED at the end)
set -uo pipefail
HANDS=${1:-30}
RUNS=${2:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/results
mkdir -p $OUT
python -m http.server 8080 --directory $OUT > /dev/null 2>&1 &
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $OUT/STATUS; }
fail() { say "FAILED: $*"; touch $OUT/FAILED; sleep infinity; }

say "install"
pip install -q peft bitsandbytes accelerate lm-format-enforcer uv > $OUT/install.log 2>&1 || fail "pip install"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> $OUT/STATUS 2>&1

say "start model server"
PROMPT_TOKENS=${PROMPT_TOKENS:-40000} python $HERE/model_server.py 8001 > $OUT/model_server.log 2>&1 &
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8001/health > /dev/null && break
  kill -0 $! 2> /dev/null || fail "model server stopped, see model_server.log"
  sleep 5
done
curl -sf http://127.0.0.1:8001/health > /dev/null || fail "model server did not start in 15 minutes"

say "fetch benchmark"
git clone -q --depth 1 https://github.com/pgasawa/continual-learning-bench /clb >> $OUT/install.log 2>&1 || fail "clone benchmark"
git -C /clb rev-parse HEAD >> $OUT/STATUS
cd /clb && uv sync -q --python 3.13 --extra poker >> $OUT/install.log 2>&1 || fail "uv sync"
cp -r $HERE/lora_online /clb/src/systems/lora_online
python - <<PY
import json
json.dump({"id": "calling_station_$HANDS", "display_name": "Calling Station ($HANDS Hands)",
           "description": "Single-stage schedule against the calling-station opponent.", "tags": ["single_variant"],
           "run_defaults": {"runs": $RUNS, "max_workers": 1, "mode": "permute"},
           "stages": [{"variant": "calling_station", "label": "Calling Station", "notify_change": False,
                       "schedule": {"num_instances": $HANDS, "seed": 42}}]},
          open("/clb/src/tasks/exploitable_poker/schedules/calling_station_$HANDS.json", "w"), indent=2)
PY

for arm in none prompt lora; do
  say "arm $arm: start"
  uv run clbench run exploitable_poker --schedule calling_station_$HANDS --system lora_online \
    --system-params "{\"memory\": \"$arm\", \"name\": \"memory_$arm\"}" \
    --max-workers 1 --no-live-dashboard --no-live-server > $OUT/arm_$arm.log 2>&1 \
    && say "arm $arm: done" || say "arm $arm: FAILED, see arm_$arm.log"
  grep -E "Final cumulative|Baseline reward total|cumulative_gain=" $OUT/arm_$arm.log >> $OUT/STATUS
done
cp -r /clb/results $OUT/clb_results 2> /dev/null
say "all arms finished"
touch $OUT/DONE
sleep infinity
