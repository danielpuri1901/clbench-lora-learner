#!/usr/bin/env bash
# Run the three memory arms (none, prompt, lora) on one GPU machine and serve the results over HTTP.
# Made for a container started from a public PyTorch image. It needs no root, no git and no curl:
# only bash and python. Usage: bash run_on_gpu.sh [hands] [runs]
# Results: http://<host>:8080/  (STATUS, one log per arm, model_server.log, then DONE or FAILED)
set -uo pipefail
HANDS=${1:-30}
RUNS=${2:-3}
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
healthy() { python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8001/health', timeout=3)" 2> /dev/null; }

say "start as $(id -un 2> /dev/null || id -u), hands=$HANDS runs=$RUNS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> $OUT/STATUS 2>&1
say "install"
# The image marks its Python as externally managed (PEP 668). This container is thrown away after the run,
# so installing next to the image's own torch is fine.
python -m pip install -q --user --break-system-packages peft bitsandbytes accelerate lm-format-enforcer uv \
  > $OUT/install.log 2>&1 || fail "pip install"

say "start model server"
PROMPT_TOKENS=${PROMPT_TOKENS:-40000} python $HERE/model_server.py 8001 > $OUT/model_server.log 2>&1 &
SERVER=$!
for i in $(seq 1 180); do
  healthy && break
  kill -0 $SERVER 2> /dev/null || fail "model server stopped, see model_server.log"
  sleep 5
done
healthy || fail "model server did not start in 15 minutes"

say "fetch benchmark $BENCH"
python - <<PY >> $OUT/install.log 2>&1 || fail "download benchmark"
import io, tarfile, urllib.request
url = "https://github.com/pgasawa/continual-learning-bench/archive/$BENCH.tar.gz"
tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read())).extractall("/tmp")
PY
cd $CLB && uv sync -q --python 3.13 --extra poker >> $OUT/install.log 2>&1 || fail "uv sync"
cp -r $HERE/lora_online $CLB/src/systems/lora_online
python - <<PY
import json
json.dump({"id": "calling_station_$HANDS", "display_name": "Calling Station ($HANDS Hands)",
           "description": "Single-stage schedule against the calling-station opponent.", "tags": ["single_variant"],
           "run_defaults": {"runs": $RUNS, "max_workers": 1, "mode": "permute"},
           "stages": [{"variant": "calling_station", "label": "Calling Station", "notify_change": False,
                       "schedule": {"num_instances": $HANDS, "seed": 42}}]},
          open("$CLB/src/tasks/exploitable_poker/schedules/calling_station_$HANDS.json", "w"), indent=2)
PY

for arm in none prompt lora; do
  say "arm $arm: start"
  uv run clbench run exploitable_poker --schedule calling_station_$HANDS --system lora_online \
    --system-params "{\"memory\": \"$arm\", \"name\": \"memory_$arm\"}" \
    --max-workers 1 --no-live-dashboard --no-live-server > $OUT/arm_$arm.log 2>&1 \
    && say "arm $arm: done" || say "arm $arm: FAILED, see arm_$arm.log"
  grep -E "Final cumulative|Baseline reward total|cumulative_gain=" $OUT/arm_$arm.log >> $OUT/STATUS
done
cp -r $CLB/results $OUT/clb_results 2> /dev/null
say "all arms finished"
touch $OUT/DONE
sleep infinity
