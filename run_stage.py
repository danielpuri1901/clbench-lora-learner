"""Run one stage of docs/design.md inside a container and serve the results over HTTP.

    python run_stage.py             reads job.json next to this file and runs its stage
    python run_stage.py --dry-run   prints the sessions per worker; needs no GPU and no benchmark

Made for a container started from a public PyTorch image: no root, no git, no curl, only python.
Results: http://<host>:8080/  (STATUS, logs/, then slim/ with the traces the referee reads, raw_traces.tar.gz, and DONE or FAILED).
A stop of the container destroys everything here. Copy the results first (fetch_results.py).
"""
import io, json, os, re, shutil, subprocess, sys, tarfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
# A rehearsal (test_system.py --rehearse) points these at temporary folders with a stand-in benchmark and uses a fake model server.
REHEARSAL = "STAGE_CLB" in os.environ
CHAINED = os.environ.get("STAGE_CHAINED") == "1"            # started by chain.py: it serves the results, and this stage exits at its end
JOB = json.loads(Path(os.environ.get("STAGE_JOB", HERE / "job.json")).read_text())
BENCH = "5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26"          # benchmark commit, fixed in docs/design.md
OPPONENTS = ("calling_station", "fit_or_fold")
HANDS, EVAL_HANDS, EVAL_SEED_SHIFT = 200, 100, 1000
TEST_SEEDS = range(2000, 2000 + int(JOB.get("seeds", 20)))
DEV_SEEDS = range(1000, 1005)
TIMING_SEED, EXPLORE_SEEDS = 999, range(4000, 4005)        # outside every registered seed set
FIXED, LEARNERS = ("cc", "minraise", "betonce"), ("sd", "pg", "naive")
DEV_CONFIGS = {"sd": ["lr1.5e-4_m0", "lr1.5e-4_m8", "lr5e-5_m8", "lr1.5e-5_m8"], "pg": ["lr1e-5_m8", "lr5e-5_m8"]}
KIND = {"naive": "all"}                                    # which LoRA shape an arm needs; every other arm takes "down_proj"
HOME, OUT = Path(os.environ.get("STAGE_HOME", "/tmp/home")), Path(os.environ.get("STAGE_OUT", "/tmp/results"))
CLB = Path(os.environ.get("STAGE_CLB", f"/tmp/continual-learning-bench-{BENCH}"))
APP = os.environ.get("CONTAINER_APP_NAME", "memory-arms")   # set by Azure Container Apps
TIMES, FAILED, SKIPPED, LOCK = [], [], [], threading.Lock()
DEADLINE = min(time.time() + 3600 * float(JOB.get("max_hours", 1000)),  # no chain of sessions starts after this; the app still bills
               float(os.environ.get("STAGE_DEADLINE", "inf")))          # until it is stopped. chain.py passes its own deadline


def session(arm, opponent, seed, config="", mode="online", trained_on=None, train_seed=None):
    return {"arm": arm, "opponent": opponent, "seed": seed, "config": config, "mode": mode, "trained_on": trained_on,
            "train_seed": train_seed, "hands": HANDS if mode == "online" else EVAL_HANDS}


def with_swap(arm, opponent, seed, config):
    """A training session, then the same adapter frozen against both opponents (the swap test). One server runs all three."""
    return [session(arm, opponent, seed, config)] + [
        session(arm, played, seed + EVAL_SEED_SHIFT, config, "frozen", opponent, seed) for played in OPPONENTS]


def plan(stage, opponents):
    """(cpu sessions, chains). A chain is a list of sessions that one model server runs in order."""
    cpu, chains = [], []
    for part in stage.split("+"):
        if part == "controls":
            cpu += [session(arm, opp, seed) for arm in FIXED for opp in opponents for seed in TEST_SEEDS]
        elif part == "gate":
            chains += [[session(arm, opp, seed)] for arm in ("none", "oracle", "oracle_other") for opp in opponents for seed in TEST_SEEDS]
            chains += [[session("sd", opponents[0], TIMING_SEED, DEV_CONFIGS["sd"][1])]]      # times one learner session
        elif part == "dev":
            chains += [[session(arm, opp, seed, config)] for arm, configs in DEV_CONFIGS.items() for config in configs
                       for opp in opponents for seed in DEV_SEEDS]
        elif part == "test":
            for arm in JOB.get("arms", LEARNERS):
                config = JOB["configs"].get(arm, "")
                if arm in DEV_CONFIGS and config not in DEV_CONFIGS[arm]:
                    raise SystemExit(f"job.json: set configs.{arm} to the choice of 'referee.py --dev', one of {DEV_CONFIGS[arm]}")
                chains += [with_swap(arm, opp, seed, config) for opp in opponents for seed in TEST_SEEDS]
        elif part == "learn":                             # exploratory, after the gate stop (docs/DECISIONS.md): sd first, then the control
            cpu += [session(arm, opp, seed) for arm in ("script", "script_other") for opp in opponents for seed in TEST_SEEDS]
            chains += [with_swap("sd", opp, seed, JOB["configs"]["sd"]) for seed in TEST_SEEDS for opp in opponents]
            chains += [with_swap("teach", opp, seed, JOB["configs"]["teach"])
                       for seed in list(TEST_SEEDS)[:int(JOB.get("teach_seeds", 0))] for opp in opponents]
        elif part == "explore":
            chains += [[session(arm, "loose_aggressive", seed, JOB["configs"].get(arm, ""))] for arm in ("naive", "sd") for seed in EXPLORE_SEEDS]
        else:
            raise SystemExit(f"job.json: unknown stage part {part!r}")
    return cpu, chains


def assign(chains, workers):
    """queues[i] = (LoRA shape, chains) for model server i. Arms that need the "all" shape share one server of their own."""
    by_kind = {}
    for chain in chains:
        by_kind.setdefault(KIND.get(chain[0]["arm"], "down_proj"), []).append(chain)
    queues = []
    for kind, mine in sorted(by_kind.items()):
        servers = 1 if kind == "all" and len(by_kind) == 2 else workers - (len(by_kind) - 1)
        servers = max(1, min(servers, len(mine)))
        queues += [(kind, mine[i::servers]) for i in range(servers)]
    return queues


def schedule_id(s):
    return f"{s['opponent']}_{s['hands']}_s{s['seed']}"


def name(s):
    tail = f"-from-{s['trained_on']}-{s['train_seed']}" if s["mode"] == "frozen" else ""
    return f"{s['arm']}-{s['mode']}-{schedule_id(s)}-{s['config'] or 'x'}{tail}"


def params(s, port):
    p = {k: s[k] for k in ("arm", "opponent", "seed", "config", "mode", "trained_on", "train_seed") if s[k] is not None}
    knobs = re.match(r"lr([0-9.e-]+)_m(\d+)$", s["config"])   # "lr1.5e-4_m8": learning rate and replayed decisions per step
    if knobs:
        p.update(lr=float(knobs[1]), replay_m=int(knobs[2]))
    return {**p, "url": f"http://127.0.0.1:{port}"}


def say(*parts):
    line = f"{time.strftime('%H:%M:%S', time.gmtime())} {' '.join(str(p) for p in parts)}"
    with LOCK:
        for target in [OUT / "STATUS"] + [Path(x) for x in [os.environ.get("STAGE_STATUS_ALSO")] if x]:   # chain.py keeps one STATUS for all jobs
            with open(target, "a") as f:
                f.write(line + "\n")
    print(line, flush=True)


def fail(*parts):
    say("FAILED:", *parts)
    try:                                                  # bring the evidence home: the copy takes slim/ and the archive
        say("packed %d slim traces, raw archive %.1f MB" % pack())
    except Exception as why:
        say(f"could not pack the traces: {type(why).__name__}: {why}")
    (OUT / "FAILED").touch()
    while not REHEARSAL and not CHAINED:                  # keep serving the logs until the app is stopped
        time.sleep(3600)
    os._exit(1)


def sh(command, log, **kwargs):
    with open(OUT / log, "a") as f:
        try:
            return subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, **kwargs).returncode
        except subprocess.TimeoutExpired:                 # the child is killed; the caller sees a failed attempt
            f.write(f"\nkilled after {kwargs.get('timeout')} s\n")
            return -9


def trace_file(group):
    return CLB / "results/exploitable_poker/traces" / group / "run_0000.json"


def complete(s, group):
    """True when this attempt left a whole trace of the registered length in its own folder."""
    try:
        trace = json.loads(trace_file(group).read_text())
    except (OSError, ValueError):
        return False
    return (trace.get("status"), trace.get("schedule"), len(trace.get("instance_outcomes") or [])) == ("completed", schedule_id(s), s["hands"])


def run_session(s, port=0):
    """One benchmark run. Tried twice. Returns True when it left a whole trace."""
    clbench = CLB / ".venv/bin/clbench"
    for attempt in (1, 2):
        # The benchmark names a run folder by its start time in microseconds, so two sessions that start together can share one.
        group = f"{name(s)}-try{attempt}"
        command = ([str(clbench)] if clbench.exists() else ["uv", "run", "clbench"]) + [
            "run", "exploitable_poker", "--schedule", schedule_id(s), "--system", "lora_online", "--run-group-id", group,
            "--system-params", json.dumps(params(s, port)), "--max-workers", "1", "--no-live-dashboard", "--no-live-server"]
        started = time.time()
        code = sh(command, f"logs/{name(s)}.log", cwd=CLB, timeout=JOB.get("session_timeout"))
        seconds = time.time() - started
        if complete(s, group):
            if code != 0:
                say(f"session {name(s)}: exit {code} after a complete trace, see its log")
            with LOCK:
                TIMES.append((s["arm"], s["mode"], s["hands"], seconds))
            return True
        say(f"session {name(s)} failed (attempt {attempt}, exit {code}, {seconds:.0f} s, no complete trace)")
        if trace_file(group).parent.exists():
            (OUT / "failed_traces").mkdir(exist_ok=True)
            shutil.move(str(trace_file(group).parent), str(OUT / "failed_traces" / group))
    with LOCK:
        FAILED.append(name(s))
    return False


def run_queue(chains, port):
    for i, chain in enumerate(chains):
        if time.time() > DEADLINE:                        # the stage's time limit: start nothing new, keep what is done
            with LOCK:
                SKIPPED.append(name(chain[0]))
            continue
        started = time.time()
        for s in chain:
            if not run_session(s, port):
                if not healthy(port):                     # every later session would fail too: stop here and keep what is done
                    fail(f"model server {port} is gone after {name(s)}. From model_server_{port}.log:\n{server_notes(port, tail=12)}")
                break                                     # a frozen session is worthless without its training session
        else:
            if len(chain) > 1:                            # one line per learner: the rate of the stage can be read from STATUS
                say(f"server {port}: chain {i + 1} of {len(chains)} done, {name(chain[0])}, {time.time() - started:.0f} s")


def scripts_play_well(opponents):
    """Exploratory stage: the card-reading script must win about what headroom.py says, or the control arm has no teacher."""
    ok = True
    for opp, floor in (("calling_station", 1.5), ("fit_or_fold", 0.3)):
        if opp not in opponents:
            continue
        rewards = []
        for seed in TEST_SEEDS:
            for attempt in (1, 2):
                try:
                    trace = json.loads(trace_file(f"{name(session('script', opp, seed))}-try{attempt}").read_text())
                    rewards += [o["reward"] for o in trace["instance_outcomes"]]
                    break
                except (OSError, ValueError):
                    continue
        mean = sum(rewards) / max(1, len(rewards))
        say(f"script against {opp}: {mean:+.2f} big blinds per hand over {len(rewards)} hands (must be above {floor})")
        ok = ok and len(rewards) > 0 and mean > floor
    return ok


def gpu_line():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip() or "no GPU"
    except (OSError, subprocess.TimeoutExpired):
        return "no nvidia-smi"


def healthy(port):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
        return True
    except OSError:
        return False


def server_notes(port, tail=0):
    """The lines a model server prints about its precision and its self-test, and its last lines. Numbers and errors, no prompt."""
    lines = (OUT / f"model_server_{port}.log").read_text(errors="replace").splitlines()
    notes = [line[:3000] for line in lines if line.startswith(("probe", "selftest", "precision"))]
    last = [line[:300] for line in lines if line.strip() and not line.startswith(("probe", "selftest", "precision", "Loading", "Fetching"))]
    return "\n".join(notes + (last[-tail:] if tail else []))


def start_server(port, kind, dtype):
    log = open(OUT / f"model_server_{port}.log", "a")
    proc = subprocess.Popen([sys.executable, str(HERE / "model_server.py"), str(port), "--targets", kind, "--model", JOB["model"],
                             "--dtype", dtype] + (["--fake"] if REHEARSAL else []), stdout=log, stderr=subprocess.STDOUT)
    for _ in range(360):                                  # up to 30 minutes: the first start downloads the model
        if healthy(port):
            return proc
        if proc.poll() is not None:
            fail(f"model server {port} stopped. From model_server_{port}.log:\n{server_notes(port, tail=12)}")
        time.sleep(5)
    fail(f"model server {port} did not start in 30 minutes")


def referee(mode):
    """A copy of the verdict for the STATUS page. The result that counts is the same script run on the copied traces."""
    result = subprocess.run([sys.executable, str(HERE / "referee.py"), str(CLB / "results/exploitable_poker/traces")] + ([mode] if mode else []),
                            capture_output=True, text=True)
    errors = "\n".join(result.stderr.rstrip().splitlines()[-12:])     # a Python error of the referee must be visible
    say(f"referee {mode or 'verdict'} exit {result.returncode}\n" + result.stdout.rstrip() + ("\nreferee error output:\n" + errors if errors else ""))
    return result.returncode


def sweep():
    """Move traces of runs that did not finish out of the served folder, so they are not copied as results."""
    moved = 0
    for path in (CLB / "results/exploitable_poker/traces").glob("*/run_*.json"):
        try:
            done = json.loads(path.read_text()).get("status") == "completed"
        except ValueError:
            done = False
        if not done:
            target = OUT / "failed_traces" / path.parent.name
            target.parent.mkdir(exist_ok=True)
            shutil.move(str(path.parent), str(target))
            moved += 1
    return moved


def slim_trace(trace):
    """The parts of a trace that the referee and the behaviour tables read: numbers and action names, no prompt and no reply text."""
    keep = ("hand_num", "phase", "pot", "chips_to_call", "min_raise", "max_raise", "position", "legal_actions")
    return {"status": trace.get("status"), "schedule": trace.get("schedule"), "system": {"params": (trace.get("system") or {}).get("params")},
            "execution": {k: v for k, v in (trace.get("execution") or {}).items() if k != "usage"},
            "system_artifacts": trace.get("system_artifacts"),
            "instance_outcomes": [{"instance_id": o["instance_id"], "reward": o["reward"]} for o in trace.get("instance_outcomes") or []],
            "interactions": [{"query": {"metadata": {k: (i["query"].get("metadata") or {}).get(k) for k in keep}},
                              "response": {"action": {k: i["response"]["action"].get(k) for k in ("action", "amount", "thinking")}},
                              "invalid": str(i["observation"].get("content", "")).startswith("Invalid")}
                             for i in trace.get("interactions") or []]}


def pack():
    """Write slim/ (small, copied to the Mac, read by the referee) and one archive of the full traces (the raw evidence)."""
    traces = CLB / "results/exploitable_poker/traces"
    count = 0
    for path in traces.glob("*/run_*.json"):
        try:                                              # a session that still runs has no whole trace yet: it is packed later
            trace = json.loads(path.read_text())
        except ValueError:
            continue
        if trace.get("status") != "completed":
            continue
        target = OUT / "slim" / path.parent.name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        slim = slim_trace(trace)
        artifacts = path.parent / "artifacts" / path.stem / "artifacts.json"     # the benchmark keeps the system's numbers here
        if artifacts.exists():
            slim["system_artifacts"] = json.loads(artifacts.read_text())
        target.write_text(json.dumps(slim))
        count += 1
    with tarfile.open(OUT / "raw_traces.tar.gz.part", "w:gz") as archive:
        archive.add(traces, arcname="traces")
    os.replace(OUT / "raw_traces.tar.gz.part", OUT / "raw_traces.tar.gz")       # a copy never sees half an archive
    return count, (OUT / "raw_traces.tar.gz").stat().st_size / 1e6


def main():
    if JOB["stage"].startswith("harbor"):                 # the terminal-task smoke test has its own file and its own job keys
        import harbor_stage
        return harbor_stage.run()
    if JOB["stage"] == "kaggle-notebook":                 # a private Kaggle notebook on this GPU: its own file and job keys
        import kaggle_notebook_stage
        return kaggle_notebook_stage.run()
    opponents = JOB["apps"].get(APP, [])
    cpu, chains = plan(JOB["stage"], opponents) if opponents else ([], [])
    dtype = JOB.get("dtype", "auto")                      # the 4B model runs in float32 since the probe of 2026-12-15
    float_workers = int(JOB.get("workers_float32", 3))    # float32 takes twice the memory: fewer servers fit on one GPU
    workers = min(float_workers, int(JOB.get("workers", 4))) if dtype == "float32" else int(JOB.get("workers", 4))
    queues = assign(chains, workers)
    if "--dry-run" in sys.argv:
        print(f"app {APP}: stage {JOB['stage']}, opponents {opponents}, {len(cpu)} cpu sessions, {len(chains)} chains, "
              f"{sum(len(c) for c in chains)} model sessions")
        for i, (kind, mine) in enumerate(queues):
            arms = sorted({s["arm"] for c in mine for s in c})
            print(f"  server {8001 + i} ({kind}): {len(mine)} chains, {sum(len(c) for c in mine)} sessions, arms {arms}")
        return

    for folder in (HOME, OUT / "logs"):
        folder.mkdir(parents=True, exist_ok=True)
    os.environ.update(HOME=str(HOME), PATH=f"{HOME}/.local/bin:{os.environ['PATH']}", PYTHONUNBUFFERED="1")
    if not REHEARSAL and not CHAINED:
        subprocess.Popen([sys.executable, "-m", "http.server", "8080", "--directory", str(OUT)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    say(f"start app={APP} stage={JOB['stage']} opponents={opponents} model={JOB['model']} seeds={len(TEST_SEEDS)} "
        f"cpu_sessions={len(cpu)} chains={len(chains)}")
    say("gpu:", gpu_line())
    free = shutil.disk_usage(HOME).free / 1e9
    say(f"disk: {free:.0f} GB free under {HOME}, the job asks for {JOB.get('disk_gb', 0)} GB")
    if free < float(JOB.get("disk_gb", 0)):               # fail before a long download, not in the middle of it
        fail(f"not enough disk for the model: {free:.0f} GB free, {JOB['disk_gb']} GB needed")
    if not opponents:
        say(f"job.json gives this app no work. Known apps: {sorted(JOB['apps'])}")
        (OUT / "DONE").touch()
        return

    say("install")
    # The image marks its Python as externally managed (PEP 668). The container is thrown away after the run.
    if not REHEARSAL and sh([sys.executable, "-m", "pip", "install", "-q", "--user", "--break-system-packages", "peft", "accelerate", "uv"],
                            "install.log"):
        fail("pip install, see install.log")
    servers = []
    if queues:                                            # the first server downloads the model while the benchmark installs
        first = threading.Thread(target=lambda: servers.append(start_server(8001, queues[0][0], dtype)))
        first.start()
    if not REHEARSAL:
        say(f"fetch benchmark {BENCH}")
        url = f"https://github.com/pgasawa/continual-learning-bench/archive/{BENCH}.tar.gz"
        tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url, timeout=120).read())).extractall("/tmp")
        if sh(["uv", "sync", "-q", "--python", "3.13", "--extra", "poker"], "install.log", cwd=CLB):
            fail("uv sync, see install.log")
    shutil.copytree(HERE / "lora_online", CLB / "src/systems/lora_online", dirs_exist_ok=True)
    (CLB / "results").mkdir(exist_ok=True)
    if not (OUT / "clb_results").exists():
        (OUT / "clb_results").symlink_to(CLB / "results")   # the traces are served while the sessions run
    for s in cpu + [s for chain in chains for s in chain]:
        (CLB / f"src/tasks/exploitable_poker/schedules/{schedule_id(s)}.json").write_text(json.dumps({
            "id": schedule_id(s), "display_name": f"{s['opponent']} ({s['hands']} hands, seed {s['seed']})",
            "description": "Single-stage schedule against one opponent.", "tags": ["single_variant"],
            "run_defaults": {"runs": 1, "max_workers": 1, "mode": "permute"},
            "stages": [{"variant": s["opponent"], "label": s["opponent"], "notify_change": False,
                        "schedule": {"num_instances": s["hands"], "seed": s["seed"]}}]}, indent=2))

    if cpu:
        say(f"controls: {len(cpu)} sessions without a model")
        if not run_session(cpu[0]):                       # one session first: a broken harness must fail in seconds, not after 120 tries
            fail(f"the first session failed twice, see logs/{name(cpu[0])}.log. Nothing else was run.")
        with ThreadPoolExecutor(int(JOB.get("cpu_workers", 8))) as pool:
            list(pool.map(run_session, cpu[1:]))
        say(f"controls done, {len(FAILED)} failed")
        parts = JOB["stage"].split("+")
        if "controls" in parts and set(opponents) == set(OPPONENTS) and referee("--controls") != 0:
            fail("the fixed policies did not pass 'referee.py --controls'. The harness is wrong. No model session was run.")
        if "learn" in parts and not scripts_play_well(opponents):
            say("the script does not play as headroom.py says: the control arm 'teach' is not run. The sd arm runs.")
            chains = [c for c in chains if c[0]["arm"] != "teach"]
            queues = assign(chains, workers)

    if queues:
        first.join()
        dtype = json.load(urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=10)).get("dtype", dtype)
        say(f"model server 8001 ready, precision {dtype}:\n{server_notes(8001)}")
        say("gpu after the first model server:", gpu_line())
        if dtype == "float32":                            # twice the memory per server
            queues = assign(chains, min(float_workers, workers))
        with ThreadPoolExecutor(len(queues)) as pool:     # the model files are on disk now: the other servers load side by side
            servers += list(pool.map(lambda q: start_server(8001 + q[0], q[1][0], dtype), list(enumerate(queues))[1:]))
        say(f"{len(queues)} model servers ready, gpu:", gpu_line())
        workers = [threading.Thread(target=run_queue, args=(mine, 8001 + i)) for i, (_, mine) in enumerate(queues)]
        for w in workers:
            w.start()
        ticks = 0
        while any(w.is_alive() for w in workers):
            time.sleep(20)
            ticks += 1
            if ticks % 15 == 0:
                say(f"progress: {len(TIMES)} sessions done, {len(FAILED)} failed, gpu:", gpu_line())
            if ticks % 180 == 0:                          # every hour: pack what is finished, so a copy during the run is not empty
                try:
                    say("hourly pack: %d slim traces, raw archive %.1f MB" % pack())
                except Exception as why:
                    say(f"hourly pack failed: {type(why).__name__}: {why}")
        for proc in servers:
            proc.terminate()

    say(f"swept {sweep()} unfinished traces")
    for arm, mode, hands in sorted({t[:3] for t in TIMES}):
        took = [t[3] for t in TIMES if t[:3] == (arm, mode, hands)]
        say(f"time {arm} {mode}: {len(took)} sessions, mean {sum(took) / len(took):.0f} s, {sum(took) / len(took) / hands:.2f} s per hand")
    if set(opponents) == set(OPPONENTS):
        for part in JOB["stage"].split("+"):
            if part in ("gate", "dev", "test"):
                referee({"gate": "--gate", "dev": "--dev", "test": ""}[part])
    say("packed %d slim traces, raw archive %.1f MB" % pack())
    if SKIPPED:
        say(f"time limit of {JOB.get('max_hours')} hours reached: {len(SKIPPED)} chains were not started, the first: {SKIPPED[0]}")
    say(f"all sessions finished: {len(TIMES)} done, {len(FAILED)} failed {FAILED[:20]}")
    (OUT / ("FAILED" if FAILED else "DONE")).touch()


if __name__ == "__main__":
    main()
    while "--dry-run" not in sys.argv and not REHEARSAL and not CHAINED:  # keep serving the results until the app is stopped
        time.sleep(3600)
