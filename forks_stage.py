"""Replay agent runs from a middle step, on Harbor tasks with Daytona sandboxes. Exploratory: nothing here is a registered result.

Question: in a long agent run, which step decided the outcome, and can a lesson be judged from that exact state.
It runs as a second job in the same container as the smoke test ("stage": "harbor-forks"), through harbor_stage.run().

  A. Platform probe, at most 10 minutes, beside the model load: can Daytona copy a live sandbox (fork_probe.py).
  B. Per chosen task: one plain run of the replay agent (the backbone). Then, from step 0 and from steps near 25, 50 and 75 percent
     of the backbone, M runs that replay the backbone's commands up to that step and let the model go on (replay_agent.py).
     Output per task and step: passes out of M, and the step after which the pass rate changes most.
     After each replay the agent compares a hash of the task's files with the backbone's hash at that step.
  C. Only when B ended with time left: for each failed backbone the model writes one short lesson; M more runs from the step
     before the drop, with the lesson in the prompt, beside the M runs without it.
Tasks come from the smoke job's results for the same model, read from this container's disk.
The summary holds task names, counts and times. Lessons, replies and task text stay in the served archive, never in git.

    python3 forks_stage.py --self-check     the stage with stand-ins for harbor, vllm and the Daytona client
"""
import json, os, subprocess, sys, threading, time
from itertools import zip_longest
from pathlib import Path

if __name__ == "__main__" and "--self-check" in sys.argv:   # the unit checks below read the fork job's settings
    os.environ.setdefault("STAGE_JOB", str(Path(__file__).resolve().parent / "job.forks.json"))
import harbor_stage as h
import replay_agent
from harbor_stage import HERE, HOME, JOB, OUT, STAND_INS, WORK, finish, say

LABEL = "forks"


def trial_file(name, *parts):
    """A file of a trial's folder, or None: <jobs>/forks/<name>/<trial>/<parts>."""
    found = sorted((WORK / "jobs" / LABEL / name).glob("*/" + "/".join(parts)))
    return found[-1] if found else None


def record(name):
    """The steps file that the replay agent wrote for this trial, or None."""
    path = trial_file(name, "agent", "steps.json")
    try:
        return json.loads(path.read_text()) if path else None
    except ValueError:
        return None


def agent_command(name, task_dir, model, replay=None, k=0, lesson=None):
    options = {"api_base": f"http://127.0.0.1:{h.PORT}/v1", "model": model["served_name"], "step_limit": JOB["step_limit"],
               "output_chars": JOB["output_chars"], "max_tokens": JOB["reply_tokens"], "command_seconds": JOB["command_seconds"],
               "context_tokens": JOB["model_info"]["max_input_tokens"], "minutes": JOB["agent_minutes"]}
    if replay:
        options.update(replay_path=replay, k=k)
    if lesson:
        options["lesson_path"] = lesson
    return h.harbor_base(task_dir, WORK / "jobs" / LABEL, name) + ["-a", "replay_agent:ReplayAgent", "--skip-credential-checks"] + [
        x for key, value in options.items() for x in ("--ak", f"{key}={value}")]


def run(trials, model, stop_new_at, kill_at):
    """trials: {name: (task folder, replay file or None, k, lesson file or None)}. Returns the scheduler's facts."""
    return h.run_trials(LABEL, {name: t[0] for name, t in trials.items()}, model, stop_new_at, kill_at,
                        command=lambda name: agent_command(name, trials[name][0], model, *trials[name][1:]))


def choose_tasks(model):
    """Tasks from the smoke job's trial folders for the same model: shortest agent time first, failed and passed in turn."""
    smoke = WORK.parent / JOB["smoke_job"] / "jobs" / model["served_name"]
    rows = {t: h.judge(smoke / t) for t in JOB["tasks"] if (smoke / t).is_dir()}
    limit = 60 * float(JOB["max_agent_minutes"])
    pick = lambda outcome: [t for _, t in sorted((r["agent_seconds"], t) for t, r in rows.items() if r["outcome"] == outcome
                                                 and r.get("agent_seconds") is not None and r["agent_seconds"] < limit)][:int(JOB["tasks_per_outcome"])]
    chosen = [t for pair in zip_longest(pick("agent failure"), pick("passed")) for t in pair if t]
    if chosen:
        return chosen, {t: rows[t]["outcome"] for t in chosen}, f"the results of {JOB['smoke_job']} for {model['served_name']}"
    chosen = JOB["tasks"][:int(JOB["fallback_tasks"])]
    return chosen, {t: None for t in chosen}, f"fallback: {JOB['smoke_job']} has no usable result for {model['served_name']}, so the first names of the fixed list"


def checkpoints(steps):
    """Step 0 and the steps near the job's fractions of the backbone, each once and inside the run."""
    return sorted({0} | {k for k in (round(f * steps) for f in JOB["checkpoints"]) if 0 < k < steps})


def cell(names):
    """Counts for the runs of one task and step."""
    rows = [h.judge(WORK / "jobs" / LABEL / n) for n in names]
    replays = [(record(n) or {}).get("replay") for n in names]
    count = lambda outcome: sum(r["outcome"] == outcome for r in rows)
    return {"passed": count("passed"), "measured": count("passed") + count("agent failure"), "infrastructure_errors": count("infrastructure error"),
            "not_finished": sum(r["outcome"] in ("no result", "stopped") for r in rows),
            "replays_same": sum(bool(r) and r["same"] is True for r in replays), "replays_different": sum(bool(r) and r["same"] is False for r in replays),
            "replays_unknown": sum(bool(r) and r["same"] is None for r in replays)}


def decisive(cells, backbone_passed):
    """The step after which the pass rate changes most toward the backbone's outcome: (step, change), or (None, None)."""
    points = [(k, c["passed"] / c["measured"]) for k, c in sorted(cells.items()) if c["measured"]] + [(None, 1.0 if backbone_passed else 0.0)]
    changes = [(abs(b[1] - a[1]), -i, a[0], b[1] - a[1]) for i, (a, b) in enumerate(zip(points, points[1:]))
               if (b[1] > a[1]) == backbone_passed and b[1] != a[1]]
    return (max(changes)[2], round(max(changes)[3], 2)) if changes else (None, None)


def probe():
    """Test A. Its own process with a hard time limit; the result file is written step by step."""
    result, log = WORK / "fork_probe.json", open(WORK / "logs" / "fork-probe.log", "ab")
    python = sys.executable if STAND_INS else str(HOME / "venv-harbor/bin/python")
    env = {**os.environ, "HOME": str(HOME), **({"PYTHONPATH": STAND_INS} if STAND_INS else {})}
    try:
        more = [json.dumps(JOB["probe_extra"])] if JOB.get("probe_extra") else []
        subprocess.run([python, str(HERE / "fork_probe.py"), str(result), h.RUN, JOB["vm_snapshot"]] + more, stdout=log, stderr=subprocess.STDOUT, env=env,
                       timeout=60 * float(JOB["probe_minutes"]))
    except subprocess.TimeoutExpired:
        say("fork probe: stopped at its time limit")
    try:
        data = json.loads(h.clean(result.read_text()))
    except (OSError, ValueError):
        data = {"error": "the probe left no result", "log_tail": h.clean(h.tail("fork-probe.log", 6))}
    for test in ("a1_hot_fork", "a2_cold_copy"):
        for step in data.get(test, []):
            facts = ", ".join(f"{k} {v}" for k, v in step.items() if k not in ("step", "ok"))
            say(f"fork probe {test}: {step['step']}: {'ok' if step['ok'] else 'REFUSED OR FAILED'}{', ' + facts if facts else ''}")
    if "error" in data:
        say("fork probe:", data)
    return data


def write_lesson(task, model, tblite):
    """One short lesson from the failed backbone and its test output, written by the model. Returns the file, or None."""
    steps, tests = record(f"{task}__b"), trial_file(f"{task}__b", "verifier", "test-stdout.txt")
    attempt = "\n".join(f"$ {s['command']}\n{s['observation'][:400]}" for s in steps["steps"] if s["command"])[-9000:]
    prompt = ("A task and one failed attempt at it follow.\n\nTASK:\n" + (tblite / task / "instruction.md").read_text()[:4000] +
              "\n\nATTEMPT (commands and cut outputs):\n" + attempt + "\n\nTEST OUTPUT:\n" + (tests.read_text(errors="replace")[-2500:] if tests else "(none)") +
              "\n\nWrite one short lesson, at most 80 words, that would help the next attempt succeed. Name the mistake and what to do instead. "
              "Do not write the full solution.")
    text, _, _ = replay_agent.chat(f"http://127.0.0.1:{h.PORT}/v1", model["served_name"], [{"role": "user", "content": prompt}], 1500)
    lesson = (text or "").split("</think>")[-1].strip()[:800]
    if not lesson:
        return None
    path = WORK / "jobs" / "lessons" / f"{task}.txt"          # under jobs/: it goes into the served archive, never into git
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lesson)
    return path


def main():
    cap = min(h.START + 3600 * float(JOB["max_hours"]), float(os.environ.get("STAGE_DEADLINE", "inf")))
    grace = 60 * float(JOB["grace_minutes"])
    tblite, probes, wait_for_vllm = h.prepare(cap)
    model = next(m for m in JOB["models"] if m["served_name"] == JOB["model"])
    repeats = int(JOB["repeats"])
    report = {"exploratory": "Nothing here is a registered result.", "job": JOB, "model": model["repo"], "fork_probe": None, "hello_world": None,
              "task_source": None, "tasks": {}, "replayed_states": None, "run": None}
    write = lambda: (OUT / "summary.json").write_text(json.dumps(report, indent=1))
    if JOB.get("probe_only"):                                # test A alone, with its extra tries: no model and no task
        wait_for_vllm()
        report["fork_probe"] = probe()
        h.sweep("fork probe")
        write()
        finish(0, 1)

    # Test A beside the model load. It ends before any task sandbox starts, so both stay inside the account's totals.
    probing = threading.Thread(target=lambda: report.update(fork_probe=probe()), daemon=True)     # it must not hold up an early end of the job
    probing.start()
    wait_for_vllm()
    folder = h.fetch_model(model)
    if folder is None:
        probing.join()
        finish(1, reason=f"no room on disk for the model {model['served_name']}")
    server = h.start_model(model, folder)
    done = 0
    try:
        probing.join()
        h.sweep("fork probe")
        write()

        # A real check for cents: hello-world with the replay agent, plain and then as a replay of its first step.
        hello, soon = probes["hello-world"], lambda minutes: time.time() + 60 * minutes
        run({"hello__b": (hello, None, 0, None)}, model, soon(8), soon(10))
        first = record("hello__b")
        if not first or not first["steps"]:
            finish(1, reason=f"the replay agent left no steps on hello-world: {h.judge(WORK / 'jobs' / LABEL / 'hello__b')}\n"
                             f"{h.tail(f'harbor-{LABEL}-hello__b.log', 25)}")
        run({"hello__k1": (hello, str(trial_file("hello__b", "agent", "steps.json")), 1, None)}, model, soon(8), soon(10))
        second = record("hello__k1") or {}
        outcomes = [h.judge(WORK / "jobs" / LABEL / n)["outcome"] for n in ("hello__b", "hello__k1")]
        report["hello_world"] = {"plain": outcomes[0], "plain_steps": len(first["steps"]), "plain_end": first["end"], "replay": outcomes[1],
                                 "replay_state_same": (second.get("replay") or {}).get("same")}
        say("hello-world with the replay agent:", report["hello_world"])
        if (second.get("replay") or {}).get("steps") != 1 or "infrastructure error" in outcomes:
            finish(1, reason=f"the replay of hello-world did not work: {report['hello_world']}\n{h.tail(f'harbor-{LABEL}-hello__k1.log', 25)}")

        # Test B. The backbones first, all at once.
        chosen, smoke_outcome, source = choose_tasks(model)
        room = max(1, int((cap - grace - time.time()) / 60 // float(JOB["minutes_per_task"])))
        chosen, report["task_source"] = chosen[:room], source
        say(f"tasks from {source}: {[(t, smoke_outcome[t]) for t in chosen]}; time for {room} tasks at {JOB['minutes_per_task']} minutes each")
        stop_new_at = cap - grace
        before = h.counters()
        runs = [run({f"{t}__b": (tblite / t, None, 0, None) for t in chosen}, model, stop_new_at, cap)]
        plan, names = {}, [f"{t}__b" for t in chosen]
        for t in chosen:
            row, steps = h.judge(WORK / "jobs" / LABEL / f"{t}__b"), record(f"{t}__b")
            entry = {"smoke_outcome": smoke_outcome[t], "backbone": {"outcome": row["outcome"], "cause": row.get("cause"), "steps": len(steps["steps"]) if steps else 0,
                                                                   "end": steps["end"] if steps else None, "agent_seconds": row.get("agent_seconds")}, "steps": {}}
            report["tasks"][t] = entry
            usable = row["outcome"] in ("passed", "agent failure") and steps and len(steps["steps"]) > 1
            entry["checkpoints"] = checkpoints(len(steps["steps"])) if usable else []
            say(f"backbone {t}: {entry['backbone']}, replay from steps {entry['checkpoints']}")
        for r in range(repeats):                             # one run per task and step, then the next round: a cut leaves even counts
            for t in chosen:
                for k in report["tasks"][t]["checkpoints"]:
                    plan[f"{t}__k{k:02d}_r{r}"] = (tblite / t, str(trial_file(f"{t}__b", "agent", "steps.json")), k, None)
        write()
        last_replay_start = stop_new_at - 60 * float(JOB.get("lesson_reserve_minutes", 0))     # the reserve keeps time for test C
        say(f"{len(plan)} replay runs; no replay starts after {time.strftime('%H:%M:%S', time.gmtime(last_replay_start))} UTC")
        if plan:
            runs.append(run(plan, model, last_replay_start, cap))

        def tally():
            for t in chosen:
                entry = report["tasks"][t]
                entry["steps"] = {k: cell([n for n in plan if n.startswith(f"{t}__k{k:02d}_r")]) for k in entry["checkpoints"]}
                entry["decisive_after_step"], entry["change"] = decisive(entry["steps"], entry["backbone"]["outcome"] == "passed")
                shown = ", ".join(f"step {k}: {c['passed']}/{c['measured']}" for k, c in entry["steps"].items())
                say(f"replays {t} (backbone {entry['backbone']['outcome']}, {entry['backbone']['steps']} steps): {shown} passed; "
                    f"the pass rate changes most after step {entry['decisive_after_step']} ({entry['change']})")
            cells = [c for t in chosen for c in report["tasks"][t]["steps"].values()]
            same, different, unknown = (sum(c[key] for c in cells) for key in ("replays_same", "replays_different", "replays_unknown"))
            report["replayed_states"] = {"same": same, "different": different, "not_compared": unknown,
                                         "different_rate": round(different / (same + different), 3) if same + different else None}
            say("replayed states against the backbone's hash at the same step:", report["replayed_states"])
        tally()
        names += list(plan)

        # Test C, only with time left: a lesson at the step before the drop, for each failed backbone.
        lessons = {}
        left = (cap - grace - time.time()) / 60
        if left >= float(JOB["lesson_minutes"]):
            for t in chosen:
                entry = report["tasks"][t]
                if entry["backbone"]["outcome"] == "agent failure" and entry["steps"]:
                    path = write_lesson(t, model, tblite)
                    if path:
                        k = entry["lesson_step"] = entry["decisive_after_step"] or 0     # no drop anywhere: the lesson goes to the start
                        lessons.update({f"{t}__k{k:02d}_L{r}": (tblite / t, str(trial_file(f"{t}__b", "agent", "steps.json")), k, str(path)) for r in range(repeats)})
            say(f"lessons: {len(lessons)} runs with a lesson, {left:.0f} minutes left")
            if lessons:
                runs.append(run(lessons, model, stop_new_at, cap))
                for t in chosen:
                    entry, mine = report["tasks"][t], [n for n in lessons if n.startswith(f"{t}__")]
                    if mine:
                        k, with_lesson = entry.pop("lesson_step"), cell(mine)
                        entry["lesson"] = {"step": k, "without": [entry["steps"][k]["passed"], entry["steps"][k]["measured"]],
                                           "with": [with_lesson["passed"], with_lesson["measured"]]}
                        say(f"lesson {t} at step {k}: without {entry['lesson']['without'][0]}/{entry['lesson']['without'][1]}, "
                            f"with {entry['lesson']['with'][0]}/{entry['lesson']['with'][1]} passed")
                names += list(lessons)
        else:
            say(f"lessons: not run, {left:.0f} minutes left and {JOB['lesson_minutes']} are needed")

        # One summary over every run of this job, with the same code as the smoke test.
        merged = {"started": {n: t for f in runs for n, t in f["started"].items()}, "ended": {n: t for f in runs for n, t in f["ended"].items()},
                  "stopped": [n for f in runs for n in f["stopped"]], "most_at_once": max(f["most_at_once"] for f in runs),
                  "gpu_peak_mib": max((f["gpu_peak_mib"] or 0) for f in runs) or None, "wall_seconds": sum(f["wall_seconds"] for f in runs),
                  "peak_declared": {k: max(f["peak_declared"][k] for f in runs) for k in runs[0]["peak_declared"]}}
        summary, _ = h.summarize(LABEL, names, merged, (before, h.counters()))
        report["run"] = summary
        h.tell(summary)
        done = summary["measured"]
        write()
    finally:
        h.stop_server(server)
        say(f"{model['served_name']}: vLLM stopped. The model stays on disk.")
        h.sweep("end of the job")
    finish(0 if done else 1, done)


# ---- self-check: the whole stage with stand-ins ----------------------------------------------------------------------------------------

STAND_IN_HARBOR = r'''#!{python}
"""Stand-in for harbor with the replay agent: it writes a trial folder and a steps file. The trial name says how the run ends."""
import json, os, pathlib, sys, time
sys.path.insert(0, {here!r})
os.environ["STAGE_JOB"] = {job!r}
import harbor_stage
args = sys.argv[1:]
value = lambda key: args[args.index(key) + 1]
options = dict(a.split("=", 1) for a in args if "=" in a and args[args.index(a) - 1] == "--ak")
assert value("-a") == "replay_agent:ReplayAgent" and os.environ["PYTHONPATH"] == {here!r} and options["model"] == "otagent-32b", args
name, jobs = value("--job-name"), value("-o")
task, kind = name.split("__")
time.sleep(1.0 if os.environ.get("FAKE_SLOW") and kind != "b" and task != "hello" else 0.2)
k = int(options.get("k", 0))
backbone_passes = task.endswith("pass") or task == "hello"
if kind == "b":
    reward, steps, replay = float(backbone_passes), 2 if task == "hello" else 8, None
else:
    old = json.loads(pathlib.Path(options["replay_path"]).read_text())["steps"]
    r, steps = int(kind[-1]), len(old)
    replay = {{"steps": k, "same": None if k == 0 else not (k == 4 and r == 3), "state": "x", "recorded_state": "x", "same_directory": True}} if k else None
    if "lesson_path" in options:
        assert pathlib.Path(options["lesson_path"]).read_text() == "a made-up lesson", options
        reward = 1.0
    elif backbone_passes:
        reward = float(task == "hello" or k >= 4 or r == 0)       # 1/4 from the early steps, 4/4 from step 4 on
    else:
        reward = float((k == 0 and r < 3) or (k == 2 and r < 2))     # 3/4, 2/4, then 0/4
harbor_stage.fake_trial(jobs, name, reward=reward, valid=True, turns=steps - k)
trial = pathlib.Path(jobs) / name / (name + "__abc")
(trial / "agent" / "steps.json").write_text(json.dumps({{"end": "done", "replay": replay, "steps": [
    {{"reply": "r", "command": "true", "observation": "o", "cwd": "/app", "state": "x"}}] * steps}}))
'''

STAND_IN_DAYTONA = r'''"""Stand-in for the Daytona client: sandboxes that can be forked, or a platform that refuses the fork."""
import os, types
REFUSE = os.environ.get("FAKE_DAYTONA_REFUSES") == "1"
MADE = []
class Refused(Exception):
    status_code = 403
class Sandbox:
    def __init__(self, counter=0, files=None):
        self.id, self.counter, self.files, self.deleted = "sb%d" % len(MADE), counter, dict(files or {{}}), False
        self.process = types.SimpleNamespace(exec=self.run)
        MADE.append(self)
    async def run(self, command, timeout=None):
        self.counter += 2
        if command.startswith("echo") and "only_" in command:
            self.files[command.split("/tmp/")[1].strip()] = "x"
        text = (str(self.counter) if "cat /tmp/counter" in command else "source" if "probe.txt" in command and "cat" in command
                else ("x" if "only_0" in self.files else "absent") if "only_0" in command else "hash1" if "sha256sum" in command else "started")
        return types.SimpleNamespace(result=text, exit_code=0)
    async def fork(self, name=None):
        if REFUSE:
            raise Refused("Forbidden: forking needs a higher tier")
        return Sandbox(self.counter, self.files)
    async def create_snapshot(self, name):
        if REFUSE:
            raise Refused("Forbidden: snapshots need a higher tier")
    async def stop(self): pass
    async def start(self): pass
    async def delete(self): self.deleted = True
class CreateSandboxFromSnapshotParams:
    def __init__(self, **options): self.options = options
class DaytonaConfig:
    def __init__(self, **options): self.options = options
class AsyncDaytona:
    def __init__(self, config=None):
        self.config, self.snapshot = config, types.SimpleNamespace(get=self.get_snapshot, delete=self.get_snapshot)
    async def create(self, params=None, timeout=None):
        if os.environ.get("FAKE_NO_VM_HERE") == "1" and params.options.get("snapshot") == "daytona-vm-small" and not self.config:
            raise Refused("Snapshot daytona-vm-small is not available in region eu")
        return Sandbox()
    async def get_snapshot(self, name): return name
    async def close(self): pass
'''


def self_check():
    import shutil, tempfile
    assert checkpoints(8) == [0, 2, 4, 6] and checkpoints(3) == [0, 1, 2] and checkpoints(1) == [0]
    half = lambda passed: {"passed": passed, "measured": 4}
    assert decisive({0: half(3), 2: half(2), 4: half(0), 6: half(0)}, False) == (2, -0.5), "a failed backbone: the largest drop"
    assert decisive({0: half(1), 2: half(1), 4: half(4)}, True) == (2, 0.75) and decisive({0: half(0)}, False) == (None, None)
    assert decisive({0: half(4), 5: half(4)}, False) == (5, -1.0), "all replays pass and the backbone failed: the last stretch decided"
    assert decisive({0: half(1), 2: half(4), 4: half(2)}, False) == (2, -0.5), "a rise does not count for a failed backbone; the first of two equal drops"
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        tasks = root / "set"
        names = ["t-a-fail", "t-b-pass", "t-c-pass", "t-d-fail", "t-e-fail", "t-f-fail"]
        for name in names:
            (tasks / name).mkdir(parents=True)
            (tasks / name / "task.toml").write_text("[agent]\ntimeout_sec = 900.0\n\n[verifier]\ntimeout_sec = 600.0\n\n[environment]\n")
            (tasks / name / "instruction.md").write_text("made-up task text")
        (root / "probes" / "hello-world").mkdir(parents=True)
        (root / "probes" / "hello-world" / "task.toml").write_text(h.PROBE["task.toml"])
        job = json.loads((HERE / "job.forks.json").read_text())
        job.update(tasks=names, max_hours=1, grace_minutes=0.02, release_seconds=0.1, vllm_port=8178, server_start_minutes=2, probe_minutes=0.5,
                   lesson_minutes=0.01, minutes_per_task=0.01, model="otagent-32b", smoke_job="smoke-check")
        for model in job["models"]:
            model.update(download_gb=0.001, start_minutes=0.001)
        (root / "job.json").write_text(json.dumps(job))
        (root / "bin" / "daytona").mkdir(parents=True)
        (root / "bin" / "daytona" / "__init__.py").write_text(STAND_IN_DAYTONA.format())
        (root / "bin" / "harbor").write_text(STAND_IN_HARBOR.format(python=sys.executable, here=str(HERE), job=str(root / "job.json")))
        (root / "bin" / "vllm").write_text(h.STAND_IN_VLLM.format(python=sys.executable).replace('"content": "OK"', '"content": "<think>x</think>a made-up lesson"'))
        for name in ("harbor", "vllm"):
            (root / "bin" / name).chmod(0o755)
        # The smoke job's trial folders, as they are on the container's disk: two short failures, one short pass, one long pass, one error.
        smoke, key = root / "work" / "smoke-check" / "jobs" / "otagent-32b", "dtn_made_up_key_456"
        for name, facts in (("t-a-fail", dict(reward=0.0, minutes=6)), ("t-b-pass", dict(reward=1.0, minutes=5)), ("t-c-pass", dict(reward=1.0, minutes=20)),
                            ("t-d-fail", dict(error="SandboxBuildFailedError")), ("t-e-fail", dict(reward=0.0, minutes=7)), ("t-f-fail", dict(reward=0.0, minutes=4))):
            h.fake_trial(smoke, name, valid="error" not in facts, **facts)
        env = {**os.environ, "STAGE_JOB": str(root / "job.json"), "STAGE_HOME": str(root / "home"), "STAGE_STAND_INS": str(root / "bin"),
               "STAGE_TASKS": str(tasks), "DAYTONA_API_KEY": key, "STAGE_OUT": str(root / "out"), "STAGE_WORK": str(root / "work" / "forks-check")}
        ran = subprocess.run([sys.executable, str(HERE / "run_stage.py")], env=env, capture_output=True, text=True, timeout=300)
        status = (root / "out" / "STATUS").read_text()
        print(status)
        assert ran.returncode == 0 and (root / "out" / "DONE").exists(), ran.stderr[-3000:]
        report = json.loads((root / "out" / "summary.json").read_text())
        assert list(report["tasks"]) == ["t-f-fail", "t-b-pass", "t-a-fail"], "shortest agent time first, failed and passed in turn, long and broken ones left out"
        failed, passed = report["tasks"]["t-f-fail"], report["tasks"]["t-b-pass"]
        assert failed["checkpoints"] == [0, 2, 4, 6], failed
        assert {k: (c["passed"], c["measured"]) for k, c in failed["steps"].items()} == {"0": (3, 4), "2": (2, 4), "4": (0, 4), "6": (0, 4)}, failed
        assert (failed["decisive_after_step"], failed["change"]) == (2, -0.5) and failed["lesson"] == {"step": 2, "without": [2, 4], "with": [4, 4]}, failed
        assert (passed["decisive_after_step"], passed["change"]) == (2, 0.75) and "lesson" not in passed, passed
        assert report["replayed_states"] == {"same": 33, "different": 3, "not_compared": 0, "different_rate": 0.083}, report["replayed_states"]
        assert report["hello_world"]["plain"] == "passed" and report["hello_world"]["replay"] == "passed" and report["exploratory"]
        probe_steps = report["fork_probe"]
        assert [s["ok"] for s in probe_steps["a1_hot_fork"]] == [True] * 6 and probe_steps["a1_hot_fork"][1]["process_alive"] and probe_steps["deleted_sandboxes"] == 8
        assert probe_steps["a1_hot_fork"][1]["went_on_from_fork_point"] and [s["ok"] for s in probe_steps["a2_cold_copy"]] == [True] * 4, probe_steps
        assert report["run"]["measured"] == 3 + 48 + 8 and "tasks from the results of smoke-check" in status and "lesson t-f-fail at step 2: without 2/4, with 4/4" in status
        served = b"".join(p.read_bytes() for p in (root / "out").rglob("*") if p.is_file() and p.suffix != ".gz")
        assert key.encode() not in served and b"a made-up lesson" not in served, "no key and no lesson text outside the archive"
        import tarfile
        with tarfile.open(root / "out" / "harbor_jobs.tar.gz") as archive:
            assert any(m.name.endswith("lessons/t-f-fail.txt") for m in archive), "the lesson is in the archive"

        # The platform refuses the fork, the smoke job left nothing, and the time runs out in the middle: the job still reports.
        shutil.rmtree(root / "work" / "smoke-check")
        (root / "job.json").write_text(json.dumps({**job, "max_hours": 10 / 3600, "grace_minutes": 0.01, "lesson_minutes": 30}))
        ran = subprocess.run([sys.executable, str(HERE / "run_stage.py")], capture_output=True, text=True, timeout=300,
                             env={**env, "STAGE_OUT": str(root / "out2"), "STAGE_WORK": str(root / "work" / "forks-check2"), "FAKE_DAYTONA_REFUSES": "1",
                                  "FAKE_SLOW": "1"})
        status, report = (root / "out2" / "STATUS").read_text(), json.loads((root / "out2" / "summary.json").read_text())
        print(status)
        refused = report["fork_probe"]["a1_hot_fork"][-1]
        assert refused["ok"] is False and refused["status"] == 403 and "higher tier" in refused["message"] and "REFUSED OR FAILED" in status, refused
        assert [s["ok"] for s in report["fork_probe"]["a2_cold_copy"]][:3] == [True, False, False], "both snapshot tries are recorded"
        assert "fallback: smoke-check has no usable result" in status and list(report["tasks"]) in (names[:1], names[:2]), report["task_source"]
        assert "lessons: not run" in status and "all sessions finished" in status.strip().splitlines()[-1], status[-400:]
        cells = [c for task in report["tasks"].values() for c in task["steps"].values()]
        assert cells and sum(c["measured"] for c in cells) < 4 * len(cells), "the time limit cut the replays, and the counts say so"
        assert report["run"]["stopped_by_the_time_limit"] + report["run"]["not_started"] > 0, report["run"]

        # Test A alone: the default region has no VM snapshot, the extra try in another region works. No model starts.
        (root / "job.json").write_text(json.dumps({**job, "probe_only": True, "probe_extra": {"targets": ["us"]}}))
        ran = subprocess.run([sys.executable, str(HERE / "run_stage.py")], capture_output=True, text=True, timeout=300,
                             env={**env, "STAGE_OUT": str(root / "out3"), "STAGE_WORK": str(root / "work" / "forks-check3"), "FAKE_NO_VM_HERE": "1"})
        status, report = (root / "out3" / "STATUS").read_text(), json.loads((root / "out3" / "summary.json").read_text())
        print(status)
        steps = report["fork_probe"]["a1_hot_fork"]
        assert ran.returncode == 0 and (root / "out3" / "DONE").exists() and not report["tasks"] and "starting vLLM" not in status, ran.stderr[-2000:]
        assert steps[0]["ok"] is False and "not available in region" in steps[0]["message"], steps[0]
        assert steps[1] == {**steps[1], "step": "create a VM sandbox from daytona-vm-small in region us", "ok": True} and steps[-1]["ok"], steps
    print("forks_stage self-check pass")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        self_check()
