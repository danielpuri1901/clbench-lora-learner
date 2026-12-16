"""Smoke test for a possible move from poker to terminal tasks: two open models on 20 fixed tasks through Harbor.

    python run_stage.py                  runs this file when job.json says "stage": "harbor-smoke" (same launch path as the poker stages)
    STAGE_JOB=job.harbor-smoke.json python3 harbor_stage.py --dry-run    prints the Harbor command of the job file; needs no GPU and no key
    python3 harbor_stage.py --self-check checks the summary code on a hand-made Harbor result folder, then plays the whole stage
                                         with stand-ins for harbor and vllm (about 20 seconds)

What runs in the container (public PyTorch image, no root, writes only under /tmp):
  1. Preflight, before any model download: the Daytona key is set; Harbor's hello-world task and one package-install task
     run with the oracle agent on Daytona and go through the same summary code. Any failure ends the stage with FAILED.
  2. Per model: download to /tmp, vllm serve on 127.0.0.1 only, one direct request, hello-world with terminus-2, then the fixed tasks.
     One Harbor process runs one task. This file starts a task only when the declared resources of all running tasks
     fit the limits of the Daytona account, so the number of sandboxes at once follows the tasks, not a fixed number.
  3. A summary per model as JSON and as STATUS lines: counts and times only.
Served over HTTP from /tmp/results: STATUS, logs/, summary*.json, harbor_jobs.tar.gz (trial folders: task text and model replies,
never for git), then DONE or FAILED. The Daytona key is never printed; every served file is searched for it.
"""
import io, json, os, re, shutil, signal, statistics, subprocess, sys, tarfile, threading, time, traceback, urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOB = json.loads(Path(os.environ.get("STAGE_JOB", HERE / "job.json")).read_text())
HOME, OUT = Path(os.environ.get("STAGE_HOME", "/tmp/home")), Path(os.environ.get("STAGE_OUT", "/tmp/results"))
WORK = Path(os.environ.get("STAGE_WORK", "/tmp/harbor"))    # private: tasks, Harbor's job folders, raw logs. Not served
STAND_INS = os.environ.get("STAGE_STAND_INS")                # a folder with stand-ins for harbor and vllm (self-check only)
CHAINED = os.environ.get("STAGE_CHAINED") == "1"             # started by chain.py: it serves the results, and this stage exits at its end
APP = os.environ.get("CONTAINER_APP_NAME", "memory-arms")
KEY = os.environ.get("DAYTONA_API_KEY", "")
EUR_PER_HOUR = 4.5
PORT = int(JOB.get("vllm_port", 8000))
START = time.time()
SCRUBBED = [0]                                               # files from which the key was removed, over the whole run
RUN = f"{APP}-{int(START)}"                                  # every sandbox of this run carries the label smoke_run=<this>
# Harbor's own table (models/trial/error_policy.py, v0.28.0): with these exceptions the agent ran and the reward counts.
AGENT_SIDE = {"NonZeroAgentExitCodeError", "AgentTimeoutError", "ContextWindowExceededError", "OutputTokenExceededError",
              "ContextLengthExceededError", "OutputLengthExceededError", "AgentSafetyRefusalError", "ContentPolicyViolationError"}
# Text that a failed fetch from the internet leaves in a terminal. Daytona restricts outbound traffic on this account's tier.
BLOCKED_FETCH = re.compile(rb"Could not resolve host|Temporary failure (in name resolution|resolving)|Network is unreachable|"
                           rb"Failed to establish a new connection|ERR_NAME_NOT_RESOLVED|EAI_AGAIN|ENETUNREACH|"
                           rb"Failed to fetch https?://|No matching distribution found", re.I)
PROBE = {  # a made-up task for the preflight: a package install while the image is built and one inside the sandbox
    "task.toml": 'schema_version = "1.4"\n\n[task]\nname = "smoke/package-probe"\nversion = "1.0.0"\n\n[verifier]\ntimeout_sec = 300.0\n\n'
                 '[agent]\ntimeout_sec = 120.0\n\n[environment]\nbuild_timeout_sec = 600.0\ncpus = 1\nmemory_mb = 1024\nstorage_mb = 3072\n',
    "instruction.md": "Write the text ok to the file /app/probe.txt.\n",
    "environment/Dockerfile": "FROM python:3.12-slim\nRUN pip install --no-cache-dir six==1.17.0\nWORKDIR /app\n",
    "solution/solve.sh": '#!/bin/bash\npython -c "import six" && echo ok > /app/probe.txt\n',
    "tests/test.sh": '#!/bin/bash\nif pip install --no-cache-dir pyyaml==6.0.2 && python -c "import yaml, six" && [ -f /app/probe.txt ]; then\n'
                     "  echo 1 > /logs/verifier/reward.txt\nelse\n  echo 0 > /logs/verifier/reward.txt\nfi\n",
}
HELLO_FILES = ("task.toml", "instruction.md", "environment/Dockerfile", "solution/solve.sh", "tests/test.sh", "tests/test_state.py")
SWEEP = '''  # runs in Harbor's Python, which has the Daytona client. Deletes only sandboxes with this run's label. Prints counts.
import asyncio, json, sys
from daytona import AsyncDaytona, ListSandboxesQuery
async def main():
    daytona, out = AsyncDaytona(), {"sandboxes_left": 0, "deleted": 0, "snapshots": None, "snapshot_gb": None}
    try:
        async for sandbox in daytona.list(ListSandboxesQuery(labels={"smoke_run": sys.argv[1]})):
            if (getattr(sandbox, "labels", None) or {}).get("smoke_run") != sys.argv[1]:
                continue                                     # never touch a sandbox that is not from this run
            out["sandboxes_left"] += 1
            try:
                await sandbox.delete()
                out["deleted"] += 1
            except Exception:
                pass
        try:                                                 # snapshots are reported, never deleted
            page = await daytona.snapshot.list()
            items = list(getattr(page, "items", page))
            out["snapshots"] = len(items)
            out["snapshot_gb"] = round(sum(float(getattr(item, "size", 0) or 0) for item in items), 1)
            out["snapshots_deleted"] = 0
            for item in items:                               # only snapshots that this run named after itself
                if str(getattr(item, "name", "")).startswith("probe-" + sys.argv[1]):
                    await daytona.snapshot.delete(item)
                    out["snapshots_deleted"] += 1
        except Exception as why:
            out["snapshot_error"] = type(why).__name__
    finally:
        try:
            await daytona.close()
        except Exception:
            pass
    print(json.dumps(out))
asyncio.run(main())
'''


def clean(text):
    """The same text without the Daytona key."""
    return text.replace(KEY, "<DAYTONA_API_KEY>") if KEY else text


def say(*parts):
    line = clean(f"{time.strftime('%H:%M:%S', time.gmtime())} {' '.join(str(p) for p in parts)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for target in [OUT / "STATUS"] + [Path(x) for x in [os.environ.get("STAGE_STATUS_ALSO")] if x]:    # the chain keeps one STATUS for all jobs
        with open(target, "a") as f:
            f.write(line + "\n")
    print(line, flush=True)


# ---- the fixed task list and the sandbox limits ------------------------------------------------------------------------------

def section(text, name):
    found = re.search(r"^\[%s\]\s*$(.*?)(?=^\[|\Z)" % re.escape(name), text, re.M | re.S)
    return found[1] if found else ""


def number(text, key):
    found = re.search(r"^%s\s*=\s*[\"']?([0-9.]+)\s*([GgMm]?)" % key, text, re.M)
    return (float(found[1]), found[2].upper()) if found else None


def needs(task_dir):
    """What one sandbox of this task takes from the account: cpus, GiB of memory, GiB of disk, and the task's time limits.
    Harbor passes declared values to Daytona (MB divided by 1024, rounded down). A value that is not declared is Daytona's default."""
    text = (Path(task_dir) / "task.toml").read_text()
    env, default = section(text, "environment"), JOB["sandbox_default"]

    def gb(new, old, fallback):                           # two tasks use the older keys memory = "1G" and storage = "1G"
        if number(env, new):
            return int(number(env, new)[0]) // 1024
        if number(env, old):
            value, unit = number(env, old)
            return value if unit == "G" else value / 1024
        return fallback

    cpus = number(env, "cpus")
    limit = lambda part: (number(section(text, part), "timeout_sec") or (0.0, ""))[0]
    return {"cpus": cpus[0] if cpus else default["cpus"], "memory_gb": gb("memory_mb", "memory", default["memory_gb"]),
            "disk_gb": gb("storage_mb", "storage", default["disk_gb"]), "agent_timeout": limit("agent"), "verifier_timeout": limit("verifier")}


def fits(need, used, limits):
    return all(used[k] + need[k] <= limits[k] for k in ("cpus", "memory_gb", "disk_gb"))


def pick_tasks(tblite):
    """(the fixed list, names left out, all needs). Rule: sorted names, without tasks that one sandbox of this account cannot hold,
    then every fifth name. No randomness."""
    every = {p.parent.name: needs(p.parent) for p in sorted(Path(tblite).glob("*/task.toml"))}
    too_big = sorted(n for n, need in every.items() if not fits(need, {"cpus": 0, "memory_gb": 0, "disk_gb": 0}, JOB["sandbox_max"]))
    names = sorted(n for n in every if n not in too_big)
    return names[::int(JOB["every_nth"])][:int(JOB["n_tasks"])], too_big, every


# ---- one Harbor process per task, started when the account has room ----------------------------------------------------------

def harbor_base(task_dir, jobs_dir, job_name):
    """One task as one Harbor job on Daytona, without the agent."""
    harbor = [f"{STAND_INS}/harbor"] if STAND_INS else [str(HOME / "venv-harbor/bin/harbor")]
    return harbor + ["run", "-p", str(task_dir), "-e", JOB["sandbox"], "-n", "1", "-k", "1", "-r", str(JOB["max_retries"]),
                     "--job-name", job_name, "-o", str(jobs_dir), "-y", "-q", "--ek", "labels=" + json.dumps({"smoke_run": RUN})]


def harbor_command(task_dir, jobs_dir, job_name, model):
    command = harbor_base(task_dir, jobs_dir, job_name)
    if model is None:
        return command + ["-a", "oracle"]
    kwargs = [f"api_base=http://127.0.0.1:{PORT}/v1", "model_info=" + json.dumps(JOB["model_info"], separators=(",", ":"))] + JOB["agent_kwargs"]
    return command + ["-a", JOB["agent"], "-m", f"hosted_vllm/{model['served_name']}", "--skip-credential-checks"] + [
        x for kw in kwargs for x in ("--ak", kw)]


def run_trials(label, tasks, model, stop_new_at, kill_at, command=None):
    """Run one Harbor process per task. tasks: {name: task folder}. Returns facts about the run; the results are on disk.
    command(name) gives the Harbor command of a trial when it is not the plain one (the fork stage passes agent options)."""
    jobs_dir, limits = WORK / "jobs" / label, JOB["sandbox_limits"]
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    need = {name: needs(folder) for name, folder in tasks.items()}
    pending, running, held = list(tasks), {}, []          # held: resources of a finished trial, kept a few seconds for Daytona to free them
    facts = {"started": {}, "ended": {}, "stopped": [], "not_started": [], "most_at_once": 0, "gpu_peak_mib": None,
             "peak_declared": {"cpus": 0, "memory_gb": 0, "disk_gb": 0}}
    began, told, ticks = time.time(), False, 0
    env = {**os.environ, "HARBOR_TELEMETRY": "off", "HOME": str(HOME), "HOSTED_VLLM_API_KEY": "local",    # the local server asks for no key
           "PYTHONPATH": str(HERE)}                       # Harbor imports replay_agent.py from this folder
    while pending or running:
        now = time.time()
        for name in [n for n, proc in running.items() if proc.poll() is not None]:
            running.pop(name)
            facts["ended"][name] = now
            held.append((now + float(JOB["release_seconds"]), need[name]))
        held = [h for h in held if h[0] > now]
        used = {k: sum(need[n][k] for n in running) + sum(h[1][k] for h in held) for k in ("cpus", "memory_gb", "disk_gb")}
        if now < stop_new_at:
            for name in list(pending):                    # first task in list order that fits
                if len(running) < int(limits["at_once"]) and fits(need[name], used, limits):
                    log = open(WORK / "logs" / f"harbor-{label}-{name}.log", "ab")
                    line = command(name) if command else harbor_command(tasks[name], jobs_dir, name, model)
                    running[name] = subprocess.Popen(line, stdout=log, stderr=subprocess.STDOUT, env=env)
                    pending.remove(name)
                    facts["started"][name] = now
                    used = {k: used[k] + need[name][k] for k in used}
            facts["most_at_once"] = max(facts["most_at_once"], len(running))
            facts["peak_declared"] = {k: max(facts["peak_declared"][k], used[k]) for k in used}
        elif pending:
            facts["not_started"], pending = pending, []
            say(f"{label}: time limit, {len(facts['not_started'])} tasks are not started, {len(running)} still run")
        if now > kill_at and running and not told:        # SIGTERM: Harbor cancels the trial and deletes its sandbox
            told = True
            facts["stopped"] = sorted(running)
            say(f"{label}: time limit, stopping {len(running)} running tasks")
            for proc in running.values():
                proc.send_signal(signal.SIGTERM)
        if now > kill_at + 120:
            for proc in running.values():
                proc.kill()
        ticks += 1
        if ticks % 15 == 0:                               # every 30 seconds
            mib = gpu_memory()
            if mib is not None:
                facts["gpu_peak_mib"] = max(facts["gpu_peak_mib"] or 0, mib)
        if ticks % 150 == 0:
            say(f"{label}: {len(facts['ended'])} of {len(tasks)} tasks ended, {len(running)} running, {len(pending)} waiting, gpu {gpu_memory()} MiB")
        time.sleep(0.2 if STAND_INS else 2)
    facts["wall_seconds"] = time.time() - began
    sweep(label)
    return facts


def sweep(label):
    """After a run: delete sandboxes of this run that are still there, and count the account's snapshots. Never fatal."""
    if STAND_INS:
        return
    try:
        out = subprocess.run([str(HOME / "venv-harbor/bin/python"), "-c", SWEEP, RUN], capture_output=True, text=True, timeout=300,
                             env={**os.environ, "HOME": str(HOME)})
        say(f"{label}: sandboxes of this run left after it, and snapshots in the account: {json.loads(out.stdout.strip().splitlines()[-1])}")
    except Exception as why:
        say(f"{label}: could not list the sandboxes of this run ({type(why).__name__}). Daytona deletes them 15 minutes after their last use.")


# ---- the summary: counts and times from Harbor's result files ------------------------------------------------------------------

def seconds(phase):
    """Length of a Harbor phase {"started_at", "finished_at"} in seconds, or None."""
    try:
        a, b = (datetime.fromisoformat(phase[k].replace("Z", "+00:00")) for k in ("started_at", "finished_at"))
        return (b - a).total_seconds()
    except (TypeError, KeyError, ValueError, AttributeError):
        return None


def saw_blocked_fetch(folder):
    return any(BLOCKED_FETCH.search(p.read_bytes()) for p in sorted(Path(folder).rglob("*")) if p.is_file() and p.stat().st_size < 50e6)


def judge(job_dir):
    """One task's outcome from <jobs>/<job name>/<trial name>/result.json. Numbers and names only, no task text."""
    results = sorted(Path(job_dir).glob("*/result.json"), key=lambda p: p.stat().st_mtime)
    if not results:
        return {"outcome": "no result"}
    try:
        trial_dir, r = results[-1].parent, json.loads(results[-1].read_text())
    except ValueError:                                    # a result file that was cut off while it was written
        return {"outcome": "no result"}
    error = (r.get("exception_info") or {}).get("exception_type")
    rewards = (r.get("verifier_result") or {}).get("rewards") or {}
    reward = rewards.get("reward", next(iter(rewards.values())) if len(rewards) == 1 else None)
    valid = r["reward_valid"] if "reward_valid" in r else bool(rewards) and (error is None or error in AGENT_SIDE)
    agent, meta = r.get("agent_result") or {}, (r.get("agent_result") or {}).get("metadata") or {}
    row = {"error": error, "reward": reward, "seconds": seconds(r), "setup_seconds": seconds(r.get("environment_setup")),
           "agent_setup_seconds": seconds(r.get("agent_setup")), "agent_seconds": seconds(r.get("agent_execution")),
           "verifier_seconds": seconds(r.get("verifier")), "turns": meta.get("n_episodes"),
           "model_seconds": sum(meta["api_request_times_msec"]) / 1000 if meta.get("api_request_times_msec") else None,
           "tokens_in": agent.get("n_input_tokens"), "tokens_out": agent.get("n_output_tokens")}
    if error == "CancelledError":
        return {**row, "outcome": "stopped"}
    if not valid or reward is None:
        return {**row, "outcome": "infrastructure error", "cause": error or "no reward"}
    if reward >= 1:
        return {**row, "outcome": "passed"}
    for part, cause in (("verifier", "blocked fetch in the verifier"), ("agent", "blocked fetch in agent steps")):
        if (trial_dir / part).is_dir() and saw_blocked_fetch(trial_dir / part):   # restricted egress, not the model
            return {**row, "outcome": "infrastructure error", "cause": cause}
    return {**row, "outcome": "agent failure", "cause": error or "wrong result"}


def mean(values, digits=1, scale=1.0):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values) / scale, digits) if values else None


def summarize(label, tasks, facts, counters=None, project=False):
    """The numbers of one run. tasks: the names in list order. counters: vLLM token counters (before, after) or None."""
    jobs_dir, rows = WORK / "jobs" / label, {}
    for name in tasks:
        row = judge(jobs_dir / name) if name in facts["started"] else {"outcome": "not started"}
        if row["outcome"] in ("no result", "stopped") and name in facts["stopped"]:
            row = {**row, "outcome": "stopped by the time limit"}
        elif row["outcome"] in ("no result", "stopped"):
            row = {**row, "outcome": "infrastructure error", "cause": "Harbor left no result" if row["outcome"] == "no result" else "CancelledError"}
        rows[name] = row
    count = lambda outcome: sum(r["outcome"] == outcome for r in rows.values())
    measured = [r for r in rows.values() if r["outcome"] in ("passed", "agent failure")]
    causes = lambda outcome: {c: sum(r.get("cause") == c for r in rows.values() if r["outcome"] == outcome)
                              for c in sorted({r.get("cause") for r in rows.values() if r["outcome"] == outcome})}
    minutes = [r["seconds"] / 60 for r in measured if r.get("seconds") is not None]
    busy = sum(facts["ended"].get(n, START) - t for n, t in facts["started"].items() if n in facts["ended"])
    wall = facts["wall_seconds"]
    out = {"label": label, "tasks_listed": len(tasks), "tasks_started": len(facts["started"]), "passed": count("passed"),
           "agent_failures": count("agent failure"), "agent_failure_causes": causes("agent failure"),
           "infrastructure_errors": count("infrastructure error"), "infrastructure_error_causes": causes("infrastructure error"),
           "stopped_by_the_time_limit": count("stopped by the time limit"), "not_started": count("not started"),
           "measured": len(measured), "pass_rate": round(count("passed") / len(measured), 3) if measured else None,
           "minutes_per_task_mean": mean(minutes, 2), "minutes_per_task_median": round(statistics.median(minutes), 2) if minutes else None,
           "minutes_sandbox_setup_mean": mean([r.get("setup_seconds") for r in measured], 2, 60),
           "minutes_agent_mean": mean([r.get("agent_seconds") for r in measured], 2, 60),
           "minutes_waiting_for_the_model_mean": mean([r.get("model_seconds") for r in measured], 2, 60),
           "minutes_verifier_mean": mean([r.get("verifier_seconds") for r in measured], 2, 60),
           "turns_per_task_mean": mean([r.get("turns") for r in measured]),
           "turns_per_task_median": statistics.median([r["turns"] for r in measured if r.get("turns") is not None] or [0]) or None,
           "tokens_in": sum(r.get("tokens_in") or 0 for r in rows.values()) or None,
           "tokens_out": sum(r.get("tokens_out") or 0 for r in rows.values()) or None,
           "most_sandboxes_at_once": facts["most_at_once"], "mean_sandboxes_at_once": round(busy / wall, 2) if wall else None,
           "peak_declared_use": facts.get("peak_declared"),
           "gpu_peak_mib": facts["gpu_peak_mib"], "wall_minutes": round(wall / 60, 1),
           # per task, for a later second pass: the sandbox setup time here is the time on first use (the image is built)
           "per_task": {n: {"outcome": r["outcome"], "cause": r.get("cause"), "sandbox_setup_seconds": r.get("setup_seconds"),
                            "seconds": r.get("seconds"), "turns": r.get("turns")} for n, r in rows.items()}}
    if counters and None not in counters[0] + counters[1]:
        made = counters[1][1] - counters[0][1]
        out.update(server_tokens_in=counters[1][0] - counters[0][0], server_tokens_out=made,
                   server_tokens_out_per_second=round(made / wall, 1) if wall else None)
    ended = len(measured) + out["infrastructure_errors"]
    if ended and project:
        hours = wall / ended * 100 / 3600                 # the same account limits and the same mix of tasks
        out.update(projected_hours_100_tasks=round(hours, 1), projected_eur_100_tasks=round(hours * EUR_PER_HOUR))
    return out, rows


def tell(s):
    say(f"summary {s['label']}: {s['tasks_started']} of {s['tasks_listed']} tasks started, {s['passed']} passed, "
        f"{s['agent_failures']} agent failures {s['agent_failure_causes']}, {s['infrastructure_errors']} infrastructure errors "
        f"{s['infrastructure_error_causes']}, {s['stopped_by_the_time_limit']} stopped by the time limit, {s['not_started']} not started")
    say(f"summary {s['label']}: pass rate {s['pass_rate']} over {s['measured']} measured tasks; minutes per task mean "
        f"{s['minutes_per_task_mean']}, median {s['minutes_per_task_median']} (sandbox setup {s['minutes_sandbox_setup_mean']}, agent "
        f"{s['minutes_agent_mean']} of which waiting for the model {s['minutes_waiting_for_the_model_mean']}, verifier {s['minutes_verifier_mean']})")
    say(f"summary {s['label']}: turns per task mean {s['turns_per_task_mean']}, median {s['turns_per_task_median']}; tokens in {s['tokens_in']}, "
        f"out {s['tokens_out']}; server tokens out per second {s.get('server_tokens_out_per_second')}; sandboxes at once: most "
        f"{s['most_sandboxes_at_once']}, mean {s['mean_sandboxes_at_once']}, peak declared use {s['peak_declared_use']}; "
        f"gpu peak {s['gpu_peak_mib']} MiB; wall {s['wall_minutes']} minutes")
    if "projected_hours_100_tasks" in s:
        say(f"projection {s['label']}: 100 tasks would take about {s['projected_hours_100_tasks']} hours")
        say(f"projection {s['label']}: 100 tasks would cost about {s['projected_eur_100_tasks']} EUR at {EUR_PER_HOUR} EUR per hour")


# ---- what is served: nothing with the key ---------------------------------------------------------------------------------------

def scrub(folder):
    """Replace the key in every file under the folder. Returns how many files held it."""
    hits = 0
    for path in Path(folder).rglob("*"):
        if path.is_file() and not path.is_symlink() and KEY:
            data = path.read_bytes()
            if KEY.encode() in data:
                path.write_bytes(data.replace(KEY.encode(), b"<DAYTONA_API_KEY>"))
                hits += 1
    return hits


def publish():
    """Copy logs and the trial folders to the served folder, without the key. Returns (files that held the key so far, archive MB)."""
    SCRUBBED[0] += scrub(WORK / "logs") + scrub(WORK / "jobs") if WORK.exists() else 0
    if (WORK / "logs").exists():
        shutil.copytree(WORK / "logs", OUT / "logs", dirs_exist_ok=True)
    size = 0.0
    if (WORK / "jobs").exists():
        with tarfile.open(OUT / "harbor_jobs.tar.gz.part", "w:gz") as archive:
            archive.add(WORK / "jobs", arcname="jobs")
        os.replace(OUT / "harbor_jobs.tar.gz.part", OUT / "harbor_jobs.tar.gz")
        size = (OUT / "harbor_jobs.tar.gz").stat().st_size / 1e6
    return SCRUBBED[0], size


def served_files_with_key():
    """Search every served file, and every member of the archive, for the key."""
    found = []
    for path in OUT.rglob("*"):
        if not path.is_file() or not KEY:
            continue
        if path.name == "harbor_jobs.tar.gz":
            with tarfile.open(path) as archive:
                found += [f"{path.name}:{m.name}" for m in archive if m.isfile() and KEY.encode() in archive.extractfile(m).read()]
        elif KEY.encode() in path.read_bytes():
            found.append(path.name)
    return found


class Stop(Exception):
    """The stage is over: how many runs failed, how many tasks were measured, and the reason when it ended early."""


def finish(failed, done=0, reason=None):
    raise Stop(failed, done, reason)


def close(failed, done=0, reason=None):
    """The last lines of every run, also of a failed one, so that a watcher of STATUS always sees the end. Returns the exit code."""
    if reason:
        say("FAILED:", reason)
    try:
        hits, size = publish()
        say(f"packed the trial folders: {size:.1f} MB, the key was removed from {hits} files")
        leaks = served_files_with_key()
        say(f"key check: {len(leaks)} served files hold the key")
        if leaks:                                         # never serve it: the archive and the logs go, STATUS stays
            failed += 1
            shutil.rmtree(OUT / "logs", ignore_errors=True)
            (OUT / "harbor_jobs.tar.gz").unlink(missing_ok=True)
    except Exception as why:
        say(f"could not pack: {type(why).__name__}: {why}")
    say(f"hours since start: {(time.time() - START) / 3600:.2f}")
    say(f"all sessions finished: {done} done, {failed + bool(reason)} failed")
    (OUT / ("FAILED" if failed or reason else "DONE")).touch()
    return 1 if failed or reason else 0


# ---- the machine: installs, downloads, the model server ---------------------------------------------------------------------------

def gpu_memory():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return int(out.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def sh(command, log, env=None):
    """Run a command with its output in a private log. Returns the exit code. The command never gets the Daytona key."""
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in (env or os.environ).items() if k != "DAYTONA_API_KEY"}
    with open(WORK / "logs" / log, "ab") as f:
        return subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=env).returncode


def tail(log, lines=15):
    path = WORK / "logs" / log
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:]) if path.exists() else "(no log)"


def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=180).read()


def install(venv, package, extra=()):
    python, marker = str(HOME / venv / "bin/python"), HOME / venv / ".installed"
    if marker.exists() and marker.read_text() == package:    # an earlier job in this container installed it
        return 0
    shutil.rmtree(HOME / venv, ignore_errors=True)
    code = sh(["uv", "venv", "-q", "--python", JOB["pins"]["python"], str(HOME / venv)], f"install-{venv}.log") or \
        sh(["uv", "pip", "install", "-q", "--python", python, package, *extra], f"install-{venv}.log")
    sh(["uv", "pip", "freeze", "--python", python], f"versions-{venv}.txt")
    if code == 0:
        marker.write_text(package)
    return code


def make_room(folder, need_gb):
    """Models stay on disk for later jobs. Remove other models, oldest first, only when this one does not fit."""
    for other in sorted((p for p in folder.parent.glob("*") if p != folder), key=lambda p: p.stat().st_mtime):
        if shutil.disk_usage(HOME).free / 1e9 >= need_gb:
            break
        say(f"removing the model {other.name} from disk to make room")
        shutil.rmtree(other, ignore_errors=True)


def get_tasks():
    """Download the tasks with Python (the image has no git): hello-world from Harbor's tag, the task set from its fixed commit."""
    tasks = WORK / "tasks"
    for name, files in (("hello-world", {f: None for f in HELLO_FILES}), ("package-probe", PROBE)):
        for file, text in files.items():
            target = tasks / name / file
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode() if text is not None else fetch(
                f"https://raw.githubusercontent.com/harbor-framework/harbor/{JOB['pins']['harbor_tag']}/examples/tasks/hello-world/{file}"))
            if file.endswith(".sh"):
                target.chmod(0o755)
    commit = JOB["dataset"]["commit"]
    archive = tarfile.open(fileobj=io.BytesIO(fetch(f"{JOB['dataset']['repo']}/archive/{commit}.tar.gz")))
    archive.extractall(WORK / "tblite", **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    return next(p for p in (WORK / "tblite").iterdir() if p.is_dir())


def counters():
    """vLLM's running totals (prompt tokens, generated tokens), or (None, None)."""
    try:
        text = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10).read().decode()
        total = lambda name: sum(float(x) for x in re.findall(r"^vllm[:_]%s_tokens_total(?:\{[^}]*\})? ([0-9.e+]+)$" % name, text, re.M))
        return int(total("prompt")), int(total("generation"))
    except (OSError, ValueError):
        return None, None


def serve(model, folder):
    """Start vLLM for one model, bound to this machine only. Returns the process when /health answers, or None."""
    command = [f"{STAND_INS}/vllm"] if STAND_INS else [str(HOME / "venv-vllm/bin/vllm")]
    command += ["serve", str(folder), "--host", "127.0.0.1", "--port", str(PORT), "--served-model-name", model["served_name"],
                "--dtype", "bfloat16", "--max-model-len", str(JOB["model_info"]["max_input_tokens"])] + JOB["vllm_args"]
    env = {k: v for k, v in os.environ.items() if k != "DAYTONA_API_KEY"}
    log = open(WORK / "logs" / f"vllm-{model['served_name']}.log", "ab")
    proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env={**env, "HF_HUB_OFFLINE": "1", "HOME": str(HOME)},
                            start_new_session=True)       # its own process group: vLLM starts helper processes that hold GPU memory
    for _ in range(int(float(JOB["server_start_minutes"]) * 60 / 5)):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            return proc
        except OSError:
            if proc.poll() is not None:
                return None
            time.sleep(0.2 if STAND_INS else 5)
    stop_server(proc)
    return None


def stop_server(proc):
    """Stop vLLM and its helper processes, so that the GPU memory is free for the next model."""
    for sign in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sign)
            proc.wait(60)
            return
        except (ProcessLookupError, PermissionError):
            return
        except subprocess.TimeoutExpired:
            continue


def one_request(model):
    """One direct chat request. Returns (prompt tokens, generated tokens, seconds). The reply text is not kept."""
    body = json.dumps({"model": model["served_name"], "max_tokens": 200,
                       "messages": [{"role": "user", "content": "Reply with the single word OK."}]}).encode()
    started = time.time()
    reply = json.load(urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=300))
    return reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"], time.time() - started


def plan_lines(chosen, too_big, every):
    limits = JOB["sandbox_limits"]
    total = lambda key: sum(every[n][key] for n in chosen)
    worst = max(total(k) / limits[k] for k in ("cpus", "memory_gb", "disk_gb"))
    return [f"tasks: {len(every)} in the set, {len(too_big)} left out because one sandbox cannot hold them {too_big}, {len(chosen)} chosen",
            f"chosen tasks need in total {total('cpus'):g} cpus, {total('memory_gb'):g} GiB memory, {total('disk_gb'):g} GiB disk; the account "
            f"allows {limits['cpus']} cpus, {limits['memory_gb']} GiB, {limits['disk_gb']} GiB at once: about {len(chosen) / worst:.1f} sandboxes at once",
            f"agent time limits of the chosen tasks: {total('agent_timeout') / 3600:.1f} hours in total, the longest {max(every[n]['agent_timeout'] for n in chosen) / 60:.0f} minutes"]


def run():
    """Entry point, also for run_stage.py. Every end goes through close(); then the results are served until the app is stopped."""
    if "--dry-run" in sys.argv:
        print(f"stage {JOB['stage']}: models {[m['repo'] for m in JOB['models']]}, {len(JOB['tasks'])} fixed tasks, cap {JOB['max_hours']} hours")
        print(" ".join(harbor_command("<task folder>", "<jobs folder>", "<task>", JOB["models"][0])))
        return
    try:
        if JOB["stage"] == "harbor-forks":                # the replay stage shares this file's parts and its ending
            import forks_stage
            forks_stage.main()
        else:
            main()
    except Stop as stop:
        code = close(*stop.args)
    except Exception as why:                              # a fault of this file must still end with the usual last line
        code = close(1, 0, f"the stage code failed: {type(why).__name__}: {why}\n{traceback.format_exc()[-1500:]}")
    if STAND_INS or CHAINED:
        raise SystemExit(code)
    while True:                                           # started alone: keep serving the results until the app is stopped
        time.sleep(3600)


def prepare(cap):
    """The start of every Harbor stage: first lines, the key check, the installs and the tasks.
    Returns (task set folder, the two preflight tasks, a function that waits for the vLLM install)."""
    for folder in (HOME, OUT / "logs", WORK / "logs"):
        folder.mkdir(parents=True, exist_ok=True)
    os.environ.update(HOME=str(HOME), PATH=f"{HOME}/.local/bin:{os.environ['PATH']}", PYTHONUNBUFFERED="1", HF_HOME=str(HOME / "hf"))
    if not STAND_INS and not CHAINED:
        subprocess.Popen([sys.executable, "-m", "http.server", "8080", "--directory", str(OUT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    say(f"start app={APP} stage={JOB['stage']} models={[m['served_name'] for m in JOB['models']]} tasks={len(JOB['tasks'])} "
        f"max_hours={JOB['max_hours']} everything ends by {time.strftime('%H:%M', time.gmtime(cap))} UTC")
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        gpu = "no nvidia-smi"
    say("gpu:", gpu or "no GPU")
    say(f"disk: {shutil.disk_usage(HOME).free / 1e9:.0f} GB free under {HOME}")
    if not KEY:
        finish(0, reason="DAYTONA_API_KEY is not set in the container. Nothing was installed or downloaded.")
    say("preflight: the Daytona key is set (it is never printed)")

    vllm_install, thread = {}, None
    if not STAND_INS:
        say("install: uv, then Harbor and vLLM side by side", JOB["pins"])
        if sh([sys.executable, "-m", "pip", "install", "-q", "--user", "--break-system-packages", JOB["pins"]["uv"]], "install-uv.log"):
            finish(0, reason=f"pip install uv failed:\n{tail('install-uv.log')}")
        sh(["uv", "python", "install", JOB["pins"]["python"]], "install-uv.log")      # once, before the two installs that run side by side
        thread = threading.Thread(target=lambda: vllm_install.update(code=install("venv-vllm", JOB["pins"]["vllm"], JOB["pins"]["vllm_install_args"])))
        thread.start()
        if install("venv-harbor", JOB["pins"]["harbor"]):
            finish(0, reason=f"the Harbor install failed:\n{tail('install-venv-harbor.log')}")
        version = subprocess.run([str(HOME / "venv-harbor/bin/harbor"), "--version"], capture_output=True, text=True).stdout.strip()
        say("harbor installed:", version[:80])
    try:
        tblite = Path(os.environ["STAGE_TASKS"]) if STAND_INS else get_tasks()
    except Exception as why:
        finish(0, reason=f"could not download the tasks: {type(why).__name__}: {why}")
    probes = {name: (Path(os.environ["STAGE_TASKS"]).parent / "probes" / name if STAND_INS else WORK / "tasks" / name)
              for name in ("hello-world", "package-probe")}

    def wait_for_vllm():
        if thread is None:
            return
        thread.join()
        if vllm_install.get("code"):
            finish(0, reason=f"the vLLM install failed:\n{tail('install-venv-vllm.log')}")
        versions = subprocess.run([str(HOME / "venv-vllm/bin/python"), "-c", "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, "
                                   "'cuda', torch.version.cuda, 'gpu visible', torch.cuda.is_available())"], capture_output=True, text=True)
        say("vllm installed:", (versions.stdout.strip() or versions.stderr.strip()[-300:]))

    return tblite, probes, wait_for_vllm


def fetch_model(model, failed=0, done=0):
    """The model's folder on disk, downloaded when it is not there. None when the disk has no room for it."""
    name, folder = model["served_name"], HOME / "models" / model["served_name"]
    began = time.time()
    if (folder / ".complete").exists():
        say(f"{name}: the model is on disk from an earlier job")
    else:
        folder.parent.mkdir(parents=True, exist_ok=True)
        make_room(folder, float(model["download_gb"]) + 5)
        free = shutil.disk_usage(HOME).free / 1e9
        if free < float(model["download_gb"]) + 5:
            say(f"{name}: skipped, {free:.0f} GB of disk are free and the model needs {model['download_gb']} GB")
            return None
        say(f"{name}: download {model['repo']} at {model['revision'][:12]}, {model['download_gb']} GB")
        if STAND_INS:
            folder.mkdir(parents=True, exist_ok=True)
        elif sh([str(HOME / "venv-vllm/bin/python"), "-c", "import sys; from huggingface_hub import snapshot_download; "
                 "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])", model["repo"], model["revision"],
                 str(folder)], f"download-{name}.log"):
            finish(failed, done, reason=f"{name}: the download failed:\n{tail(f'download-{name}.log')}")
        (folder / ".complete").touch()
    say(f"{name}: on disk after {(time.time() - began) / 60:.1f} minutes, starting vLLM on 127.0.0.1:{PORT}")
    return folder


def start_model(model, folder, failed=0, done=0):
    """vLLM for this model, checked with one direct request. Ends the stage when it does not come up."""
    name, began = model["served_name"], time.time()
    server = serve(model, folder)
    if server is None:
        finish(failed, done, reason=f"{name}: vLLM did not start:\n{tail(f'vllm-{name}.log', 25)}")
    say(f"{name}: vLLM ready after {(time.time() - began) / 60:.1f} minutes, gpu memory {gpu_memory()} MiB")
    try:
        asked, made, took = one_request(model)
        say(f"{name}: direct request ok, {asked} tokens in, {made} out, {took:.1f} s")
    except Exception as why:
        stop_server(server)
        finish(failed, done, reason=f"{name}: vLLM does not answer a chat request: {type(why).__name__}: {why}\n{tail(f'vllm-{name}.log')}")
    return server


def main():
    cap = min(START + 3600 * float(JOB["max_hours"]), float(os.environ.get("STAGE_DEADLINE", "inf")))     # the chain's deadline also holds
    grace = 60 * float(JOB["grace_minutes"])
    tblite, probes, wait_for_vllm = prepare(cap)
    chosen, too_big, every = pick_tasks(tblite)
    for line in plan_lines(chosen, too_big, every):
        say(line)
    if chosen != JOB["tasks"]:
        finish(0, reason=f"the task list of the job file is not what the rule gives for this task set. The rule gives: {chosen}")

    # Preflight on Daytona with the oracle agent: sandbox access, a package install in the build and in the sandbox, result parsing.
    facts = run_trials("preflight", probes, None, time.time() + 900, time.time() + 1200)
    summary, rows = summarize("preflight", list(probes), facts)
    tell(summary)
    report = {"job": {k: v for k, v in JOB.items() if k != "apps"}, "tasks_left_out": too_big, "preflight": summary, "models": []}
    (OUT / "summary.json").write_text(json.dumps(report, indent=1))
    if summary["passed"] != len(probes):
        shown = "\n".join(f"--- {name}: {rows[name]}\n{tail(f'harbor-preflight-{name}.log')}" for name in probes if rows[name]["outcome"] != "passed")
        finish(0, reason=f"the preflight on Daytona did not pass. No model was downloaded.\n{shown}")
    say("preflight: Daytona sandboxes work, packages install, results parse")
    wait_for_vllm()

    done = failed = 0
    for model in JOB["models"]:
        name = model["served_name"]
        left = cap - grace - time.time()
        if left < 60 * float(JOB["least_run_minutes"]) + 60 * float(model["start_minutes"]):
            say(f"{name}: skipped, {left / 60:.0f} minutes are left before the cap and the model needs {model['start_minutes']} to start")
            failed += 1
            continue
        folder = fetch_model(model, failed, done)
        if folder is None:
            failed += 1
            continue
        server = start_model(model, folder, failed, done)
        try:
            # The same path as the real tasks, on one trivial task: Harbor, terminus-2, LiteLLM, the local server, a sandbox.
            facts = run_trials(f"{name}-hello", {"hello-world": probes["hello-world"]}, model, time.time() + 900, time.time() + 1200)
            hello, rows = summarize(f"{name}-hello", ["hello-world"], facts)
            tell(hello)
            if hello["measured"] != 1:
                finish(failed, done, reason=f"{name}: terminus-2 could not run hello-world with the local model: {rows['hello-world']}\n"
                                            f"{tail(f'harbor-{name}-hello-hello-world.log', 25)}")
            stop_new_at = min(time.time() + 60 * float(model["run_minutes"]), cap) - grace
            say(f"{name}: running {len(chosen)} tasks; no task starts after {time.strftime('%H:%M:%S', time.gmtime(stop_new_at))} UTC, "
                f"running tasks are stopped {JOB['grace_minutes']} minutes later")
            before = counters()
            facts = run_trials(name, {t: tblite / t for t in chosen}, model, stop_new_at, stop_new_at + grace)
            summary, _ = summarize(name, chosen, facts, (before, counters()), project=True)
            summary.update(model=model["repo"], revision=model["revision"], hello_world=hello["passed"] == 1)
            tell(summary)
            report["models"].append(summary)
            (OUT / "summary.json").write_text(json.dumps(report, indent=1))
            (OUT / f"summary_{name}.json").write_text(json.dumps(summary, indent=1))
            done += summary["measured"]
            failed += summary["measured"] == 0
        finally:
            stop_server(server)
            say(f"{name}: vLLM stopped, gpu memory {gpu_memory()} MiB. The model stays on disk for later jobs.")
        try:                                                 # a copy during the run is not empty
            say("packed the trial folders so far: %.1f MB" % publish()[1])
        except Exception as why:
            say(f"could not pack: {type(why).__name__}: {why}")
    finish(failed, done)


# ---- self-check: a hand-made Harbor result folder, then the whole stage with stand-ins ---------------------------------------------

def fake_trial(jobs_dir, name, reward=None, error=None, valid=None, verifier_text="", agent_text="", minutes=10.0, turns=20):
    """Write <jobs>/<name>/<name>__abc/result.json as Harbor v0.28.0 does (models/trial/result.py), with made-up values."""
    trial = Path(jobs_dir) / name / f"{name}__abc"
    for part in ("agent", "verifier"):
        (trial / part).mkdir(parents=True, exist_ok=True)
    stamp = lambda offset: datetime.fromtimestamp(1.8e9 + offset).astimezone().isoformat()
    result = {"schema_version": 1, "id": "0", "task_name": name, "trial_name": trial.name, "trial_uri": "file://x", "task_id": {"path": "x"},
              "source": None, "task_checksum": "0", "config": {"environment": {"env": {"DAYTONA_API_KEY": os.environ.get("DAYTONA_API_KEY", "")}}},
              "agent_info": {"name": "terminus-2", "version": "2.0.0", "model_info": {"name": "m", "provider": "hosted_vllm"}},
              "agent_result": {"n_input_tokens": 1000 * turns, "n_cache_tokens": 0, "n_output_tokens": 100 * turns, "cost_usd": None,
                               "metadata": {"n_episodes": turns, "api_request_times_msec": [3000.0] * turns, "summarization_count": 0}},
              "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
              "exception_info": {"exception_type": error, "exception_message": "made up", "exception_traceback": "", "occurred_at": stamp(0),
                                 "policy": {}} if error else None,
              "started_at": stamp(0), "finished_at": stamp(60 * minutes),
              "environment_setup": {"started_at": stamp(0), "finished_at": stamp(90)}, "agent_setup": {"started_at": stamp(90), "finished_at": stamp(100)},
              "agent_execution": {"started_at": stamp(100), "finished_at": stamp(60 * minutes - 60)},
              "verifier": {"started_at": stamp(60 * minutes - 60), "finished_at": stamp(60 * minutes)}, "step_results": None}
    if valid is not None:
        result["reward_valid"] = valid
    (trial / "result.json").write_text(json.dumps(result))
    (trial / "config.json").write_text(json.dumps(result["config"]))
    (trial / "verifier" / "test-stdout.txt").write_text(verifier_text)
    (trial / "agent" / "trajectory.json").write_text(json.dumps({"steps": [{"observation": agent_text}]}))


STAND_IN_HARBOR = r'''#!{python}
"""Stand-in for the harbor command: it writes one trial folder as Harbor does. The task name says how the trial ends."""
import json, os, signal, sys, time
sys.path.insert(0, {here!r})
os.environ["STAGE_JOB"] = {job!r}
import harbor_stage
args = sys.argv[1:]
value = lambda key: args[args.index(key) + 1]
assert args[0] == "run" and os.environ.get("DAYTONA_API_KEY") and os.environ.get("HARBOR_TELEMETRY") == "off", "key and telemetry setting"
assert value("-e") == "daytona" and value("-n") == "1" and value("-k") == "1" and "-y" in args
name, jobs, agent = value("--job-name"), value("-o"), value("-a")
if agent != "oracle":
    assert value("-m").startswith("hosted_vllm/") and any(a.startswith("api_base=http://127.0.0.1:") for a in args), args
    assert json.loads(next(a for a in args if a.startswith("model_info=")).split("=", 1)[1])["max_input_tokens"] == 32768
kind = name.split("-")[-1]
if kind == "slow":
    signal.signal(signal.SIGTERM, lambda *_: (harbor_stage.fake_trial(jobs, name, error="CancelledError", valid=False), sys.exit(130)))
    time.sleep(60)
time.sleep(0.3)
print("the stand-in prints the key to its log:", os.environ["DAYTONA_API_KEY"])
if kind == "crash":
    sys.exit(2)
harbor_stage.fake_trial(jobs, name, **{{
    "fail": dict(reward=0.0, valid=True), "timeout": dict(reward=0.0, error="AgentTimeoutError", valid=True, minutes=15.0),
    "infra": dict(error="SandboxBuildFailedError", valid=False), "egress": dict(reward=0.0, valid=True, verifier_text="curl: (6) Could not resolve host: x"),
    "noproxy": dict(reward=0.0, valid=True, agent_text="Temporary failure in name resolution")}}.get(kind, dict(reward=1.0, valid=True)))
'''

STAND_IN_VLLM = r'''#!{python}
"""Stand-in for vllm serve: /health, /metrics and one chat route, on 127.0.0.1 only."""
import http.server, json, os, sys
args = sys.argv[1:]
assert args[0] == "serve" and args[args.index("--host") + 1] == "127.0.0.1" and "DAYTONA_API_KEY" not in os.environ, "local only, no key"
calls = [0]
class Handler(http.server.BaseHTTPRequestHandler):
    def reply(self, text):
        self.send_response(200); self.end_headers(); self.wfile.write(text.encode())
    def do_GET(self):
        calls[0] += 1
        self.reply('vllm:prompt_tokens_total{{model_name="m"}} %d\nvllm:generation_tokens_total{{model_name="m"}} %d\n' % (5000 * calls[0], 700 * calls[0])
                   if self.path == "/metrics" else "ok")
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply(json.dumps({{"choices": [{{"message": {{"content": "OK"}}}}], "usage": {{"prompt_tokens": 12, "completion_tokens": 3}}}}))
    def log_message(self, *_):
        pass
http.server.HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler).serve_forever()
'''


def self_check():
    import tempfile
    global WORK, KEY
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        # 1. The summary code on a hand-made result folder.
        WORK, KEY = root / "work", "dtn_made_up_key_123"
        os.environ["DAYTONA_API_KEY"] = KEY
        jobs = WORK / "jobs" / "fixture"
        fake_trial(jobs, "a-pass", reward=1.0, valid=True, minutes=8.0, turns=10)
        fake_trial(jobs, "b-fail", reward=0.0, valid=True, minutes=12.0, turns=30)
        fake_trial(jobs, "c-timeout", reward=0.0, error="AgentTimeoutError", minutes=16.0)                 # no reward_valid field: older Harbor
        fake_trial(jobs, "d-build", error="SandboxBuildFailedError", valid=False)
        fake_trial(jobs, "e-verifier-egress", reward=0.0, valid=True, verifier_text="E: Failed to fetch http://archive.ubuntu.com/x")
        fake_trial(jobs, "f-agent-egress", reward=0.0, valid=True, agent_text="pip: Temporary failure in name resolution")
        fake_trial(jobs, "g-pass-despite-egress", reward=1.0, valid=True, agent_text="Could not resolve host: example.org")
        fake_trial(jobs, "h-stopped", error="CancelledError", valid=False)
        fake_trial(jobs, "i-api", reward=0.0, error="APIConnectionError", valid=False)
        (jobs / "j-crash").mkdir()
        names = sorted(p.name for p in jobs.iterdir()) + ["k-never"]
        facts = {"started": {n: START for n in names[:-1]}, "ended": {n: START + 600 for n in names[:-1]}, "stopped": ["h-stopped"],
                 "not_started": ["k-never"], "most_at_once": 3, "gpu_peak_mib": 70000, "wall_seconds": 3000.0}
        room = {"cpus": 10, "memory_gb": 10, "disk_gb": 30}
        assert fits({"cpus": 2, "memory_gb": 4, "disk_gb": 10}, {"cpus": 4, "memory_gb": 6, "disk_gb": 20}, room)
        assert not fits({"cpus": 2, "memory_gb": 4, "disk_gb": 10}, {"cpus": 4, "memory_gb": 7, "disk_gb": 3}, room), "memory is the limit here"
        assert not fits({"cpus": 1, "memory_gb": 1, "disk_gb": 10}, {"cpus": 1, "memory_gb": 1, "disk_gb": 21}, room), "disk is the limit here"
        s, rows = summarize("fixture", names, facts, ((1000, 100), (501000, 60100)), project=True)
        assert s["per_task"]["a-pass"] == {"outcome": "passed", "cause": None, "sandbox_setup_seconds": 90.0, "seconds": 480.0, "turns": 10}, s["per_task"]
        assert (s["passed"], s["agent_failures"], s["infrastructure_errors"], s["stopped_by_the_time_limit"], s["not_started"]) == (2, 2, 5, 1, 1), s
        assert s["agent_failure_causes"] == {"AgentTimeoutError": 1, "wrong result": 1}, s
        assert s["infrastructure_error_causes"] == {"APIConnectionError": 1, "Harbor left no result": 1, "SandboxBuildFailedError": 1,
                                                    "blocked fetch in agent steps": 1, "blocked fetch in the verifier": 1}, s
        assert s["measured"] == 4 and s["pass_rate"] == 0.5 and s["minutes_per_task_mean"] == 11.5 and s["minutes_per_task_median"] == 11.0, s
        assert s["turns_per_task_mean"] == 20.0 and s["minutes_waiting_for_the_model_mean"] == 1.0 and s["minutes_sandbox_setup_mean"] == 1.5, s
        assert s["server_tokens_out"] == 60000 and s["server_tokens_out_per_second"] == 20.0 and s["mean_sandboxes_at_once"] == 2.0, s
        assert s["projected_hours_100_tasks"] == round(3000 / 9 * 100 / 3600, 1) and s["projected_eur_100_tasks"] == 42, s
        assert "made up" not in json.dumps(s) and KEY not in json.dumps(s), "the summary holds counts and names, no message and no key"
        assert scrub(WORK / "jobs") == 18 and KEY.encode() not in b"".join(p.read_bytes() for p in jobs.rglob("*") if p.is_file())

        # 2. The whole stage with stand-ins for harbor and vllm: 100 made-up tasks, the limits of the real account.
        tasks = root / "set"
        kinds = {5: "fail", 10: "timeout", 15: "infra", 20: "egress", 25: "noproxy", 30: "crash", 85: "slow", 90: "slow", 95: "slow"}
        for i in range(100):
            folder = tasks / (f"t{i:03d}-{kinds.get(i, 'pass')}" if i < 99 else "t099-big")
            folder.mkdir(parents=True)
            sizes = "cpus = 8\nmemory_mb = 16384\n" if i == 99 else "cpus = 2\nmemory_mb = 4096\nstorage_mb = 10240\n" if i % 10 == 0 else ""
            folder.joinpath("task.toml").write_text(f"[agent]\ntimeout_sec = 900.0\n\n[verifier]\ntimeout_sec = 600.0\n\n[environment]\n{sizes}")
        for probe in ("hello-world", "package-probe"):
            (root / "probes" / probe).mkdir(parents=True)
            (root / "probes" / probe / "task.toml").write_text(PROBE["task.toml"])
        job = json.loads((HERE / "job.harbor-smoke.json").read_text())
        job.update(tasks=sorted(p.name for p in tasks.iterdir() if p.name != "t099-big")[::5][:20], max_hours=1, grace_minutes=0.02,
                   release_seconds=0.1, vllm_port=8177, server_start_minutes=2, least_run_minutes=0.05, id="smoke-check",
                   chain_deadline_utc=datetime.fromtimestamp(time.time() + 300).astimezone().isoformat())
        for model, minutes in zip(job["models"], (0.25, 0.03)):  # the second model has under a second to start tasks
            model.update(run_minutes=minutes, download_gb=0.001, start_minutes=0.001)
        (root / "job.json").write_text(json.dumps(job))
        (root / "bin").mkdir()
        for name, text in (("harbor", STAND_IN_HARBOR), ("vllm", STAND_IN_VLLM)):
            (root / "bin" / name).write_text(text.format(python=sys.executable, here=str(HERE), job=str(root / "job.json")))
            (root / "bin" / name).chmod(0o755)
        # The real launch path: chain.py runs the job through run_stage.py, serves one folder per job and keeps one STATUS for all.
        branch = root / "branch"                          # stands in for the main branch: the same job, so no new job appears
        branch.mkdir()
        shutil.copy(root / "job.json", branch / "job.json")
        env = {**os.environ, "STAGE_JOB": str(root / "job.json"), "STAGE_HOME": str(root / "home"), "STAGE_STAND_INS": str(root / "bin"),
               "STAGE_TASKS": str(tasks), "DAYTONA_API_KEY": KEY, "CHAIN_SOURCE": str(branch), "CHAIN_OUT": str(root / "served"),
               "CHAIN_SCRATCH": str(root / "scratch"), "CHAIN_POLL_SECONDS": "0.3"}
        chain = subprocess.Popen([sys.executable, str(HERE / "chain.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        shared = root / "served" / "STATUS"
        for _ in range(1200):
            if (shared.exists() and "==== job smoke-check ended" in shared.read_text()) or chain.poll() is not None:
                break
            time.sleep(0.1)
        (branch / "job.json").write_text(json.dumps({**job, "chain_deadline_utc": datetime.fromtimestamp(time.time() + 1).astimezone().isoformat()}))
        output, _ = chain.communicate(timeout=60)
        out = root / "served" / "smoke-check"
        status, top = (out / "STATUS").read_text(), shared.read_text()
        print(top)
        assert chain.returncode == 0 and (out / "DONE").exists() and (root / "served" / "DONE").exists(), output[-3000:]
        assert "==== job smoke-check ended, exit code 0 ====" in top and all(line in top for line in status.splitlines()), "one STATUS for all jobs"
        assert top.strip().splitlines()[-1].endswith("the chain reached its deadline, 1 jobs ran: ['smoke-check']"), top[-300:]
        assert "100 in the set, 1 left out because one sandbox cannot hold them ['t099-big'], 20 chosen" in status
        assert "summary preflight: 2 of 2 tasks started, 2 passed" in status and "key check: 0 served files hold the key" in status
        assert re.search(r"the key was removed from [1-9]\d* files", status), "the stand-in wrote the key to its log and to config.json"
        report = json.loads((out / "summary.json").read_text())
        first, second = report["models"]
        assert (first["passed"], first["agent_failures"], first["infrastructure_errors"]) == (11, 2, 4), first
        assert first["infrastructure_error_causes"] == {"Harbor left no result": 1, "SandboxBuildFailedError": 1, "blocked fetch in agent steps": 1,
                                                        "blocked fetch in the verifier": 1} and first["hello_world"], first
        assert first["stopped_by_the_time_limit"] + first["not_started"] == 3 and first["stopped_by_the_time_limit"] >= 1, first
        assert 2 <= first["most_sandboxes_at_once"] <= 5 and first["server_tokens_out"] > 0, first
        assert 1 <= second["tasks_started"] < 20 and second["not_started"] == 20 - second["tasks_started"], f"after a limit no task starts: {second}"
        assert "otagent-32b: time limit, " in status and "tasks are not started" in status and "The model stays on disk" in status
        peak, limits = first["peak_declared_use"], job["sandbox_limits"]
        assert all(0 < peak[k] <= limits[k] for k in peak) and peak["memory_gb"] >= 8, f"tasks start only when the account has room: {peak}"
        assert re.search(r"all sessions finished: (1[3-9]|2\d) done, 0 failed$", status.strip()), status[-300:]
        served = b"".join(p.read_bytes() for p in (root / "served").rglob("*") if p.is_file() and p.suffix != ".gz")
        assert KEY.encode() not in served and b"<DAYTONA_API_KEY>" in served, "the stand-in printed the key to its log; the served copy must not hold it"
        with tarfile.open(out / "harbor_jobs.tar.gz") as archive:
            members = [archive.extractfile(m).read() for m in archive if m.isfile()]
        assert len(members) > 60 and not any(KEY.encode() in m for m in members), "the archive holds the trial folders without the key"
        assert (root / "home/models/otagent-8b-rl/.complete").exists() and (root / "home/models/otagent-32b/.complete").exists()

        # 2b. Started by chain.py and without the key: the real start path up to the key check, then exit, with the lines in both STATUS files.
        chained = subprocess.run([sys.executable, str(HERE / "run_stage.py")], capture_output=True, text=True, timeout=120, env={
            **{k: v for k, v in env.items() if k not in ("STAGE_STAND_INS", "DAYTONA_API_KEY")}, "STAGE_OUT": str(root / "chained" / "job-1"),
            "STAGE_WORK": str(root / "work-chained"), "STAGE_CHAINED": "1", "STAGE_STATUS_ALSO": str(root / "chained" / "STATUS"),
            "STAGE_DEADLINE": str(time.time() + 600)})
        both = [(root / "chained" / name).read_text() for name in ("STATUS", "job-1/STATUS")]
        assert chained.returncode == 1 and both[0] == both[1] and "DAYTONA_API_KEY is not set" in both[0] and "0 done, 1 failed" in both[0], both[0]
        assert "everything ends by" in both[0] and (root / "chained/job-1/FAILED").exists()

        # 3. Without the key, and with a preflight that fails, the stage ends early with FAILED and the usual last line.
        (root / "job2.json").write_text(json.dumps({**job, "tasks": job["tasks"][::-1]}))
        for label, change in (("no-key", {"DAYTONA_API_KEY": ""}), ("wrong-list", {"STAGE_JOB": str(root / "job2.json")}),
                              ("bad-preflight", {"STAGE_TASKS": str(root / "set2" / "x")})):
            if label == "bad-preflight":                  # the sandbox preflight fails: a probe task that the stand-in crashes on
                shutil.copytree(tasks, root / "set2" / "x")
                shutil.copytree(root / "probes" / "hello-world", root / "set2" / "probes" / "hello-world")
                shutil.copytree(root / "probes" / "package-probe", root / "set2" / "probes" / "package-probe")
                (root / "bin" / "harbor").write_text(STAND_IN_HARBOR.format(python=sys.executable, here=str(HERE), job=str(root / "job.json")).replace(
                    'kind = name.split("-")[-1]', 'kind = "infra" if name == "package-probe" else name.split("-")[-1]'))
            ran = subprocess.run([sys.executable, str(HERE / "run_stage.py")], capture_output=True, text=True, timeout=120,
                                 env={**env, "STAGE_OUT": str(root / label), "STAGE_WORK": str(root / f"work-{label}"), **change})
            status = (root / label / "STATUS").read_text()
            assert ran.returncode == 1 and (root / label / "FAILED").exists() and "FAILED:" in status, status
            assert status.strip().splitlines()[-1].endswith("all sessions finished: 0 done, 1 failed") and "download" not in status.split("FAILED:")[0], status
            assert ("DAYTONA_API_KEY is not set" in status) == (label == "no-key") and ("SandboxBuildFailedError" in status) == (label == "bad-preflight")
            assert ("is not what the rule gives" in status) == (label == "wrong-list"), status
    print("harbor_stage self-check pass")


if __name__ == "__main__":
    self_check() if "--self-check" in sys.argv else run()
