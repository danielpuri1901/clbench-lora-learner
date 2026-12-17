"""Run a private Kaggle notebook on this machine's GPU: first with QUICK = True, then full runs with seed 0, 1, 2, ...

    python run_stage.py                              runs this file when job.json says "stage": "kaggle-notebook"
    python3 kaggle_notebook_stage.py --self-check   plays the stage with stand-ins for the Kaggle CLI and the notebook (about a minute)

What runs (public PyTorch image, no root, writes only under /tmp):
  1. The Kaggle token leaves this process's environment at once. Only the Kaggle CLI gets it, in its environment.
  2. uv, Python and the pinned libraries go into a venv under /tmp. The notebook's own pip lines are not run.
  3. The results dataset is created once with a placeholder file, then checked to be private. Anything else stops the stage
     before any private file is downloaded or uploaded.
  4. The notebook's code and its inputs are downloaded to private folders. The code cells run as one script with
     /kaggle/input and /kaggle/working mapped to those folders (no root, so /kaggle cannot be made).
  5. The QUICK run first. Only when it exits 0, full runs with seed 0, 1, ... each in its own working folder,
     until the hour limit. A hard stop ends a run that is still going; it keeps the state it has saved.
  6. Every upload_minutes, after each run and at the end, the run folders and the private log go to the results dataset
     as a new version, so the results leave the machine early and often.
Privacy: the served folder holds only STATUS and DONE or FAILED. A STATUS line is a fixed text with times, exit codes,
counts, and the values of the notebook's results file at the key paths that the job lists (numbers, or the job's listed
words). Notebook output, CLI output and tracebacks go only to the private log, which leaves only in the private dataset.
Nothing private goes to stdout either, because Azure keeps the container's stdout in its own logs.
"""
import ast, json, os, re, shutil, signal, subprocess, sys, tempfile, time, traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOB = json.loads(Path(os.environ.get("STAGE_JOB", HERE / "job.json")).read_text())
HOME, OUT = Path(os.environ.get("STAGE_HOME", "/tmp/home")), Path(os.environ.get("STAGE_OUT", "/tmp/results"))
WORK = Path(os.environ.get("STAGE_WORK", "/tmp/kaggle-notebook"))   # private: code, inputs, runs, log. Never served
STAND_INS = os.environ.get("STAGE_STAND_INS")                 # self-check: a folder with stand-ins for kaggle and python
CHAINED = os.environ.get("STAGE_CHAINED") == "1"              # started by chain.py, which serves the results folder
TOKEN = os.environ.pop("KAGGLE_API_TOKEN", "")                # out of the environment first: no child inherits it
SECRET = re.compile(r"TOKEN|KEY|SECRET|PASSWORD", re.I)       # environment names that no child other than the CLI gets
VENV, INPUT, RUNS, LOG = HOME / "venv-kaggle-notebook", WORK / "input", WORK / "runs", WORK / "stage.log"
KAGGLE = Path(STAND_INS or VENV / "bin") / "kaggle"
PYTHON = Path(STAND_INS) / "python" if STAND_INS else VENV / "bin/python"
POLL = 0.2 if STAND_INS else 5
START = time.time()
UPLOADS, CHECKED = [], [False]                                # upload results; True once the dataset is known to be private


def clean(text):
    return text.replace(TOKEN, "<KAGGLE_API_TOKEN>") if TOKEN else text


def note(text):
    """A line for the private log only."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(clean(text) + "\n")


def say(*parts):
    """A public STATUS line, also on stdout. Callers pass fixed texts, times, exit codes, counts and public() values only."""
    line = f"{time.strftime('%H:%M:%S', time.gmtime())} {' '.join(str(p) for p in parts)}"
    OUT.mkdir(parents=True, exist_ok=True)
    for target in [OUT / "STATUS"] + [Path(x) for x in [os.environ.get("STAGE_STATUS_ALSO")] if x]:  # chain.py keeps one STATUS
        with open(target, "a") as f:
            f.write(line + "\n")
    print(line, flush=True)
    note(line)


def child_env(token=False):
    env = {k: v for k, v in os.environ.items() if not SECRET.search(k)}
    if token:                                                 # the CLI caches a hash of the token in its config folder
        env.update(KAGGLE_API_TOKEN=TOKEN, KAGGLE_CONFIG_DIR=str(WORK / "kaggle-config"))
    return env


def sh(command, timeout=None, token=False):
    """Run a command with its output in the private log. Returns (exit code, output without the token)."""
    try:
        done = subprocess.run([str(c) for c in command], env=child_env(token), capture_output=True, timeout=timeout)
        code, out = done.returncode, (done.stdout + done.stderr).decode(errors="replace")
    except subprocess.TimeoutExpired as why:
        code, out = -9, f"{(why.stdout or b'').decode(errors='replace')}\nkilled after {timeout:.0f} s"
    except OSError as why:
        code, out = -1, f"{type(why).__name__}: {why}"
    note(f"$ {' '.join(map(str, command))}\n{out.rstrip()}\nexit {code}")
    return code, clean(out)


def kaggle(*args, timeout=600):
    return sh([KAGGLE, *args], timeout, token=True)


def install():
    if STAND_INS:
        return 0
    pins, python = JOB["pins"], VENV / "bin/python"
    shutil.rmtree(VENV, ignore_errors=True)                  # uv venv does not replace a venv that an earlier job left
    for step in ([sys.executable, "-m", "pip", "install", "-q", "--user", "--break-system-packages", pins["uv"]],
                 ["uv", "python", "install", pins["python"]], ["uv", "venv", "-q", "--python", pins["python"], VENV],
                 ["uv", "pip", "install", "-q", "--python", python, *pins["install_args"], *pins["packages"]]):
        code, _ = sh(step, timeout=1800)
        if code:
            return code
    sh(["uv", "pip", "freeze", "--python", python])          # the versions that ran, in the private log
    return 0


def metadata(folder, title=True):
    meta = {"id": JOB["results_dataset"], **({"title": JOB["results_title"], "licenses": [{"name": "other"}]} if title else {})}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta))


def results_dataset():
    """Create the results dataset once, with a placeholder file only, wait until it is ready, and check that it is private.
    The CLI makes a private dataset unless it gets --public, which this file never passes. Exit 0 also when it exists."""
    folder = WORK / "placeholder"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "README.txt").write_text("Results of a run on a rented GPU. They arrive as new versions.\n")
    metadata(folder)
    code, _ = kaggle("datasets", "create", "-p", folder, "-q")
    say(f"results dataset: create exit {code} (the private log says whether it was new)")
    for _ in range(60):                                       # a new dataset is processed for a while before it is ready
        code, out = kaggle("datasets", "status", JOB["results_dataset"], timeout=120)
        if code == 0 and "ready" in out.split():
            break
        time.sleep(0.1 if STAND_INS else 10)
    check = WORK / "privacy-check"
    shutil.rmtree(check, ignore_errors=True)
    kaggle("datasets", "metadata", JOB["results_dataset"], "-p", check, timeout=120)
    try:                                                      # Kaggle leaves out a false isPrivate: only an explicit true counts
        info = json.loads((check / "dataset-metadata.json").read_text())
        CHECKED[0] = (info.get("info") or info).get("isPrivate") is True
    except (OSError, ValueError, AttributeError):
        CHECKED[0] = False
    return CHECKED[0]


def fetch():
    """The notebook's code and its inputs, into private folders. Returns the notebook file, or None."""
    code, _ = kaggle("kernels", "pull", JOB["notebook"], "-p", WORK / "code")
    found = sorted((WORK / "code").glob("*.ipynb"))
    say(f"notebook code: pull exit {code}, {len(found)} notebook files")
    if code or len(found) != 1:
        return None
    for n, item in enumerate(JOB["inputs"], 1):
        ref = item.get("dataset") or item["notebook_output"]
        target = INPUT / ref.split("/")[1]                    # like /kaggle/input/<slug>; the notebook finds files with **
        if "dataset" in item:
            code, _ = kaggle("datasets", "download", ref, "-p", target, "--unzip", "-q", "-o", timeout=3600)
            files = [p for p in target.rglob("*") if p.is_file()]
        else:
            code, _ = kaggle("kernels", "output", ref, "-p", target, "--file-pattern", item["file_pattern"], "-q", "-o", timeout=3600)
            files = [p for p in target.rglob("*") if p.is_file() and re.search(item["file_pattern"], p.relative_to(target).as_posix())]
        say(f"input {n}: download exit {code}, {len(files)} files")
        if code or not files:
            return None
    return found[0]


def script(notebook, working, settings):
    """The code cells as one script. Shell lines (!pip, %magic) become pass: the venv has the pins. /kaggle paths point to
    the private folders. Each setting replaces the one top-level assignment of its name; any other count is an error."""
    code = "\n".join("".join(c["source"]) for c in json.loads(notebook.read_text())["cells"] if c["cell_type"] == "code")
    code = re.sub(r"(?m)^(\s*)[!%].*$", r"\1pass", code)
    code = code.replace("/kaggle/input", str(INPUT)).replace("/kaggle/working", str(working))
    if "/kaggle" in code:
        raise ValueError("the notebook uses a /kaggle path that this stage does not map")
    lines = code.split("\n")
    for name, value in settings.items():
        hits = [s for s in ast.parse("\n".join(lines)).body if isinstance(s, ast.Assign)
                and [t.id for t in s.targets if isinstance(t, ast.Name)] == [name] and len(s.targets) == 1]
        if len(hits) != 1:
            raise ValueError(f"the setting {name} matches {len(hits)} assignments of the notebook, not exactly 1")
        lines[hits[0].lineno - 1:hits[0].end_lineno] = [f"{name} = {value!r}"]
    return "\n".join(lines)


def public(value):
    """A value of the results file as the STATUS page may show it: a number, a list of numbers, a listed word, else n/a."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return round(value, 4)
    if isinstance(value, str) and value in JOB.get("public_words", []):
        return value
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value):
        return [public(v) for v in value]
    return "n/a"


def numbers(working):
    try:
        results = json.loads((working / JOB["results_file"]).read_text())
    except (OSError, ValueError):
        return "no results file yet"
    shown = []
    for path in JOB["public_numbers"]:                        # the key paths come from the job file, never from the notebook
        value = results
        for part in path:
            value = value.get(part) if isinstance(value, dict) else None
        shown.append(f"{'/'.join(path)}={public(value)}")
    return "; ".join(shown)


def upload(reason, limit, must=True):
    """A new version of the results dataset: a copy of every run folder and of the private log. Never fatal.
    must=False: a periodic upload, which is left out without a word when the stop is too near; the next upload follows it."""
    timeout = limit - time.time()
    if not CHECKED[0]:
        return say(f"upload ({reason}): skipped, the dataset is not known to be private")
    if timeout < 5:
        if must:
            UPLOADS.append(False)
            say(f"upload ({reason}): FAILED, no time left")
        return
    folder, began = WORK / "upload", time.time()
    shutil.rmtree(folder, ignore_errors=True)
    try:
        shutil.copytree(RUNS, folder / "runs")
    except shutil.Error:                                      # a file that changed while it was copied: the next version has it
        note("upload: some files changed while they were copied")
    shutil.copy(LOG, folder / "stage.log")
    metadata(folder, title=False)
    code, out = kaggle("datasets", "version", "-p", folder, "-m", reason, "-r", "zip", "-q", timeout=timeout)
    UPLOADS.append(code == 0 and "is being created" in out)    # the CLI exits 0 also when the server refuses the version
    say(f"upload {len(UPLOADS)} ({reason}): {'ok' if UPLOADS[-1] else 'FAILED'}, exit {code}, {time.time() - began:.0f} s")
    shutil.rmtree(folder, ignore_errors=True)


def run_notebook(label, notebook, settings, stop_at, limit):
    """One run in its own working folder. Returns its exit code, or None when the stop time ended it."""
    folder = RUNS / label
    (folder / "working").mkdir(parents=True, exist_ok=True)
    (folder / "notebook.py").write_text(script(notebook, folder / "working", settings))
    began, next_upload, shown = time.time(), time.time() + 60 * float(JOB["upload_minutes"]), None
    env = {**child_env(), "PYTHONUNBUFFERED": "1", "HF_HOME": str(HOME / "hf")}
    with open(folder / "working" / "notebook.log", "ab") as log:    # the full log is part of what is uploaded
        proc = subprocess.Popen([str(PYTHON), str(folder / "notebook.py")], cwd=folder / "working", env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)    # its own group: a stop reaches its children
        while proc.poll() is None:
            if time.time() >= stop_at:
                for sign in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sign)
                        proc.wait(30)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                    except ProcessLookupError:
                        break
                say(f"{label}: stopped by the time limit after {time.time() - began:.0f} s; its saved state goes with the next upload")
                return None
            if time.time() >= next_upload:
                line = numbers(folder / "working")
                if line != shown:
                    say(f"{label} results so far: {line}")
                    shown = line
                upload(f"{label}, every {JOB['upload_minutes']} minutes", min(stop_at, limit), must=False)
                next_upload = time.time() + 60 * float(JOB["upload_minutes"])
            time.sleep(POLL)
    say(f"{label}: exit {proc.returncode} after {time.time() - began:.0f} s; results: {numbers(folder / 'working')}")
    return proc.returncode


def main():
    """Returns the exit code. Every path ends with the line 'all sessions finished'."""
    limit = min(START + 3600 * float(JOB["hours"]), float(os.environ.get("STAGE_DEADLINE", "inf")))   # the chain's deadline holds too
    margin = 60 * float(JOB["margin_minutes"])
    stop_at = limit - margin                                  # the last run is stopped here; the last upload fits in the margin
    for folder in (HOME, OUT, RUNS, INPUT):
        folder.mkdir(parents=True, exist_ok=True)
    os.environ.update(HOME=str(HOME), PATH=f"{HOME}/.local/bin:{os.environ['PATH']}")
    hhmm = lambda t: time.strftime("%H:%M", time.gmtime(t))
    say(f"start stage kaggle-notebook, {JOB['hours']} hours: no run goes on after {hhmm(stop_at)} UTC, the last upload ends by {hhmm(limit)} UTC")
    done, failed = [], []

    def end(reason=None):
        if reason:
            say("FAILED:", reason)
            failed.append(reason)
        upload("end", limit)
        bad = UPLOADS.count(False)
        say(f"hours since start: {(time.time() - START) / 3600:.2f}; uploads: {len(UPLOADS) - bad} ok, {bad} failed")
        say(f"all sessions finished: {len(done)} full runs done, {len(failed)} failed")
        ok = not failed and UPLOADS and UPLOADS[-1]          # a failed upload in between is made good by a later one
        (OUT / ("DONE" if ok else "FAILED")).touch()
        return 0 if ok else 1

    if not TOKEN:
        return end("KAGGLE_API_TOKEN is not set in the container. Nothing was installed or downloaded.")
    say("the Kaggle token is set; only the Kaggle CLI gets it")
    began = time.time()
    code = install()
    say(f"install: exit {code} after {time.time() - began:.0f} s")
    if code:
        return end("the install failed; the details are in the private log, which stays on this machine")
    if not results_dataset():
        return end("the results dataset is not private, or it could not be created or read. Nothing private was downloaded or uploaded.")
    say("results dataset: private (checked)")
    notebook = fetch()
    if notebook is None:
        return end("a download failed: the notebook code or an input")
    try:
        script(notebook, RUNS, {**JOB["overrides"], JOB["quick_setting"]: True, JOB["seed_setting"]: 0, JOB["hours_setting"]: 1.0})
    except (ValueError, SyntaxError) as why:                  # the message names a job setting, never notebook text
        return end(f"the notebook does not take the job's settings: {why if isinstance(why, ValueError) else 'it does not parse'}")

    quick = run_notebook("quick", notebook, {**JOB["overrides"], JOB["quick_setting"]: True},
                         min(stop_at, time.time() + 60 * float(JOB["quick_minutes"])), limit)
    if quick != 0:
        return end(f"the QUICK run did not exit 0 ({quick}). No full run starts.")
    upload("after the QUICK run", limit)
    seed = 0
    while True:
        hours = round((stop_at - margin - time.time()) / 3600, 3)   # the notebook stops starting jobs one margin before the stop
        if hours <= 0:
            say(f"no time for seed {seed}")
            break
        say(f"seed-{seed}: start, the notebook's own time limit {hours} hours")
        settings = {**JOB["overrides"], JOB["quick_setting"]: False, JOB["seed_setting"]: seed, JOB["hours_setting"]: hours}
        code = run_notebook(f"seed-{seed}", notebook, settings, stop_at, limit)
        if code is None:
            break                                             # the hard stop: its state goes with the last upload
        if code != 0:
            return end(f"seed {seed} exited {code}. No later seed starts.")
        done.append(seed)
        upload(f"after seed {seed}", limit)
        seed += 1
    return end()


def run():
    """Entry point, also for run_stage.py. A fault of this file still ends with the usual last line, its traceback private."""
    try:
        code = main()
    except Exception:
        note(traceback.format_exc())
        say("FAILED: the stage code raised an error; the traceback is in the private log")
        upload("after an error of the stage", START + 3600 * float(JOB["hours"]))
        say("all sessions finished: 0 full runs done, 1 failed")
        (OUT / "FAILED").touch()
        code = 1
    if STAND_INS or CHAINED:
        raise SystemExit(code)
    return code


# ---- self-check: the stage with stand-ins for the Kaggle CLI and the notebook ------------------------------------------------------

STAND_IN_KAGGLE = r'''#!{python}
"""Stand-in for the kaggle CLI. A folder stands in for kaggle.com; the results dataset's versions are v0, v1, ..."""
import json, os, shutil, sys
args, store, token = sys.argv[1:], os.environ["FAKE_KAGGLE"], os.environ.get("KAGGLE_API_TOKEN", "")
assert token and token not in " ".join(args) and os.environ["KAGGLE_CONFIG_DIR"], "the token only in the environment"
assert "--public" not in args and "-u" not in args, "never public"
value = lambda key: args[args.index(key) + 1]
print("a careless CLI prints the token:", token)
group, verb = args[0], args[1]
if (group, verb) == ("datasets", "create"):
    os.makedirs(store, exist_ok=True)
    if not os.path.exists(f"{{store}}/v0"):
        shutil.copytree(value("-p"), f"{{store}}/v0")
    print("Your private Dataset is being created. Please check progress at https://www.kaggle.com/x")
elif (group, verb) == ("datasets", "status"):
    print("ready" if os.path.exists(f"{{store}}/v0") else "")
    sys.exit(0 if os.path.exists(f"{{store}}/v0") else 1)
elif (group, verb) == ("datasets", "metadata"):
    os.makedirs(value("-p"), exist_ok=True)
    info = {{"title": "x"}} if os.environ.get("FAKE_PUBLIC") else {{"title": "x", "isPrivate": True}}   # false is left out
    json.dump(info, open(value("-p") + "/dataset-metadata.json", "w"))
elif (group, verb) == ("datasets", "version"):
    assert value("-r") == "zip" and json.load(open(value("-p") + "/dataset-metadata.json"))["id"]
    shutil.copytree(value("-p"), f"{{store}}/v{{len(os.listdir(store))}}")
    print("Dataset version is being created. Please check progress at https://www.kaggle.com/x")
elif (group, verb) == ("datasets", "download"):
    os.makedirs(value("-p"), exist_ok=True)
    for name in ("train_0", "val", "new"):
        open(f"{{value('-p')}}/{{name}}.jsonl", "w").write(json.dumps({{"text": os.environ["FAKE_DATA"]}}) + "\n")
elif (group, verb) == ("kernels", "output"):
    assert value("--file-pattern") == "^adapter_sft/" and args[2].endswith("/5")
    os.makedirs(value("-p") + "/adapter_sft", exist_ok=True)
    open(value("-p") + "/adapter_sft/adapter_config.json", "w").write("{{}}")
    open(value("-p") + "/sft.log", "w").write("the log of the other notebook\n")
elif (group, verb) == ("kernels", "pull"):
    os.makedirs(value("-p"), exist_ok=True)
    shutil.copy(os.environ["FAKE_NOTEBOOK"], value("-p") + "/seal.ipynb")
else:
    sys.exit(f"stand-in: unknown command {{args}}")
'''

FAKE_CELLS = [
    "!pip install -q peft bitsandbytes accelerate 2>&1 | tail -2\n!nvidia-smi",
    "QUICK = True\nSEED = 0\nHOURS = 0.5 if QUICK else 11.0\nWORKERS_PER_GPU = 1   # models per GPU\nCHECKPOINTING = True",
    "import glob, json, os, re, time\n"
    "assert not [k for k in os.environ if re.search('TOKEN|KEY|SECRET', k)], 'no secret reaches the notebook'\n"
    "rows = [json.loads(l) for p in sorted(glob.glob('/kaggle/input/**/*.jsonl', recursive=True)) for l in open(p)]\n"
    "assert len(rows) == 3 and glob.glob('/kaggle/input/**/adapter_sft/adapter_config.json', recursive=True)\n"
    "print('a careless print of chat text:', rows[0]['text'])\n"
    "json.dump({'step': 'started'}, open('/kaggle/working/state.json', 'w'))\n"
    "json.dump({'settings': {'QUICK': QUICK, 'SEED': SEED, 'HOURS': HOURS, 'WORKERS_PER_GPU': WORKERS_PER_GPU}, 'rows': len(rows),\n"
    "           'gate': {'verdict': 'passed', 'leak': rows[0]['text']}}, open('/kaggle/working/results.json', 'w'))\n"
    "if os.environ.get('FAKE_CRASH'):\n"
    "    raise RuntimeError('fake failure: ' + rows[0]['text'] + ' TRACEBACK-MARKER-41')\n"
    "time.sleep(600 if SEED >= 1 else 0.5)   # seed 1 runs into the hard stop",
]


def self_check():
    data, token = "CHAT-MARKER-17 a private message", "KGAT-MARKER-99-not-a-real-token"
    markers = (data, "TRACEBACK-MARKER-41", token)
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        (root / "bin").mkdir()
        (root / "bin" / "kaggle").write_text(STAND_IN_KAGGLE.format(python=sys.executable))
        (root / "bin" / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        for name in ("kaggle", "python"):
            (root / "bin" / name).chmod(0o755)
        (root / "seal.ipynb").write_text(json.dumps({"cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# fake"]}] + [
            {"cell_type": "code", "metadata": {}, "source": text.splitlines(keepends=True), "outputs": []} for text in FAKE_CELLS]}))
        job = json.loads((HERE / "job.seal.json").read_text())
        job.update(id="seal-check", hours=25 / 3600, margin_minutes=0.1, upload_minutes=0.04, quick_minutes=0.5,
                   results_file="results.json", public_words=["passed"], chain_deadline_utc=datetime.fromtimestamp(time.time() + 120).astimezone().isoformat(),
                   public_numbers=[["settings", "QUICK"], ["settings", "SEED"], ["settings", "WORKERS_PER_GPU"], ["rows"],
                                   ["gate", "verdict"], ["gate", "leak"], ["no", "such key"]])
        (root / "job.json").write_text(json.dumps(job))
        branch = root / "branch"                              # stands in for the main branch: the same job, so no new job appears
        branch.mkdir()
        shutil.copy(root / "job.json", branch / "job.json")
        env = {**os.environ, "STAGE_JOB": str(root / "job.json"), "STAGE_HOME": str(root / "home"), "STAGE_STAND_INS": str(root / "bin"),
               "KAGGLE_API_TOKEN": token, "DAYTONA_API_KEY": "another secret", "FAKE_DATA": data, "FAKE_NOTEBOOK": str(root / "seal.ipynb"),
               "FAKE_KAGGLE": str(root / "kaggle.com"), "CHAIN_SOURCE": str(branch), "CHAIN_OUT": str(root / "served"),
               "CHAIN_SCRATCH": str(root / "scratch"), "CHAIN_POLL_SECONDS": "0.3"}

        def leaks(folder, stdout):
            served = stdout + "".join(p.read_text(errors="replace") for p in Path(folder).rglob("*") if p.is_file())
            return [m for m in markers if m in served]

        # 1. The real launch path: chain.py runs the job through run_stage.py. QUICK, seed 0, seed 1 into the hard stop.
        chain = subprocess.Popen([sys.executable, str(HERE / "chain.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        shared = root / "served" / "STATUS"
        for _ in range(900):
            if (shared.exists() and "==== job seal-check ended" in shared.read_text()) or chain.poll() is not None:
                break
            time.sleep(0.1)
        (branch / "job.json").write_text(json.dumps({**job, "chain_deadline_utc": datetime.fromtimestamp(time.time() + 1).astimezone().isoformat()}))
        stdout, _ = chain.communicate(timeout=60)
        status = (root / "served" / "seal-check" / "STATUS").read_text()
        print(status)
        assert chain.returncode == 0 and (root / "served/seal-check/DONE").exists(), stdout[-3000:]
        assert sorted(p.name for p in (root / "served/seal-check").iterdir()) == ["DONE", "STATUS"], "the job's served folder holds only these"
        assert not leaks(root / "served", stdout), f"served or printed: {leaks(root / 'served', stdout)}"
        assert "quick: exit 0" in status and "seed-0: exit 0" in status and "seed-1: stopped by the time limit" in status
        assert "settings/QUICK=1" in status and "settings/SEED=1" in status and "settings/WORKERS_PER_GPU=2" in status
        assert "gate/verdict=passed; gate/leak=n/a; no/such key=n/a" in status, "only numbers and listed words are shown"
        assert re.search(r"seed-1 results so far: .*SEED=1", status) and "every 0.04 minutes): ok" in status, "uploads during a run"
        assert "no time for seed" not in status and "seed-2" not in status and "FAILED" not in status
        assert status.index("seed-1: stopped by the time limit") < status.index("(end): ok"), "the last upload comes after the stop"
        assert status.strip().splitlines()[-1].endswith("all sessions finished: 1 full runs done, 0 failed"), status[-300:]
        last = root / "kaggle.com" / f"v{len(list((root / 'kaggle.com').iterdir())) - 1}"
        assert (last / "runs/seed-1/working/state.json").exists(), "the stopped seed's saved state is in the last version"
        uploaded = "".join(p.read_text(errors="replace") for p in last.rglob("*") if p.is_file())
        assert data in uploaded and "<KAGGLE_API_TOKEN>" in uploaded and token not in uploaded, "the private log goes up, without the token"
        script_text = (last / "runs/quick/notebook.py").read_text()
        assert "!pip" not in script_text and "/kaggle" not in script_text and "WORKERS_PER_GPU = 2" in script_text

        # 2. Early ends, each started as chain.py starts it: a QUICK run that fails, a public dataset, a wrong setting, no token.
        for label, change in (("crash", {"FAKE_CRASH": "1"}), ("public", {"FAKE_PUBLIC": "1"}), ("no-token", {"KAGGLE_API_TOKEN": ""}),
                              ("setting", {"STAGE_JOB": str(root / "job2.json")})):
            (root / "job2.json").write_text(json.dumps({**job, "overrides": {"NOT_A_SETTING": 1}}))
            shutil.rmtree(root / "kaggle.com", ignore_errors=True)
            ran = subprocess.run([sys.executable, str(HERE / "run_stage.py")], capture_output=True, text=True, timeout=120, env={
                **env, "STAGE_OUT": str(root / label), "STAGE_WORK": str(root / f"work-{label}"), "STAGE_CHAINED": "1",
                "STAGE_STATUS_ALSO": str(root / f"{label}.all"), "STAGE_DEADLINE": str(time.time() + 600), **change})
            status = (root / label / "STATUS").read_text()
            assert ran.returncode == 1 and (root / label / "FAILED").exists() and not leaks(root / label, ran.stdout + ran.stderr), status
            assert status.strip().splitlines()[-1].endswith("all sessions finished: 0 full runs done, 1 failed") and "seed-0" not in status
            versions = sorted((root / "kaggle.com").iterdir()) if (root / "kaggle.com").exists() else []
            if label == "crash":                              # the traceback is private, and it does leave the machine
                assert "quick: exit 1" in status and "upload 1 (end): ok" in status
                assert "TRACEBACK-MARKER-41" in (versions[-1] / "runs/quick/working/notebook.log").read_text()
            elif label == "public":                           # nothing private was downloaded or uploaded
                assert "is not private" in status and [v.name for v in versions] == ["v0"] and not any((root / "work-public/input").rglob("*.jsonl"))
            elif label == "no-token":
                assert "KAGGLE_API_TOKEN is not set" in status and not versions
            else:
                assert "the setting NOT_A_SETTING matches 0 assignments" in status and "quick" not in status
    print("kaggle_notebook_stage self-check pass")


if __name__ == "__main__":
    self_check() if "--self-check" in sys.argv else run()
