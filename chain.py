"""Run the job of job.json, then every new job that appears on the main branch, in one container.

The Azure app starts run_on_gpu.sh once. A stop of the app wipes /tmp: the Python environments and the downloaded models.
So the container is not stopped between jobs. This file:
  1. serves /tmp/results over HTTP: one folder per job, and one STATUS file with a section per job,
  2. runs the job that came with this code (job.json next to this file),
  3. then reads the main branch every 2 minutes and runs a job whose "id" it has not run yet, with the code of that commit,
  4. after the deadline starts nothing new, writes the last line "all sessions finished" and the file DONE.
A job runs once, also when it failed. A job file without "id" has its stage name as id.
The deadline is "chain_deadline_utc" of the newest job file seen, so a later job file can move it.

    python3 chain.py --self-check    plays three made-up jobs from a local folder that stands in for the main branch
"""
import io, json, os, re, shutil, subprocess, sys, tarfile, time, urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = os.environ.get("CHAIN_SOURCE", "https://github.com/danielpuri1901/clbench-lora-learner/archive/refs/heads/main.tar.gz")
LOCAL = "://" not in SOURCE                                  # self-check: a folder stands in for the main branch
OUT = Path(os.environ.get("CHAIN_OUT", "/tmp/results"))
SCRATCH = Path(os.environ.get("CHAIN_SCRATCH", "/tmp/chain"))  # code of later jobs, and each job's private work folder
POLL = float(os.environ.get("CHAIN_POLL_SECONDS", 120))
DEFAULT_DEADLINE = "2026-12-16T06:45:00Z"
FETCHES = [0]


def say(*parts):
    line = f"{time.strftime('%H:%M:%S', time.gmtime())} {' '.join(str(p) for p in parts)}"
    with open(OUT / "STATUS", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def job_id(job):
    return re.sub(r"[^A-Za-z0-9._-]", "-", str(job.get("id") or job["stage"]))      # it is also the name of the job's results folder


def deadline(job):
    return datetime.fromisoformat(job.get("chain_deadline_utc", DEFAULT_DEADLINE).replace("Z", "+00:00")).timestamp()


def latest():
    """(folder with the code of the main branch, its job file), or (None, None) when it cannot be read now."""
    FETCHES[0] += 1
    target = SCRATCH / f"code-{FETCHES[0]}"
    try:
        if LOCAL:
            shutil.copytree(SOURCE, target)
            folder = target
        else:
            data = urllib.request.urlopen(urllib.request.Request(SOURCE, headers={"User-Agent": "python"}), timeout=120).read()
            tarfile.open(fileobj=io.BytesIO(data)).extractall(target, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
            folder = next(p for p in target.iterdir() if p.is_dir())
        json.loads((folder / "job.json").read_text())
        return folder, folder / "job.json"
    except Exception as why:
        say(f"chain: could not read the main branch now ({type(why).__name__}: {str(why)[:200]})")
        shutil.rmtree(target, ignore_errors=True)
        return None, None


def run(folder, job_file, limit):
    job = json.loads(job_file.read_text())
    name = job_id(job)
    say(f"==== job {name}: stage {job['stage']}, results under /{name}/ ====")
    env = {**os.environ, "STAGE_JOB": str(job_file), "STAGE_OUT": str(OUT / name), "STAGE_WORK": str(SCRATCH / "work" / name),
           "STAGE_CHAINED": "1", "STAGE_STATUS_ALSO": str(OUT / "STATUS"), "STAGE_DEADLINE": str(limit)}
    code = subprocess.run([sys.executable, str(folder / "run_stage.py")], env=env).returncode
    say(f"==== job {name} ended, exit code {code} ====")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not LOCAL:
        subprocess.Popen([sys.executable, "-m", "http.server", "8080", "--directory", str(OUT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env={k: v for k, v in os.environ.items() if k != "KAGGLE_API_TOKEN"})    # only the Kaggle CLI gets that token
    folder, job_file, ran = HERE, Path(os.environ.get("STAGE_JOB", HERE / "job.json")), []
    job = json.loads(job_file.read_text())
    limit = deadline(job)
    say(f"chain start: first job {job_id(job)}; nothing starts after {time.strftime('%Y-%m-%d %H:%M', time.gmtime(limit))} UTC")
    while time.time() < limit:
        if job is not None and job_id(job) not in ran:
            ran.append(job_id(job))                           # once, also when it fails
            run(folder, job_file, limit)
            say(f"chain: waiting for a job with a new id on the main branch, checked every {POLL:g} s. Jobs run so far: {ran}")
        else:
            if folder is not None and folder != HERE:
                shutil.rmtree(folder.parent if not LOCAL else folder, ignore_errors=True)    # code that brought no new job
            time.sleep(POLL)
        folder, job_file = latest()
        job = json.loads(job_file.read_text()) if job_file else None
        if job is not None:
            limit = deadline(job)
    say(f"all sessions finished: the chain reached its deadline, {len(ran)} jobs ran: {ran}")
    (OUT / "DONE").touch()
    while not LOCAL:                                          # keep serving the results until the app is stopped
        time.sleep(3600)


def self_check():
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        branch = root / "main"                                # stands in for the main branch: a job file and a stage runner
        branch.mkdir()
        (branch / "run_stage.py").write_text(
            "import json, os, pathlib, sys, time\n"
            "job = json.loads((pathlib.Path(__file__).parent / 'job.json').read_text())\n"
            "out = pathlib.Path(os.environ['STAGE_OUT']); out.mkdir(parents=True)\n"
            "assert os.environ['STAGE_CHAINED'] == '1' and float(os.environ['STAGE_DEADLINE']) > time.time()\n"
            "assert os.environ['STAGE_JOB'] == str(pathlib.Path(__file__).parent / 'job.json'), 'the job file of this code'\n"
            "for target in (out / 'STATUS', pathlib.Path(os.environ['STAGE_STATUS_ALSO'])):\n"
            "    open(target, 'a').write(f\"made-up job {job['id']}: all sessions finished: 1 done, 0 failed\\n\")\n"
            "(out / 'DONE').touch()\n"
            "sys.exit(job.get('exit', 0))\n")
        soon = lambda seconds: datetime.fromtimestamp(time.time() + seconds).astimezone().isoformat()
        write = lambda job: (branch / "job.json").write_text(json.dumps(job))
        write({"id": "first", "stage": "made-up", "chain_deadline_utc": soon(60)})
        here = root / "start"                                 # the code the container started with
        shutil.copytree(branch, here)
        shutil.copy(__file__, here / "chain.py")
        env = {**{k: v for k, v in os.environ.items() if k != "STAGE_JOB"}, "CHAIN_SOURCE": str(branch), "CHAIN_OUT": str(root / "out"),
               "CHAIN_SCRATCH": str(root / "scratch"), "CHAIN_POLL_SECONDS": "0.3"}
        chain = subprocess.Popen([sys.executable, str(here / "chain.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        status = root / "out" / "STATUS"
        wait = lambda text: next(i for i in range(200) if (status.exists() and text in status.read_text()) or time.sleep(0.1))
        wait("job first ended")
        time.sleep(1.0)                                       # several checks of the branch: the same id must not run again
        write({"id": "second", "stage": "made-up", "exit": 3, "chain_deadline_utc": soon(60)})
        wait("job second ended, exit code 3")
        write({"id": "first", "stage": "made-up", "chain_deadline_utc": soon(2.5)})      # an id that ran already, and an earlier deadline
        output, _ = chain.communicate(timeout=60)
        text = status.read_text()
        print(text)
        assert chain.returncode == 0 and (root / "out" / "DONE").exists(), output[-2000:]
        assert text.count("==== job first: stage made-up") == 1 and text.count("==== job second: stage made-up") == 1, "a job runs once"
        assert text.count("made-up job first") == 1 and text.count("made-up job second") == 1, "each job's lines are in the shared STATUS"
        assert (root / "out/first/DONE").exists() and (root / "out/second/STATUS").exists(), "each job has its own results folder"
        assert text.strip().splitlines()[-1].endswith("all sessions finished: the chain reached its deadline, 2 jobs ran: ['first', 'second']")
        assert len(list((root / "scratch").glob("code-*"))) <= 2 and "could not read" not in text, "code that brought no new job is removed"

        write({"id": "late", "stage": "made-up", "chain_deadline_utc": soon(-5)})         # started after the deadline: nothing runs
        shutil.copy(branch / "job.json", here / "job.json")
        late = subprocess.run([sys.executable, str(here / "chain.py")], env={**env, "CHAIN_OUT": str(root / "out2")}, capture_output=True, text=True, timeout=60)
        text = (root / "out2" / "STATUS").read_text()
        assert late.returncode == 0 and "==== job" not in text and "0 jobs ran" in text and (root / "out2" / "DONE").exists(), text
    print("chain self-check pass")


if __name__ == "__main__":
    self_check() if "--self-check" in sys.argv else main()
