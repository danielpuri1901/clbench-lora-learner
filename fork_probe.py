"""Platform probe of the fork stage: can a live Daytona sandbox be copied? Exploratory. It runs in Harbor's Python,
which has the Daytona client (the 0.x line that Harbor pins).

    python fork_probe.py <result.json> <run label> <vm snapshot> [<more tries as JSON>]

More tries, used only when the first try cannot create a VM sandbox: {"targets": ["us"], "vm_image": "ubuntu:22.04"}.
Each target is a region to create the VM sandbox in. vm_image makes a VM snapshot of our own from that image, in the default region.

A1 hot fork:  a Linux VM sandbox with a counter process and a file; 4 forks; in each fork: does the process live and go on from
              the fork point, is the file there, is a write in one fork absent in another; seconds per fork.
A2 cold copy: a container sandbox with changed files; stop it; snapshot it; 2 sandboxes from the snapshot; compare the files.
A refusal by the tier, the key or the API is a finding: its type, status and message are recorded and the probe moves on.
The result file is written after every step, so a probe that is stopped at its time limit still reports.
Everything the probe creates carries the run label and is deleted at the end.
"""
import asyncio, json, os, sys, time, urllib.error, urllib.request

RESULT, RUN, VM_SNAPSHOT = sys.argv[1], sys.argv[2], sys.argv[3]
EXTRA = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
API = os.environ.get("DAYTONA_API_URL", "https://app.daytona.io/api").rstrip("/")
OUT = {"a1_hot_fork": [], "a2_cold_copy": [], "deleted_sandboxes": 0, "deleted_snapshots": 0}
LABELS = {"smoke_run": RUN}
COUNTER = "nohup sh -c 'i=0; while true; do i=$((i+1)); echo $i > /tmp/counter; sleep 1; done' >/dev/null 2>&1 &"


def note(test, step, ok, **more):
    OUT[test].append({"step": step, "ok": ok, **more})
    with open(RESULT, "w") as f:
        json.dump(OUT, f, indent=1)


def refusal(why):
    status = getattr(why, "status_code", None) or getattr(why, "status", None) or getattr(why, "code", None)
    body = why.read().decode("utf-8", "replace") if isinstance(why, urllib.error.HTTPError) else str(why)
    return {"error": type(why).__name__, "status": status if isinstance(status, int) else None, "message": body[:400]}


async def sh(sandbox, command, timeout=60):
    return ((await sandbox.process.exec(command, timeout=timeout)).result or "").strip()


async def call(daytona, sandbox, action, name):
    """Fork or snapshot a sandbox: through the client when it has the call, else through the REST route. Returns (result, how)."""
    for method in ({"fork": ("fork", "_experimental_fork"), "snapshot": ("create_snapshot", "_experimental_create_snapshot")}[action]):
        if hasattr(sandbox, method):
            return await getattr(sandbox, method)(name), method
    request = urllib.request.Request(f"{API}/sandbox/{sandbox.id}/{action}", json.dumps({"name": name}).encode(),
                                     {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["DAYTONA_API_KEY"]})
    data = json.load(await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=180)))
    return (await daytona.get(data["id"]) if action == "fork" else None), "REST"


async def remove(sandboxes):
    for sandbox in sandboxes:
        try:
            await sandbox.delete()
            OUT["deleted_sandboxes"] += 1
        except Exception:
            pass


async def hot_fork(daytona, params, snapshot=VM_SNAPSHOT, where=""):
    """Returns True when the VM sandbox was created, so the caller knows whether another try makes sense."""
    test, made = "a1_hot_fork", []
    try:
        began = time.time()
        source = await daytona.create(params=params(snapshot=snapshot, labels=LABELS, auto_stop_interval=15), timeout=180)
        made.append(source)
        note(test, f"create a VM sandbox from {snapshot}{where}", True, seconds=round(time.time() - began, 1))
        await sh(source, COUNTER + " echo started")
        await sh(source, "echo source > /tmp/probe.txt")
        await asyncio.sleep(4)
        forks = []
        for i in range(4):
            at_fork, began = await sh(source, "cat /tmp/counter"), time.time()
            try:
                child, how = await call(daytona, source, "fork", f"probe-{RUN}-fork{i}")
            except Exception as why:
                note(test, f"fork {i}", False, **refusal(why))
                break
            took = round(time.time() - began, 1)
            made.append(child)
            first = await sh(child, "cat /tmp/counter 2>/dev/null || echo none")
            await asyncio.sleep(3)
            second = await sh(child, "cat /tmp/counter 2>/dev/null || echo none")
            numbers = first.isdigit() and second.isdigit() and at_fork.isdigit()
            note(test, f"fork {i}", True, how=how, seconds=took, counter_at_fork=at_fork, counter_in_fork=[first, second],
                 process_alive=bool(numbers and int(second) > int(first)), went_on_from_fork_point=bool(numbers and int(first) >= int(at_fork)),
                 file_same=(await sh(child, "cat /tmp/probe.txt 2>/dev/null")) == "source")
            await sh(child, f"echo {i} > /tmp/only_{i}")
            forks.append(child)
        if len(forks) >= 2:
            other = await sh(forks[1], "cat /tmp/only_0 2>/dev/null || echo absent")
            origin = await sh(source, "cat /tmp/only_0 2>/dev/null || echo absent")
            note(test, "a write in one fork is not seen in another fork or in the source", other == "absent" and origin == "absent")
    except Exception as why:
        note(test, f"stopped{where}", False, **refusal(why))
    finally:
        await remove(made)
    return bool(made)


async def more_hot_forks(daytona, params):
    """A1 again after the first try could not create a VM sandbox: other regions first, then a VM snapshot of our own."""
    test = "a1_hot_fork"
    for target in EXTRA.get("targets", []):
        other = None
        try:
            from daytona import DaytonaConfig
            other = type(daytona)(DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"], api_url=API, target=target))
            if await asyncio.wait_for(hot_fork(other, params, where=f" in region {target}"), 330):
                return
        except asyncio.TimeoutError:
            note(test, f"time limit in region {target}", False, seconds=330)
        except Exception as why:
            note(test, f"client for region {target}", False, **refusal(why))
        finally:
            try:
                await other.close()
            except Exception:
                pass
    image, name = EXTRA.get("vm_image"), f"probe-{RUN}-vm"
    if not image:
        return
    try:
        began, state = time.time(), None
        request = urllib.request.Request(f"{API}/snapshots", json.dumps({"name": name, "imageName": image, "sandboxClass": "linux-vm"}).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["DAYTONA_API_KEY"]})
        await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=120).read())
        while time.time() - began < 420:
            state = str(getattr(await daytona.snapshot.get(name), "state", "")).lower().split(".")[-1]
            if state == "active" or "fail" in state or "error" in state:
                break
            await asyncio.sleep(5)
        note(test, f"make a VM snapshot from {image}", state == "active", state=state, seconds=round(time.time() - began, 1))
        if state == "active":
            await asyncio.wait_for(hot_fork(daytona, params, snapshot=name, where=" (our own VM snapshot)"), 330)
    except asyncio.TimeoutError:
        note(test, "time limit with our own VM snapshot", False, seconds=330)
    except Exception as why:
        note(test, f"make a VM snapshot from {image}", False, **refusal(why))
    finally:
        try:
            await daytona.snapshot.delete(await daytona.snapshot.get(name))
            OUT["deleted_snapshots"] += 1
        except Exception:
            pass


async def cold_copy(daytona, params):
    test, made, names = "a2_cold_copy", [], []
    try:
        began = time.time()
        box = await daytona.create(params=params(labels=LABELS, auto_stop_interval=15), timeout=180)
        made.append(box)
        note(test, "create a container sandbox", True, seconds=round(time.time() - began, 1))
        files = "cd $HOME/probe && cat a.txt b.bin | sha256sum | cut -c1-16"
        want = await sh(box, "mkdir -p $HOME/probe && cd $HOME/probe && echo changed > a.txt && head -c 1000000 /dev/urandom > b.bin; " + files)
        snapshot = None
        for state in ("stopped", "started"):                 # the docs name the stopped state; try the running one when that is refused
            try:
                await (box.stop() if state == "stopped" else box.start())
                began, name = time.time(), f"probe-{RUN}-{state}"
                _, how = await call(daytona, box, "snapshot", name)
                names.append(name)
                snapshot = name
                note(test, f"snapshot the {state} sandbox", True, how=how, seconds=round(time.time() - began, 1))
                break
            except Exception as why:
                note(test, f"snapshot the {state} sandbox", False, **refusal(why))
        for i in range(2 if snapshot else 0):
            began = time.time()
            try:
                copy = await daytona.create(params=params(snapshot=snapshot, labels=LABELS, auto_stop_interval=15), timeout=180)
                made.append(copy)
                note(test, f"sandbox {i} from the snapshot", True, seconds=round(time.time() - began, 1), files_same=(await sh(copy, files)) == want)
            except Exception as why:
                note(test, f"sandbox {i} from the snapshot", False, **refusal(why))
    except Exception as why:
        note(test, "stopped", False, **refusal(why))
    finally:
        await remove(made)
        for name in names:
            try:
                await daytona.snapshot.delete(await daytona.snapshot.get(name))
                OUT["deleted_snapshots"] += 1
            except Exception:
                pass


async def main():
    from daytona import AsyncDaytona, CreateSandboxFromSnapshotParams
    daytona = AsyncDaytona()
    try:
        made = {}
        for test, seconds in ((hot_fork, 330), (cold_copy, 240)):
            try:
                made[test] = await asyncio.wait_for(test(daytona, CreateSandboxFromSnapshotParams), seconds)
            except asyncio.TimeoutError:
                note({hot_fork: "a1_hot_fork", cold_copy: "a2_cold_copy"}[test], "time limit of this test", False, seconds=seconds)
        if EXTRA and made.get(hot_fork) is False:
            await more_hot_forks(daytona, CreateSandboxFromSnapshotParams)
    finally:
        with open(RESULT, "w") as f:
            json.dump(OUT, f, indent=1)
        try:
            await daytona.close()
        except Exception:
            pass


if __name__ == "__main__":
    asyncio.run(main())
