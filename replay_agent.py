"""A thin terminal agent for Harbor that can start in the middle of a recorded run. Exploratory.

Harbor loads it with  -a replay_agent:ReplayAgent  (this folder must be on PYTHONPATH). Harbor still builds the sandbox,
runs the verifier and writes result.json. The agent is one loop:
  the model proposes one shell command per step, the command runs in the sandbox, its output is cut to a fixed length,
  until the model says done, the step limit, the agent's own time limit, or the task's time limit.
After every step it saves <trial>/agent/steps.json: the model's reply, the command, the output as the model saw it,
the working directory and a hash of the task's files. That file is task text and model text: never for git.

Replay: with replay_path (a steps.json of an earlier run) and k, the agent first runs the first k recorded commands in the
fresh sandbox without the model, puts the first k recorded steps into the message history, and lets the model go on from there.
k = 0 is a plain fresh run. After the replay it hashes the task's files and compares with the hash recorded at step k.

    python3 replay_agent.py --self-check     the real loop and a real replay against a local folder and a scripted model
"""
import asyncio, json, re, shlex, time, urllib.error, urllib.request
from pathlib import Path

try:
    from harbor.agents.base import BaseAgent
except ImportError:                                          # the self-check runs without Harbor
    BaseAgent = object

SYSTEM = """You solve a task in a Linux shell. You work in steps.
In each step, think briefly, then give exactly one command block:
<command>
shell lines, run with bash
</command>
Each block runs in a new non-interactive bash. The working directory is kept between steps; shell variables are not.
Never start an interactive program such as an editor or a pager. Write files with shell commands.
You then get the output of the block, cut to a fixed length.
When the task is finished, reply with <done/> and no command block."""
REMINDER = "No command found. Reply with one <command>...</command> block, or with <done/> when the task is finished."
HASH = ("S=sha256sum; command -v $S >/dev/null 2>&1 || S='shasum -a 256'; cd {dir} 2>/dev/null && "
        "find . -xdev -type f -size -50M -not -path './.git/*' -print0 2>/dev/null | LC_ALL=C sort -z | xargs -0 $S 2>/dev/null | $S | cut -c1-16")


def parse(reply):
    """("command", text), ("done", None) or ("none", None). The thinking part of a reply is not searched."""
    text = reply.split("</think>")[-1]
    blocks = re.findall(r"<command>\s*\n?(.*?)</command>", text, re.S) or re.findall(r"```(?:bash|sh|shell)?[ \t]*\n(.*?)```", text, re.S)
    if blocks and blocks[-1].strip():
        return "command", blocks[-1].strip()
    found = re.search(r"\{.*\}", text, re.S)                # a model trained on Harbor's own agent may answer in that agent's JSON
    if found:
        try:
            data = json.loads(found[0])
            keys = "".join(c.get("keystrokes", "") for c in data.get("commands") or [] if isinstance(c, dict)).strip()
            if keys:
                return "command", keys
            if data.get("task_complete"):
                return "done", None
        except (ValueError, AttributeError):
            pass
    return ("done", None) if re.search(r"<done\s*/?>", text) else ("none", None)


def cut(text, limit):
    return text if len(text) <= limit else text[:limit // 2] + f"\n[... {len(text) - limit} characters cut ...]\n" + text[-limit // 2:]


def chat(api_base, model, messages, max_tokens, timeout=600):
    """One request to the local model server. Returns (reply text, prompt tokens, new tokens), or (None, 0, 0) when it refuses."""
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens}).encode()
    for attempt in range(3):
        try:
            request = urllib.request.Request(f"{api_base}/chat/completions", body, {"Content-Type": "application/json"})
            reply = json.load(urllib.request.urlopen(request, timeout=timeout))
            return reply["choices"][0]["message"]["content"] or "", reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"]
        except urllib.error.HTTPError as error:              # 400: the history no longer fits the context
            if error.code < 500:
                return None, 0, 0
        except OSError:
            pass
        time.sleep(5 * (attempt + 1))
    return None, 0, 0


class ReplayAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "replay-agent"

    def version(self) -> str:
        return "1"

    def __init__(self, logs_dir=None, model_name=None, api_base="http://127.0.0.1:8000/v1", model="", replay_path=None, k=0,
                 lesson_path=None, step_limit=40, output_chars=4000, max_tokens=4096, command_seconds=120, context_tokens=32768, minutes=0,
                 **kwargs):
        if BaseAgent is not object:
            super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.logs_dir = Path(logs_dir)
        self.api_base, self.model, self.k = api_base, model, int(k)
        self.replay_path, self.lesson_path = replay_path, lesson_path
        self.step_limit, self.output_chars, self.max_tokens = int(step_limit), int(output_chars), int(max_tokens)
        self.command_seconds, self.context_tokens, self.minutes = int(command_seconds), int(context_tokens), float(minutes)

    async def setup(self, environment) -> None:
        pass

    async def shell(self, environment, command, cwd):
        """Run one command block. Returns (output with the exit code noted, the working directory after it)."""
        wrapped = f"cd {shlex.quote(cwd)} 2>/dev/null\n{{ {command}\n}} 2>&1\nprintf '\\n__END__ %s %s\\n' \"$?\" \"$(pwd)\""
        try:
            result = await environment.exec(command=f"bash -c {shlex.quote(wrapped)}", timeout_sec=self.command_seconds)
            output = (result.stdout or "") + (result.stderr or "")
        except Exception as why:                             # a command that hangs must not end the run
            return f"[the command did not finish: {type(why).__name__}]", cwd
        ends = list(re.finditer(r"^__END__ (\d+) (.*)$", output, re.M))
        if not ends:                                         # the block left the shell (exit) or bash is missing
            return output.strip() or "[no output]", cwd
        end = ends[-1]                                       # the marker line is taken out wherever the two output streams put it
        output = (output[:end.start()] + output[end.end():]).strip() or "[no output]"
        return (output if end[1] == "0" else f"{output}\n[exit code {end[1]}]"), end[2].strip() or cwd

    async def state(self, environment, start_dir):
        """A short hash of the files under the task's working directory, or None when it cannot be taken."""
        if start_dir in ("", "/"):
            return None
        try:
            result = await environment.exec(command=f"bash -c {shlex.quote(HASH.format(dir=shlex.quote(start_dir)))}", timeout_sec=60)
            value = (result.stdout or "").strip().splitlines()[-1].strip()
            return value if re.fullmatch(r"[0-9a-f]{16}", value) else None
        except Exception:
            return None

    def save(self, record):
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "steps.json").write_text(json.dumps(record))

    async def run(self, instruction, environment, context) -> None:
        began_run = time.time()
        start = await environment.exec(command="pwd", timeout_sec=30)
        start_dir = (start.stdout or "").strip().splitlines()[-1].strip() if (start.stdout or "").strip() else "/"
        cwd, steps, times, tokens_in, tokens_out = start_dir, [], [], 0, 0
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}]
        record = {"start_dir": start_dir, "k": self.k, "replay": None, "lesson": bool(self.lesson_path), "end": None, "steps": steps}

        if self.replay_path and self.k > 0:                  # the recorded commands again, without the model
            old = json.loads(Path(self.replay_path).read_text())["steps"][:self.k]
            for step in old:
                if step["command"] is not None:
                    _, cwd = await self.shell(environment, step["command"], cwd)
                messages += [{"role": "assistant", "content": step["reply"]}, {"role": "user", "content": step["observation"]}]
                steps.append({**step, "replayed": True})
            now, then = await self.state(environment, start_dir), old[-1]["state"]
            record["replay"] = {"steps": len(old), "state": now, "recorded_state": then, "same": (now == then) if now and then else None,
                                "same_directory": cwd == old[-1]["cwd"]}
        if self.lesson_path:
            lesson = Path(self.lesson_path).read_text().strip()
            messages[-1] = {**messages[-1], "content": messages[-1]["content"] + "\n\nA lesson from an earlier failed attempt at this task:\n" + lesson}
        self.save(record)

        misses, last_state = 0, steps[-1]["state"] if steps else None
        while record["end"] is None:
            if len(steps) >= self.step_limit:
                record["end"] = "step limit"
                break
            if self.minutes and time.time() - began_run > 60 * self.minutes:     # the agent's own limit, below the task's limit
                record["end"] = "time limit of the agent"
                break
            began = time.time()
            reply, asked, made = await asyncio.to_thread(chat, self.api_base, self.model, messages, self.max_tokens)
            if reply is None:
                record["end"] = "the model server refused the request"
                break
            times.append(1000 * (time.time() - began))
            tokens_in, tokens_out = tokens_in + asked, tokens_out + made
            kind, command = parse(reply)
            if kind == "done":
                steps.append({"reply": reply, "command": None, "observation": "", "cwd": cwd, "state": last_state, "done": True})
                record["end"] = "done"
            else:
                if kind == "none":
                    misses, observation = misses + 1, REMINDER
                else:
                    output, cwd = await self.shell(environment, command, cwd)
                    misses, observation, last_state = 0, cut(output, self.output_chars), await self.state(environment, start_dir)
                steps.append({"reply": reply, "command": command, "observation": observation, "cwd": cwd, "state": last_state})
                messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": observation}]
                if misses > 2:
                    record["end"] = "no command in three replies"
                elif asked + made + len(observation) // 3 + self.max_tokens + 300 > self.context_tokens:
                    record["end"] = "context limit"
            self.save(record)
            if context is not None:                          # kept current: Harbor may stop this run at the task's time limit
                context.n_input_tokens, context.n_output_tokens = tokens_in, tokens_out
                context.metadata = {"n_episodes": len(times), "api_request_times_msec": times, "replayed_steps": len(steps) - len(times),
                                    "end": record["end"]}
        self.save(record)


# ---- self-check: the real loop against a local folder and a scripted model ------------------------------------------------------

def self_check():
    import http.server, subprocess, tempfile, threading, types

    class Local:
        """Stands in for a Harbor environment: it runs the command on this machine, in a folder of its own."""
        def __init__(self, folder):
            self.folder = folder

        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            done = subprocess.run(["bash", "-c", command], cwd=self.folder, capture_output=True, text=True, timeout=timeout_sec)
            return types.SimpleNamespace(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode)

    script = ["I make a folder.\n<command>\nmkdir work && cd work && echo a > a.txt\n</command>",
              "<think>plan <command>echo wrong</command></think>\n<command>\necho b >> a.txt; cat a.txt; pwd\n</command>",
              "No block here.",
              "```bash\nseq 1 3000\n```",
              '{"analysis": "x", "commands": [{"keystrokes": "echo c > c.txt\\n", "duration": 0.1}], "task_complete": false}',
              "All done.\n<done/>"]
    seen = []

    class Model(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body["messages"])
            turns = sum(m["role"] == "assistant" for m in body["messages"])
            reply = {"choices": [{"message": {"content": script[turns]}}], "usage": {"prompt_tokens": 100 * (turns + 1), "completion_tokens": 20}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *_):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    assert parse(script[0]) == ("command", "mkdir work && cd work && echo a > a.txt") and parse(script[1])[1].startswith("echo b"), "thinking is not searched"
    assert parse(script[2]) == ("none", None) and parse(script[3]) == ("command", "seq 1 3000") and parse(script[4]) == ("command", "echo c > c.txt")
    assert parse(script[5]) == ("done", None) and parse('{"commands": [], "task_complete": true}') == ("done", None)
    assert len(cut("x" * 9000, 4000)) < 4100 and cut("short", 4000) == "short"

    def play(folder, logs, **options):
        agent = ReplayAgent(logs_dir=logs, api_base=base, model="m", **options)
        context = types.SimpleNamespace(n_input_tokens=None, n_output_tokens=None, metadata=None)
        asyncio.run(agent.run("Make the files.", Local(folder), context))
        return json.loads((Path(logs) / "steps.json").read_text()), context

    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        for name in ("a", "b", "c", "d", "e"):
            (root / name).mkdir()
        first, context = play(root / "a", root / "a-logs")
        steps = first["steps"]
        assert first["end"] == "done" and len(steps) == 6 and [s["command"] is None for s in steps] == [False, False, True, False, False, True]
        assert (root / "a/work/a.txt").read_text() == "a\nb\n" and (root / "a/work/c.txt").exists(), "the working directory is kept between steps"
        assert steps[1]["cwd"].endswith("/a/work") and "a\nb" in steps[1]["observation"] and steps[2]["observation"] == REMINDER
        assert "characters cut" in steps[3]["observation"] and len(steps[3]["observation"]) < 4100, "long output is cut"
        assert steps[0]["state"] != steps[1]["state"] and steps[3]["state"] == steps[1]["state"] and steps[4]["state"] != steps[3]["state"]
        assert context.metadata["n_episodes"] == 6 and context.n_input_tokens == 2100 and context.metadata["end"] == "done"

        calls = len(seen)                                    # replay the first 2 steps in a fresh folder, then the model goes on
        second, context = play(root / "b", root / "b-logs", replay_path=str(root / "a-logs/steps.json"), k=2)
        assert second["replay"] == {"steps": 2, "state": steps[1]["state"], "recorded_state": steps[1]["state"], "same": True, "same_directory": False}, second["replay"]
        assert len(seen) - calls == 4 and context.metadata["replayed_steps"] == 2 and context.metadata["n_episodes"] == 4, "no model call for the replayed steps"
        assert seen[calls][2] == {"role": "assistant", "content": script[0]} and seen[calls][3]["content"] == steps[0]["observation"], "the recorded history is restored"
        assert (root / "b/work/a.txt").read_text() == "a\nb\n" and (root / "b/work/c.txt").exists() and second["end"] == "done"
        assert [s.get("replayed", False) for s in second["steps"]] == [True, True, False, False, False, False]

        (root / "d/extra.txt").write_text("this folder did not start empty")     # a replay that ends in another state is reported
        third, _ = play(root / "d", root / "d-logs", replay_path=str(root / "a-logs/steps.json"), k=2, step_limit=3)
        assert third["replay"]["same"] is False and third["end"] == "step limit" and len(third["steps"]) == 3

        (root / "lesson.txt").write_text("Check the file twice.")
        calls = len(seen)
        fourth, _ = play(root / "e", root / "e-logs", replay_path=str(root / "a-logs/steps.json"), k=1, lesson_path=str(root / "lesson.txt"))
        assert seen[calls][-1]["content"].endswith("A lesson from an earlier failed attempt at this task:\nCheck the file twice.") and fourth["lesson"]
        zero, _ = play(root / "c", root / "c-logs", replay_path=str(root / "a-logs/steps.json"), k=0)
        assert zero["replay"] is None and len(zero["steps"]) == 6, "k = 0 is a plain fresh run"
        (root / "g").mkdir()
        short, _ = play(root / "g", root / "g-logs", minutes=1e-6)
        assert short["end"] == "time limit of the agent" and len(short["steps"]) == 0, short["end"]

        class Stuck(Local):                                  # a command that hangs; and text on the error stream after the marker
            async def exec(self, command, **options):
                if "seq 1 3000" in command:
                    raise TimeoutError
                result = await super().exec(command, **options)
                result.stderr = "a warning of the outer shell\n"
                return result
        agent = ReplayAgent(logs_dir=root / "f-logs", api_base=base, model="m")
        (root / "f").mkdir()
        asyncio.run(agent.run("x", Stuck(root / "f"), None))
        stuck = json.loads((root / "f-logs/steps.json").read_text())["steps"]
        assert "did not finish: TimeoutError" in stuck[3]["observation"] and stuck[1]["cwd"].endswith("/f/work") and "__END__" not in stuck[1]["observation"]
        assert stuck[1]["observation"].endswith("a warning of the outer shell"), stuck[1]["observation"]
    server.shutdown()
    print("replay_agent self-check pass")


if __name__ == "__main__":
    import sys
    if "--self-check" in sys.argv:
        self_check()
