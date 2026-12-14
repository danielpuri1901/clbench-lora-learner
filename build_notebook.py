"""Write notebooks/lora-online-poker.ipynb from the source files, so Kaggle runs exactly this repo's code.

Run: python3 build_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
W = "/kaggle/working"

MD = """# LoRA online learner on Continual Learning Bench: poker quick test

Question: does a system that stores experience in LoRA weights, not in the prompt, show a gain on the benchmark?

Benchmark: https://github.com/pgasawa/continual-learning-bench (Apache 2.0), paper arXiv 2606.05661.
System: after each finished poker hand the model server trains a LoRA adapter on that hand, then the prompt is emptied.
Gain = stateful reward minus stateless reward. In the stateless run the adapter is reset after every hand.
Model: Qwen3-4B, 4-bit, one T4. Replies are forced to valid JSON with lm-format-enforcer.
"""
SETUP = f"""# 1. Libraries (into the Kaggle VM)
!pip install -q peft bitsandbytes accelerate lm-format-enforcer uv 2>&1 | tail -2
!mkdir -p {W}/lora_online
"""
START = f"""# 5. Start the model server (about 4 minutes), fetch the benchmark, add the system to it
import subprocess, sys, time, urllib.request
subprocess.run(["pkill", "-f", "{W}/model_server.py"]); time.sleep(3)   # stop a server from an earlier run of this cell
log = open("{W}/model_server.log", "w")
server = subprocess.Popen([sys.executable, "{W}/model_server.py", "8001"], stdout=log, stderr=subprocess.STDOUT)
for _ in range(180):
    assert server.poll() is None, open("{W}/model_server.log").read()[-3000:]
    try:
        urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=2); break
    except OSError:
        time.sleep(5)
else:
    raise SystemExit("server did not start in 15 minutes")
print("model server ready")
!rm -rf {W}/clb && git clone -q --depth 1 https://github.com/pgasawa/continual-learning-bench {W}/clb
!git -C {W}/clb rev-parse HEAD
!cd {W}/clb && uv sync -q --python 3.13 --extra poker 2>&1 | tail -3
!cp -r {W}/lora_online {W}/clb/src/systems/lora_online
"""
RUN = f"""# 6. Wiring check, then the quick test: 5 hands x 3 runs, stateful and stateless, one at a time
!cd {W}/clb && uv run clbench smoke exploitable_poker -s lora_online --schedule quick_test 2>&1 | tail -15
!cd {W}/clb && uv run clbench run exploitable_poker --schedule quick_test --system lora_online --max-workers 1 --no-live-dashboard --no-live-server 2>&1 | tail -45
"""
REPORT = f"""# 7. What the model server did: calls, errors, and the loss of each adapter update
import json
lines = open("{W}/model_server.log").read().splitlines()
updates = [json.loads(l.split(" ", 1)[1]) for l in lines if l.startswith("/update ")]
print(sum(l.startswith("/generate") for l in lines), "generate |", len(updates), "update |",
      sum(l.startswith("/reset") for l in lines), "reset |", sum(l.startswith("error") for l in lines), "errors")
for l in [l for l in lines if l.startswith("error")][:5]:
    print(l)
calls = [json.loads(l.split(" ", 1)[1]) for l in lines if l.startswith("/generate ")]
if calls:
    print("reply tokens: mean", round(sum(c["reply_tokens"] for c in calls) / len(calls)), "| at the limit", sum(c["reply_tokens"] >= 600 for c in calls),
          "| longest prompt", max(c["prompt_tokens"] for c in calls))
if updates:
    mean = lambda key: sum(u[key] for u in updates) / len(updates)
    print(f"update loss, mean of {{len(updates)}}: before {{mean('loss_before'):.3f}} after {{mean('loss_after'):.3f}} | tokens per update {{mean('tokens'):.0f}}")
"""


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source.splitlines(True)}


def writefile(path, target):
    return code(f"%%writefile {target}\n" + (HERE / path).read_text())


cells = [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(True)}, code(SETUP),
         writefile("model_server.py", f"{W}/model_server.py"),
         writefile("lora_online/__init__.py", f"{W}/lora_online/__init__.py"),
         writefile("lora_online/system.py", f"{W}/lora_online/system.py"),
         code(START), code(RUN), code(REPORT)]
notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}
(HERE / "notebooks" / "lora-online-poker.ipynb").write_text(json.dumps(notebook, indent=1))
print("wrote notebooks/lora-online-poker.ipynb")
