"""Check the system against a fake model server and stand-ins for the benchmark's two modules.

Run: python3 test_system.py
"""
import importlib, subprocess, sys, tempfile, time, types, urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

HERE = Path(__file__).parent
PORT = 8179


@dataclass
class Observation:
    content: str
    instance_complete: bool = True


@dataclass
class Query:
    prompt: str
    response_schema: type


@dataclass
class Response:
    action: BaseModel
    metadata: Optional[dict] = None


class PokerAction(BaseModel):
    thinking: str
    action: str
    amount: Optional[int] = None


def load_system():
    """Import lora_online as src.systems.lora_online, the place it has inside the benchmark."""
    registry = {}
    interface = types.ModuleType("src.interface")
    interface.ContinualLearningSystem, interface.Observation, interface.Query, interface.Response = object, Observation, Query, Response
    reg = types.ModuleType("src.registry")
    reg.register_system = lambda name: lambda cls: registry.setdefault(name, cls)
    for name in ("src", "src.systems"):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = []
    sys.modules["src.systems"].__path__ = [str(HERE)]
    sys.modules["src.interface"], sys.modules["src.registry"] = interface, reg
    importlib.import_module("src.systems.lora_online")
    return registry["lora_online"]


def main():
    log = tempfile.TemporaryFile()
    server = subprocess.Popen([sys.executable, str(HERE / "model_server.py"), str(PORT), "--fake"], stdout=log, stderr=log)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1); break
            except OSError:
                time.sleep(0.1)
        System = load_system()
        system = System(url=f"http://127.0.0.1:{PORT}")
        system.reset()
        query = Query("You hold A K. Act.", PokerAction)

        assert system.respond(query).action.action == "CALL"
        system.observe(Observation("opponent called", instance_complete=False))
        assert len(system.messages) == 3 and not system.updates          # instance still open: turns kept, no update
        system.respond(query)
        system.observe(Observation("you won 20", instance_complete=True))
        assert system.messages == [] and len(system.updates) == 1        # instance done: one update, prompt emptied
        assert system.updates[0]["loss_after"] < system.updates[0]["loss_before"]

        system.reset()
        assert system.updates == []

        control = System(url=f"http://127.0.0.1:{PORT}", learn=False)
        control.respond(query)
        control.observe(Observation("you lost 10", instance_complete=True))
        assert control.messages == [] and control.updates == []          # control: never updates
        print("test_system pass")
    finally:
        server.kill()


if __name__ == "__main__":
    main()
