"""Checks of the second attempt's code that need no GPU and no benchmark: the system against a fake model server
and stand-ins for the benchmark's two modules, the stage plan, the result copier, and the contract with the referee.

Run: python3 test_system.py
"""
import importlib, importlib.util, json, subprocess, sys, tempfile, time, types, urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

HERE = Path(__file__).parent
PORT = 8179
URL = f"http://127.0.0.1:{PORT}"


@dataclass
class Observation:
    content: str
    instance_complete: bool = True


@dataclass
class Query:
    prompt: str
    response_schema: type
    metadata: Optional[dict] = None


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
    return importlib.import_module("src.systems.lora_online.system"), registry["lora_online"]


def load_file(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BET = {"legal_actions": ["FOLD", "CALL", "RAISE"], "chips_to_call": 5, "min_raise": 20, "max_raise": 1000, "pot": 15,
       "position": "Button / small blind"}
FREE = {"legal_actions": ["FOLD", "CHECK", "RAISE"], "chips_to_call": 0, "min_raise": 20, "max_raise": 990, "pot": 40, "position": "Big blind"}
END = "Hand 3 complete: You LOST!\n\nFinal pot: 80 chips\nNet chip change this hand: -30 chips\nTotal profit: -30 chips"


def query(metadata, prompt="state"):
    return Query(prompt, PokerAction, metadata)


def test_menu(mod):
    assert {k: v[:2] for k, v in mod.menu(BET).items()} == {"A": ("FOLD", None), "B": ("CALL", None), "C": ("RAISE", 20), "D": ("RAISE", 30)}
    assert {k: v[:2] for k, v in mod.menu(FREE).items()} == {"B": ("CHECK", None), "C": ("RAISE", 20), "D": ("RAISE", 40)}   # no free fold
    short = {**FREE, "min_raise": 1000, "max_raise": 990}
    assert {k: v[:2] for k, v in mod.menu(short).items()} == {"B": ("CHECK", None), "C": ("RAISE", 990)}                    # all-in only
    assert list(mod.menu({**BET, "legal_actions": ["FOLD", "CALL"]})) == ["A", "B"]
    assert mod.fixed_choice("cc", mod.menu(FREE), False) == "B" and mod.fixed_choice("minraise", mod.menu(FREE), True) == "C"
    assert mod.fixed_choice("betonce", mod.menu(FREE), False) == "C" and mod.fixed_choice("betonce", mod.menu(FREE), True) == "B"
    assert mod.fixed_choice("minraise", mod.menu({**BET, "legal_actions": ["FOLD", "CALL"]}), False) == "B"


def play_hand(system):
    """Two decisions and the end of the hand. Returns the actions."""
    first = system.respond(query(BET)).action
    system.observe(Observation("Action taken", instance_complete=False))
    second = system.respond(query(FREE)).action
    system.observe(Observation(END + "\n\nAdditional auto-resolved hand while advancing to the next prompt:\nHand 4 complete: You WON!\n"
                               "Net chip change this hand: +5 chips", instance_complete=True))
    return first, second


def test_fixed(System):
    for arm, want in (("cc", ["CALL", "CHECK"]), ("minraise", ["RAISE", "RAISE"]), ("betonce", ["RAISE", "CHECK"])):
        system = System(arm=arm, opponent="fit_or_fold", seed=2000, url="http://127.0.0.1:1")      # no server: a fixed arm must not call one
        system.reset()
        assert [a.action for a in play_hand(system)] == want, arm
        assert system.messages == [] and system.updates == []
    assert play_hand(system)[0].amount == 20                                                     # betonce bets again in the next hand


def test_model_arms(System, mod):
    none = System(arm="none", opponent="calling_station", seed=2000, url=URL)
    none.reset()
    actions = [a.action for _ in range(40) for a in play_hand(none)]
    assert none.updates == [] and {"RAISE", "FOLD"} & set(actions), "the none arm samples from the scores and never trains"
    assert sum(a in ("CALL", "CHECK") for a in actions) > 30, "the fake server prefers B"
    again = System(arm="none", opponent="calling_station", seed=2000, url=URL)
    again.reset()
    assert [a.action for _ in range(40) for a in play_hand(again)] == actions, "the same seed gives the same play"

    oracle = System(arm="oracle", opponent="fit_or_fold", seed=2000, url=URL)
    oracle.reset()
    oracle.respond(query(BET))
    oracle.observe(Observation("Action taken", instance_complete=False))
    oracle.respond(query(FREE))
    users = [m["content"] for m in oracle.messages if m["role"] == "user"]
    assert users[0].startswith(mod.ORACLE["fit_or_fold"]) and "Opponent profile" not in users[1]
    assert users[0].endswith("Options:\nA. FOLD\nB. CALL (5 chips)\nC. RAISE to 20\nD. RAISE to 30\nAnswer with one letter.")
    assert [m["content"] in "ABCD" for m in oracle.messages if m["role"] == "assistant"] == [True, True]

    sd = System(arm="sd", opponent="calling_station", seed=2003, config="lr1.5e-4_m8", lr=1.5e-4, replay_m=8, url=URL)
    sd.reset()
    play_hand(sd)
    echo = sd.updates[0]["echo"]
    assert len(sd.updates) == 1 and sd.messages == [] and sd.decisions == []
    assert echo == {"rule": "sd", "decisions": 2, "reward": -3.0, "seat": "Button / small blind", "result_has_later_hand": False,
                    "transcript_turns": 5, "first_decision_turns": 1, "second_decision_turns": 3}, echo
    play_hand(sd)
    assert sd.get_run_artifacts()["updates"] == 2

    frozen = System(arm="sd", opponent="fit_or_fold", seed=3003, config="lr1.5e-4_m8", mode="frozen", trained_on="calling_station",
                    train_seed=2003, url=URL)
    frozen.reset()                                                # the server still holds the adapter of the session above
    play_hand(frozen)
    assert frozen.updates == [], "a frozen session trains nothing"
    stranger = System(arm="sd", opponent="fit_or_fold", seed=3004, config="lr1.5e-4_m8", mode="frozen", trained_on="calling_station",
                      train_seed=2004, url=URL)
    try:
        stranger.reset()
        raise SystemExit("expected a refusal: the server holds another session's adapter")
    except RuntimeError as error:
        assert "409" in str(error), error

    retry = System(arm="none", opponent="calling_station", seed=1, url=URL)
    retry.reset()
    retry.respond(query(BET))
    retry.observe(Observation("Invalid poker action: bad raise\nThe hand state was not changed.", instance_complete=False))
    assert retry.messages == [] and retry.decisions == [] and retry.invalid == 1
    assert retry.respond(query(BET)).action.action == "CALL" and len(retry.messages) == 2 and retry.decisions == []

    for bad in (dict(arm="weights"), dict(arm="cc", mode="frozen"), dict(arm="sd", mode="frozen"), dict(arm="oracle", opponent="x")):
        try:
            System(**bad)
            raise SystemExit(f"expected ValueError for {bad}")
        except ValueError:
            pass


def test_plan_and_contract(mod):
    stage, referee = load_file("run_stage"), load_file("referee")
    both = list(referee.OPPONENTS)
    assert stage.HANDS == referee.HANDS and stage.EVAL_HANDS == referee.EVAL_HANDS and stage.EVAL_SEED_SHIFT == referee.EVAL_SEED_SHIFT
    assert list(stage.TEST_SEEDS) == list(referee.TEST_SEEDS) and list(stage.DEV_SEEDS) == list(referee.DEV_SEEDS)
    assert set(stage.FIXED) | {"none"} == set(referee.FIXED) and stage.LEARNERS == referee.LEARNERS == mod.LEARNERS
    cpu, chains = stage.plan("controls+gate", both)
    assert len(cpu) == 3 * 2 * 20 and len(chains) == 2 * 2 * 20 + 1
    assert len(stage.plan("dev", both)[1]) == 5 * 2 * 5
    stage.JOB["configs"].update(sd="lr1.5e-4_m8", pg="lr1e-5_m8")
    chains = stage.plan("test", both)[1]
    assert len(chains) == 3 * 2 * 20 and all(len(c) == 3 for c in chains)
    queues = stage.assign(chains, 4)
    assert [k for k, _ in queues] == ["all", "down_proj", "down_proj", "down_proj"]
    assert {s["arm"] for c in queues[0][1] for s in c} == {"naive"} and sum(len(q) for _, q in queues) == 120
    assert stage.assign(stage.plan("gate", both[:1])[1], 4)[0][0] == "down_proj" and stage.assign([], 4) == []
    train, own, other = chains[0]
    assert stage.params(train, 8001) == {"arm": "sd", "opponent": "calling_station", "seed": 2000, "config": "lr1.5e-4_m8",
                                         "mode": "online", "lr": 1.5e-4, "replay_m": 8, "url": "http://127.0.0.1:8001"}
    assert (own["opponent"], other["opponent"], own["seed"], own["trained_on"], own["train_seed"]) == \
        ("calling_station", "fit_or_fold", 3000, "calling_station", 2000)
    assert "lr" not in stage.params(stage.session("naive", "fit_or_fold", 2000, "first-attempt"), 8001)

    # The referee must read a trace that carries these schedule ids and parameters, and the system must accept the parameters.
    with tempfile.TemporaryDirectory() as root:
        for i, s in enumerate(chains[0] + [stage.session("cc", "fit_or_fold", 2001)]):
            trace = {"status": "completed", "schedule": stage.schedule_id(s), "system": {"params": stage.params(s, 8001)},
                     "execution": {"wall_duration_seconds": 9.5, "usage": {"big": 1}}, "task_brief": {"objective": "secret text"},
                     "instance_outcomes": [{"instance_id": f"h{n}", "reward": 0.5, "metadata": {}} for n in range(s["hands"])],
                     "interactions": [{"query": {"prompt": "secret prompt", "metadata": {"min_raise": 20, "pot": 40}},
                                       "response": {"action": {"action": "RAISE", "amount": 20, "thinking": "menu C"}},
                                       "observation": {"content": "Action taken"}}]}
            for folder, content in ((f"full/g{i}", trace), (f"slim/g{i}", stage.slim_trace(trace))):
                (Path(root) / folder).mkdir(parents=True)
                (Path(root) / folder / "run_0000.json").write_text(json.dumps(content))
        full, slim = referee.load(Path(root) / "full"), referee.load(Path(root) / "slim")
        assert full == slim, "the referee must read the same from a slim trace as from the full trace"
        assert "secret" not in (Path(root) / "slim/g0/run_0000.json").read_text(), "a slim trace holds no prompt"
        keys = set(full)
    assert keys == {("sd", "online", "calling_station", 2000, None), ("sd", "frozen", "calling_station", 2000, "calling_station"),
                    ("sd", "frozen", "fit_or_fold", 2000, "calling_station"), ("cc", "online", "fit_or_fold", 2001, None)}, keys


def test_fetch():
    fetch = load_file("fetch_results")
    page = '<ul><li><a href="STATUS">STATUS</a></li><li><a href="clb_results/">clb_results/</a></li><li><a href="../x">x</a></li>' \
           '<li><a href="a%20b.log">a b.log</a></li><li><a href="/etc/passwd">p</a></li></ul>'
    assert fetch.links(page) == ["STATUS", "clb_results/", "a b.log"]
    assert all(fetch.SKIP.search(x) for x in ("clb_results/", "failed_traces/", ".gitignore"))
    assert not any(fetch.SKIP.search(x) for x in ("STATUS", "logs/", "run_0000.json", "slim/", "raw_traces.tar.gz"))


def main():
    mod, System = load_system()
    test_menu(mod)
    test_fixed(System)
    test_plan_and_contract(mod)
    test_fetch()
    log = tempfile.TemporaryFile()
    server = subprocess.Popen([sys.executable, str(HERE / "model_server.py"), str(PORT), "--fake"], stdout=log, stderr=log)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(f"{URL}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        test_model_arms(System, mod)
        print("test_system pass")
    finally:
        server.kill()


if __name__ == "__main__":
    main()
