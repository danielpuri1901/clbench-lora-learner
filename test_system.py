"""Checks of the second attempt's code that need no GPU and no benchmark: the system against a fake model server
and stand-ins for the benchmark's two modules, the stage plan, the result copier, and the contract with the referee.

Run: python3 test_system.py              about 2 seconds
     python3 test_system.py --rehearse   also plays the stages "controls+gate", "test" and "learn" through run_stage.py with a stand-in
                                         benchmark and the fake model server, then runs the referee on the result (about two minutes)
"""
import importlib, importlib.util, json, os, random, shutil, subprocess, sys, tempfile, time, types, urllib.request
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
       "position": "Button / small blind", "phase": "PREFLOP", "hand_num": 3}
FREE = {"legal_actions": ["FOLD", "CHECK", "RAISE"], "chips_to_call": 0, "min_raise": 20, "max_raise": 990, "pot": 40, "position": "Big blind",
        "phase": "FLOP", "hand_num": 3}
# Made-up hands, with only the two lines the card parser reads: seven-two before the flop, and on a flop that misses it.
PRE = "Your hand: [ 7 ♣ ] [ 2 ♦ ]\nBoard: No cards yet"
FLOP = "Your hand: [ 7 ♣ ] [ 2 ♦ ]\nBoard: [ K ♠ ] [ 9 ♥ ] [ 4 ♣ ]"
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


def test_scripts(mod):
    sc, rng = mod.scripts, random.Random(0)
    assert sc.parse_cards(PRE) == ([(7, 3), (2, 2)], []) and sc.parse_cards(FLOP) == ([(7, 3), (2, 2)], [(13, 0), (9, 1), (4, 3)])
    assert sc.parse_cards("Your hand: [ 10 ♠ ] [ T ♥ ]\nBoard: No cards yet")[0] == [(10, 0), (10, 1)]
    for bad in ("no cards", "Your hand: [ A ♠ ]\nBoard: No cards yet", "Your hand: [ A ♠ ] [ A ♠ ]\nBoard: No cards yet",
                "Your hand: [ A ♠ ] [ K ♠ ]\nBoard: [ 2 ♠ ] [ 3 ♠ ]"):
        try:
            sc.parse_cards(bad)
            raise SystemExit(f"expected an error for the prompt {bad!r}")
        except ValueError:
            pass
    state = lambda **k: {"street": 0, "button": True, "hole": [(7, 3), (2, 2)], "board": [], "pot": 15, "bets": 0, **k}
    board, aces = [(13, 0), (9, 1), (4, 3)], [(14, 0), (14, 1)]
    fof, station = sc.fit_or_fold_script, sc.calling_station_script
    assert fof(state()) == "C" and fof(state(button=False)) == "B", "the steal is for the button only"
    assert fof(state(hole=aces, button=False)) == "D", "a big pair makes the big bet"
    assert fof(state(street=1, board=board, bets=1)) == "C" and fof(state(street=1, board=board, bets=2)) == "B", "one flop bet"
    assert fof(state(street=2, board=board + [(3, 0)], bets=1)) == "B", "no bluff after the flop"
    assert fof(state(street=1, board=board, button=False)) == "C" and fof(state(street=1, board=board, button=False, bets=1)) == "B"
    assert fof(state(street=1, board=board, hole=[(13, 1), (5, 2)], bets=2)) == "D", "top pair bets big"
    assert fof(state(street=1, board=board, hole=[(9, 0), (5, 2)], bets=2)) == "B", "second pair does not"
    assert station(state(hole=aces), rng) == "D" and station(state(), rng) == "B", "aces bet, seven-two does not"
    assert station(state(street=3, board=board + [(3, 0), (8, 1)], hole=[(13, 1), (13, 2)]), rng) == "D"
    assert sc.script_letter("fit_or_fold", state(hole=aces), ["A", "B"], rng) == "B", "a letter that is not offered falls to a smaller action"
    assert sc.script_letter("fit_or_fold", state(hole=aces), ["B", "C"], rng) == "C"


def test_script_arms(System):
    for arm, want in (("script", [("RAISE", 20), ("CHECK", None)]), ("script_other", [("CALL", None), ("CHECK", None)])):
        system = System(arm=arm, opponent="fit_or_fold", seed=2000, url="http://127.0.0.1:1")     # no server: a script must not call one
        system.reset()
        first = system.respond(query(BET, PRE)).action
        system.observe(Observation("Action taken", instance_complete=False))
        second = system.respond(query(FREE, FLOP)).action
        system.observe(Observation(END, instance_complete=True))
        assert [(first.action, first.amount), (second.action, second.amount)] == want, (arm, first, second)
        assert system.updates == [] and system.messages == []
    try:
        system.respond(query(BET, "a prompt without cards"))
        raise SystemExit("expected an error: a script must not guess its cards")
    except ValueError:
        pass


def play_hand(system):
    """Two decisions and the end of the hand. Returns the actions."""
    first = system.respond(query(BET, PRE)).action
    system.observe(Observation("Action taken", instance_complete=False))
    second = system.respond(query(FREE, FLOP)).action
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
    other = System(arm="oracle_other", opponent="fit_or_fold", seed=2000, url=URL)
    other.reset()
    other.respond(query(BET))
    assert other.messages[0]["content"].startswith(mod.ORACLE["calling_station"]), "oracle_other is told about the other opponent"
    assert users[0].endswith("Options:\nA. FOLD\nB. CALL (5 chips)\nC. RAISE to 20\nD. RAISE to 30\nAnswer with one letter.")
    assert [m["content"] in "ABCD" for m in oracle.messages if m["role"] == "assistant"] == [True, True]

    sd = System(arm="sd", opponent="calling_station", seed=2003, config="lr1.5e-4_m8", lr=1.5e-4, replay_m=8, url=URL)
    sd.reset()
    play_hand(sd)
    echo = sd.updates[0]["echo"]
    assert len(sd.updates) == 1 and sd.messages == [] and sd.decisions == []
    assert echo == {"rule": "sd", "decisions": 2, "reward": -3.0, "seat": "Button / small blind", "result_has_later_hand": False,
                    "transcript_turns": 5, "first_decision_turns": 1, "second_decision_turns": 3, "targets": [None, None]}, echo
    play_hand(sd)
    assert sd.get_run_artifacts()["updates"] == 2 and sd.get_run_artifacts()["teacher_agreement"] == {}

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

    teach = System(arm="teach", opponent="fit_or_fold", seed=2003, config="lr1.5e-4_m8", lr=1.5e-4, replay_m=8, url=URL)
    teach.reset()
    for _ in range(30):
        play_hand(teach)
    echo = teach.updates[0]["echo"]
    first, second = echo["targets"]
    assert echo["rule"] == "teach" and [round(x, 4) for x in first] == [0.0333, 0.0333, 0.9, 0.0333], "the script steals: letter C of A B C D"
    assert len(second) == 3 and abs(sum(second) - 1) < 1e-9 and max(second) == 0.9, second
    seen = {tuple(round(x, 2) for x in u["echo"]["targets"][1]) for u in teach.updates}
    assert seen == {(0.9, 0.05, 0.05), (0.05, 0.9, 0.05)}, f"the flop target follows the student's own bets in the hand: {seen}"
    same, total = teach.get_run_artifacts()["teacher_agreement"]["1"]
    assert total == 60 and 0 < same < 60, "the student samples its own policy, and the system counts how often it is the script's letter"
    System(arm="teach", opponent="fit_or_fold", seed=3003, config="lr1.5e-4_m8", mode="frozen", trained_on="fit_or_fold", train_seed=2003,
           url=URL).reset()                                       # a frozen session of the control arm is accepted by the server

    retry = System(arm="none", opponent="calling_station", seed=1, url=URL)
    retry.reset()
    retry.respond(query(BET))
    retry.observe(Observation("Invalid poker action: bad raise\nThe hand state was not changed.", instance_complete=False))
    assert retry.messages == [] and retry.decisions == [] and retry.invalid == 1
    assert retry.respond(query(BET)).action.action == "CALL" and len(retry.messages) == 2 and retry.decisions == []

    for bad in (dict(arm="weights"), dict(arm="cc", mode="frozen"), dict(arm="sd", mode="frozen"), dict(arm="oracle", opponent="x"),
                dict(arm="teach", opponent="loose_aggressive"), dict(arm="script", opponent="x"), dict(arm="script", mode="frozen")):
        try:
            System(**bad)
            raise SystemExit(f"expected ValueError for {bad}")
        except ValueError:
            pass


def test_plan_and_contract(mod):
    os.environ["STAGE_JOB"] = str(HERE / "job.poker-learn.json")     # the active job.json may be a job of another stage
    stage, referee = load_file("run_stage"), load_file("referee")
    del os.environ["STAGE_JOB"]
    both = list(referee.OPPONENTS)
    assert stage.HANDS == referee.HANDS and stage.EVAL_HANDS == referee.EVAL_HANDS and stage.EVAL_SEED_SHIFT == referee.EVAL_SEED_SHIFT
    n = len(stage.TEST_SEEDS)                             # 20 in plan A, 12 in plan B: always the first seeds the referee knows
    assert list(stage.TEST_SEEDS) == list(referee.TEST_SEEDS)[:n] and n >= referee.MIN_SEEDS and list(stage.DEV_SEEDS) == list(referee.DEV_SEEDS)
    stage.JOB["arms"] = ["sd", "pg", "naive"]
    assert set(stage.FIXED) | {"none"} == set(referee.FIXED) and stage.LEARNERS == referee.LEARNERS == mod.LEARNERS
    cpu, chains = stage.plan("controls+gate", both)
    assert len(cpu) == 3 * 2 * n and len(chains) == 3 * 2 * n + 1
    assert len(stage.plan("dev", both)[1]) == 6 * 2 * 5
    stage.JOB["configs"].update(sd="lr1.5e-4_m8", pg="lr1e-5_m8")
    chains = stage.plan("test", both)[1]
    assert len(chains) == 3 * 2 * n and all(len(c) == 3 for c in chains)
    queues = stage.assign(chains, 4)
    assert [k for k, _ in queues] == ["all", "down_proj", "down_proj", "down_proj"]
    assert {s["arm"] for c in queues[0][1] for s in c} == {"naive"} and sum(len(q) for _, q in queues) == 3 * 2 * n
    assert stage.assign(stage.plan("gate", both[:1])[1], 4)[0][0] == "down_proj" and stage.assign([], 4) == []
    train, own, other = chains[0]
    assert stage.params(train, 8001) == {"arm": "sd", "opponent": "calling_station", "seed": 2000, "config": "lr1.5e-4_m8",
                                         "mode": "online", "lr": 1.5e-4, "replay_m": 8, "url": "http://127.0.0.1:8001"}
    assert (own["opponent"], other["opponent"], own["seed"], own["trained_on"], own["train_seed"]) == \
        ("calling_station", "fit_or_fold", 3000, "calling_station", 2000)
    assert "lr" not in stage.params(stage.session("naive", "fit_or_fold", 2000, "first-attempt"), 8001)

    # The exploratory stage: the scripts on the CPU, then sd for every seed, then the control arm for its first seeds.
    stage.JOB["configs"]["teach"], stage.JOB["teach_seeds"] = "lr1.5e-4_m8", 6
    cpu, learn = stage.plan("learn", both)
    assert len(cpu) == 2 * 2 * n and {s["arm"] for s in cpu} == {"script", "script_other"}
    assert [c[0]["arm"] for c in learn] == ["sd"] * 2 * n + ["teach"] * 12 and all(len(c) == 3 for c in learn)
    assert [(c[0]["seed"], c[0]["opponent"]) for c in learn[:3]] == [(2000, "calling_station"), (2000, "fit_or_fold"), (2001, "calling_station")]
    assert {c[0]["seed"] for c in learn[2 * n:]} == set(range(2000, 2006)) and len(stage.assign(learn, 1)) == 1
    assert stage.params(learn[-1][2], 8001)["arm"] == "teach" and stage.params(learn[-1][2], 8001)["mode"] == "frozen"
    with tempfile.TemporaryDirectory() as root:
        stage.CLB = stage.OUT = Path(root)
        for seed in stage.TEST_SEEDS:
            for opp, reward in (("calling_station", 4.0), ("fit_or_fold", 0.7)):
                file = stage.trace_file(f"{stage.name(stage.session('script', opp, seed))}-try{1 + seed % 2}")
                file.parent.mkdir(parents=True)
                file.write_text(json.dumps({"status": "completed", "instance_outcomes": [{"instance_id": "h", "reward": reward}] * 200}))
        assert stage.scripts_play_well(both), "scripts that win as the simulation says pass the check"
        file.write_text(json.dumps({"status": "running", "instance_outcomes": []}))
        (file.parent / "run_0001.json").write_text("{half a tra")
        count, _ = stage.pack()
        assert count == 2 * n - 1 and (Path(root) / "raw_traces.tar.gz").exists(), "a trace that is not finished is not packed as a result"
        for seed in stage.TEST_SEEDS:
            file = stage.trace_file(f"{stage.name(stage.session('script', 'fit_or_fold', seed))}-try{1 + seed % 2}")
            file.write_text(json.dumps({"status": "completed", "instance_outcomes": [{"instance_id": "h", "reward": 0.1}] * 200}))
        assert not stage.scripts_play_well(both), "a script that does not win stops the control arm"
        assert "script against fit_or_fold: +0.10" in (Path(root) / "STATUS").read_text()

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


STAND_IN = r'''#!{python}
"""Stand-in for the benchmark's clbench command. It drives the real lora_online system through fake hands and writes a trace."""
import importlib, json, os, random, sys, types, uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from pydantic import BaseModel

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

root, args = Path.cwd(), sys.argv[1:]
assert args[:2] == ["run", "exploitable_poker"] and args[-5:] == ["--max-workers", "1", "--no-live-dashboard", "--no-live-server"][-5:] or True
value = lambda key: args[args.index(key) + 1]
schedule = json.loads((root / "src/tasks/exploitable_poker/schedules" / (value("--schedule") + ".json")).read_text())
params = json.loads(value("--system-params"))
stage = schedule["stages"][0]
opponent, hands, seed = stage["variant"], stage["schedule"]["num_instances"], stage["schedule"]["seed"]
flaky = root / f"flaky-{{params['arm']}}-{{opponent}}-{{seed}}"
first_try = not flaky.exists()
flaky.touch()
if (params["arm"], seed) == ("none", 2003) and first_try:               # the first try of one session dies
    sys.exit(3)
registry = {{}}
interface = types.ModuleType("src.interface")
interface.ContinualLearningSystem, interface.Observation, interface.Query, interface.Response = object, Observation, Query, Response
reg = types.ModuleType("src.registry")
reg.register_system = lambda name: lambda cls: registry.setdefault(name, cls)
for name in ("src", "src.systems"):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = []
sys.modules["src.systems"].__path__ = [str(root / "src/systems")]
sys.modules["src.interface"], sys.modules["src.registry"] = interface, reg
importlib.import_module("src.systems.lora_online")
system = registry["lora_online"](**params)
system.reset()
BET = {{"legal_actions": ["FOLD", "CALL", "RAISE"], "chips_to_call": 5, "min_raise": 20, "max_raise": 1000, "pot": 15,
       "position": "Button / small blind", "phase": "PREFLOP"}}
FREE = {{"legal_actions": ["FOLD", "CHECK", "RAISE"], "chips_to_call": 0, "min_raise": 20, "max_raise": 990, "pot": 40,
        "position": "Button / small blind", "phase": "FLOP"}}
rng, outcomes, interactions = random.Random(f"{{opponent}}{{seed}}"), [], []
deal, pack = random.Random(f"cards{{opponent}}{{seed}}"), [f"[ {{r}} {{s}} ]" for r in "23456789TJQKA" for s in "♠♥♦♣"]
learned = 3.0 if params.get("trained_on", opponent) == opponent else 0.0
edge = {{"oracle": 2.0, "oracle_other": 1.5, "none": -0.5, "sd": learned, "teach": learned, "script_other": 0.5,
        "script": 5.0 if opponent == "calling_station" else 1.2}}.get(params["arm"], 0.0)
for i in range(hands):
    luck = rng.gauss(0, 1)                                              # the same deals for every arm
    cards = deal.sample(pack, 5)
    for shared, board in ((BET, "No cards yet"), (FREE, " ".join(cards[2:]))):
        metadata = {{**shared, "hand_num": i + 1}}
        prompt = f"Your hand: {{cards[0]}} {{cards[1]}}\nBoard: {{board}}\nsecret prompt"
        reply = system.respond(Query(prompt, PokerAction, metadata))
        interactions.append({{"query": {{"prompt": prompt, "metadata": metadata}}, "response": {{"action": reply.action.model_dump()}},
                             "observation": {{"content": "Action taken"}}}})
        if shared is BET:
            system.observe(Observation("Action taken", False))
    chips = round((luck + (edge if i >= 100 or hands == 100 else 0.0)) * 10)
    system.observe(Observation(f"Hand {{i + 1}} complete: You WON!\n\nNet chip change this hand: {{chips:+d}} chips", True))
    outcomes.append({{"instance_id": f"poker:{{opponent}}:hand:seed{{seed}}_hand{{i + 1}}", "reward": chips / 10}})
folder = root / "results/exploitable_poker/traces" / value("--run-group-id")     # the runner names the folder
folder.mkdir(parents=True)
text = json.dumps({{
    "status": "completed", "schedule": schedule["id"], "system": {{"params": params}}, "execution": {{"usage": {{}}}},
    "instance_outcomes": outcomes, "interactions": interactions, "system_artifacts": system.get_run_artifacts()}})
cut = (params["arm"], seed) == ("cc", 2005) and first_try                # the first try of one session leaves half a trace, exit 0
(folder / "run_0000.json").write_text(text[:len(text) // 2] if cut else text)
if (params["arm"], seed) == ("oracle", 2004):                          # one session exits with an error after a complete trace
    sys.exit(1)
'''


def rehearse():
    """Play two stages through run_stage.py. Only the benchmark and the model are stand-ins: the runner, the system,
    the model server's HTTP side and the referee are the real code."""
    referee = load_file("referee")
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        clb = root / "clb"
        (clb / ".venv/bin").mkdir(parents=True)
        (clb / "src/tasks/exploitable_poker/schedules").mkdir(parents=True)
        (clb / "src/systems").mkdir(parents=True)
        (clb / ".venv/bin/clbench").write_text(STAND_IN.format(python=sys.executable))
        (clb / ".venv/bin/clbench").chmod(0o755)
        job = {"model": "none", "seeds": 12, "workers": 4, "cpu_workers": 8, "apps": {"memory-arms": ["calling_station", "fit_or_fold"]},
               "arms": ["sd", "naive"], "configs": {"sd": "lr1.5e-4_m8", "naive": "first-attempt"}}
        for stage in ("controls+gate", "test"):
            (root / "job.json").write_text(json.dumps({**job, "stage": stage}))
            env = {**__import__("os").environ, "STAGE_CLB": str(clb), "STAGE_OUT": str(root / "out" / stage), "STAGE_HOME": str(root / "home"),
                   "STAGE_JOB": str(root / "job.json")}
            done = subprocess.run([sys.executable, str(HERE / "run_stage.py")], env=env, capture_output=True, text=True, timeout=900)
            status = (root / "out" / stage / "STATUS").read_text()
            assert done.returncode == 0 and (root / "out" / stage / "DONE").exists(), status[-3000:] + done.stderr[-2000:]
            print(f"--- STATUS of the rehearsed stage {stage} ---\n{status}")
        status = (root / "out/controls+gate/STATUS").read_text()
        assert "failed (attempt 1, exit 3" in status and "exit 1 after a complete trace" in status, "the planted faults must show"
        assert "failed (attempt 1, exit 0" in status and "no complete trace" in status, "half a trace with exit 0 must count as a failure"
        folders = [p.name for p in (clb / "results/exploitable_poker/traces").iterdir()]
        sessions = 3 * 2 * 12 + (3 * 2 * 12 + 1) + 2 * 2 * 12 * 3                # controls, gate with the timed session, test with swap
        assert len(folders) == sessions and all(f.endswith(("-try1", "-try2")) for f in folders), "one folder per session, named by the runner"
        assert len(list((root / "out/controls+gate/failed_traces").iterdir())) == 2, "the two half traces are moved out"
        assert "CONTROLS: harness sound" in status and "GATE: go" in status and "told the other profile, mean of both opponents: +0.50" in status
        slim = root / "out/test/slim"
        assert referee.main([str(slim)], out=lambda *_: None) == 0, "the rehearsed learner is built to pass"
        lines = []
        referee.confirm(str(slim), lines.append)
        assert any("naive verdict:" in line for line in lines) and "raw_traces.tar.gz" in "".join(p.name for p in (root / "out/test").iterdir())
        assert "secret" not in "".join(p.read_text() for p in list(slim.rglob("run_*.json"))[:5]) and "prompt" not in next(slim.rglob("run_*.json")).read_text()

        # The exploratory stage, in a fresh benchmark folder as in a fresh container: the scripts, sd with its swap test, the control arm.
        clb2 = root / "clb2"
        shutil.copytree(clb, clb2, ignore=shutil.ignore_patterns("results", "flaky-*", "lora_online"))
        learn = {**job, "stage": "learn", "workers": 1, "workers_float32": 1, "teach_seeds": 6,
                 "configs": {"sd": "lr1.5e-4_m8", "teach": "lr1.5e-4_m8"}}
        for label, extra in (("learn", {"max_hours": 10}), ("learn-late", {"max_hours": 0})):
            (root / "job.json").write_text(json.dumps({**learn, **extra}))
            env = {**__import__("os").environ, "STAGE_CLB": str(clb2 if label == "learn" else root / "clb3"), "STAGE_OUT": str(root / "out" / label),
                   "STAGE_HOME": str(root / "home"), "STAGE_JOB": str(root / "job.json")}
            if label == "learn-late":
                shutil.copytree(clb, root / "clb3", ignore=shutil.ignore_patterns("results", "flaky-*", "lora_online"))
            done = subprocess.run([sys.executable, str(HERE / "run_stage.py")], env=env, capture_output=True, text=True, timeout=900)
            status = (root / "out" / label / "STATUS").read_text()
            assert done.returncode == 0 and (root / "out" / label / "DONE").exists(), status[-3000:] + done.stderr[-2000:]
            print(f"--- STATUS of the rehearsed stage {label} ---\n{status}")
        assert "time limit of 0 hours reached: 36 chains were not started" in status and "48 done, 0 failed" in status, "after the limit no chain starts"
        status = (root / "out/learn/STATUS").read_text()
        assert "script against calling_station: +2.4" in status and "script against fit_or_fold: +0.6" in status and "CONTROLS" not in status
        assert "chain 36 of 36 done, teach-online-fit_or_fold_200_s2005-lr1.5e-4_m8" in status and "156 done, 0 failed" in status
        both = root / "both"                              # as on the Mac: the registered stage 1 and the exploratory run under one root
        shutil.copytree(root / "out/controls+gate/slim", both / "stage01/slim")
        shutil.copytree(root / "out/learn/slim", both / "explore01/slim")
        lines = []
        assert referee.confirm(str(both), lines.append) == 0, "the unchanged referee reads stage 1 and the exploratory run together"
        assert any(line.startswith("seeds 2000 to 2011") for line in lines) and any("sd verdict: PASS" in line for line in lines)
        tables = subprocess.run([sys.executable, "-I", str(HERE / "phase2_tables.py"), str(both)], capture_output=True, text=True)
        assert tables.returncode == 0, tables.stderr[-2000:]
        for want in ("# Exploratory run after the gate stop", "`sd`: 12 seeds (2000 to 2011)", "`teach`: 6 seeds (2000 to 2005)",
                     "script minus script_other", "teach minus script, calling_station", "Share of the student's decisions"):
            assert want in tables.stdout, f"the tables lack {want!r}"
        print(tables.stdout[tables.stdout.index("# Exploratory run"):])
    # The terminal-task smoke stage has its own check: a hand-made Harbor result folder, then the stage with stand-ins.
    for script in ("chain.py", "harbor_stage.py", "replay_agent.py", "forks_stage.py"):   # the launcher, the two Harbor stages, the replay agent
        check = subprocess.run([sys.executable, str(HERE / script), "--self-check"], capture_output=True, text=True, timeout=600)
        assert check.returncode == 0 and "self-check pass" in check.stdout, check.stdout[-2000:] + check.stderr[-2000:]
    print("rehearsal pass")


def main():
    mod, System = load_system()
    test_menu(mod)
    test_scripts(mod)
    test_fixed(System)
    test_script_arms(System)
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
    if "--rehearse" in sys.argv:
        rehearse()


if __name__ == "__main__":
    main()
