"""Referee for the second attempt. It turns recorded benchmark traces into the verdict. Frozen by docs/design.md.
Pass rule as amended on 2026-12-15, before any GPU measurement (docs/DECISIONS.md, amendment 1).
A trace that cannot be read is INVALID with its file name (harness safety, same date; the pass rule did not change).

    python3 -I referee.py results/phase2            confirmatory verdict   exit 0 PASS, 1 FAIL, 2 INVALID
    python3 -I referee.py results/phase2 --controls fixed policies only    exit 0 harness sound, 2 INVALID
    python3 -I referee.py results/phase2 --gate     ceiling gate           exit 0 go, 1 stop, 2 INVALID
    python3 -I referee.py results/phase2 --dev      pick the dev config    exit 0, prints the choice
    python3 -I referee.py --self-check              run on fake data       exit 0 when the referee behaves

It reads every run_*.json under the folder. A trace states what it is:
    trace["schedule"]            "<opponent>_<hands>_s<seed>"
    trace["system"]["params"]    {"arm": ..., "config": ..., "mode": "online" | "frozen", "trained_on": ..., "train_seed": ...}
It prints numbers only: no prompt, no reply, no card.
"""
import collections, json, math, re, statistics, sys
from pathlib import Path

OPPONENTS = ("calling_station", "fit_or_fold")
FIXED = ("cc", "minraise", "betonce", "none")     # the non-learning policies ("none" is the model without memory). A learner must
                                                  # beat the best single one of them, played against both opponents
LEARNERS = ("sd", "pg", "naive")                  # "sd" alone decides the exit code
PRIMARY = "sd"
HANDS, WINDOW = 200, slice(100, 200)              # an online session, and the hands that count (the second half)
EVAL_HANDS = 100                                  # a frozen-adapter session of the swap test
TEST_SEEDS = range(2000, 2020)                    # seeds used are the first n of these with every session present, n >= MIN_SEEDS
DEV_SEEDS = range(1000, 1005)
EVAL_SEED_SHIFT = 1000                            # the adapter trained on seed s is evaluated on seed s + 1000
MIN_SEEDS = 12
COLLAPSE_SHARE = 0.95
SCHEDULE = re.compile(r"^(calling_station|fit_or_fold)_(\d+)_s(\d+)$")
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110,
       2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]    # two-sided 95%, df 1..30


class Invalid(Exception):
    pass


def interval(values):
    """Mean and 95% t interval over seeds. Returns (mean, low, high)."""
    n = len(values)
    if n < 2:
        raise Invalid("an interval needs at least 2 seeds")
    mean = statistics.fmean(values)
    half = T95[min(n - 1, len(T95)) - 1] * statistics.stdev(values) / math.sqrt(n)
    return mean, mean - half, mean + half


def load(root):
    """sessions[(arm, mode, opponent, seed, trained_on)] = {"rewards", "ids", "kinds", "config"}"""
    sessions = {}
    for path in sorted(Path(root).rglob("run_*.json")):
        try:
            entry = read(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as why:
            raise Invalid(f"{path}: cannot be read as a trace ({type(why).__name__}: {str(why)[:200]})") from why
        if entry is None:
            continue                                   # not a trace of this experiment
        key, session = entry
        if key in sessions:
            raise Invalid(f"{path}: second trace for {key}")
        sessions[key] = session
    return sessions


def read(path):
    """One trace file -> (key, session), or None when the file is not a session of this experiment."""
    trace = json.loads(path.read_text())
    match = SCHEDULE.match(str(trace.get("schedule")))
    params = (trace.get("system") or {}).get("params") or {}
    if not match or "arm" not in params:
        return None
    opponent, hands, seed = match[1], int(match[2]), int(match[3])
    mode = params.get("mode", "online")
    outcomes = trace.get("instance_outcomes") or []
    if trace.get("status") != "completed" or len(outcomes) != hands or hands != (HANDS if mode == "online" else EVAL_HANDS):
        raise Invalid(f"{path}: not a completed session of the registered length")
    kinds = collections.Counter()
    for step in trace.get("interactions") or []:
        act = step["response"]["action"]
        name = str(act.get("action", "")).upper()
        small = act.get("amount") == (step["query"].get("metadata") or {}).get("min_raise")
        kinds[("small raise" if small else "big raise") if name == "RAISE" else "fold" if name == "FOLD" else "check or call"] += 1
    key = (params["arm"], mode, opponent, seed if mode == "online" else int(params["train_seed"]), params.get("trained_on"))
    if mode == "frozen" and seed != key[3] + EVAL_SEED_SHIFT:
        raise Invalid(f"{path}: a frozen session must use seed train_seed + {EVAL_SEED_SHIFT}")
    return key, {"rewards": [float(o["reward"]) for o in outcomes], "ids": [o["instance_id"] for o in outcomes],
                 "kinds": kinds, "config": params.get("config", "")}


def window_mean(session):
    return statistics.fmean(session["rewards"][WINDOW])


def online(sessions, arm, opponent, seed):
    return sessions.get((arm, "online", opponent, seed, None))


def seeds_with(sessions, arms, need_swap=()):
    """The first n test seeds for which every listed session exists. Stops at the first gap, so no seed can be left out by choice."""
    used = []
    for seed in TEST_SEEDS:
        have = all(online(sessions, arm, opp, seed) for arm in arms for opp in OPPONENTS)
        have = have and all((arm, "frozen", ev, seed, tr) in sessions for arm in need_swap for tr in OPPONENTS for ev in OPPONENTS)
        if not have:
            break
        ids = {opp: {tuple(online(sessions, arm, opp, seed)["ids"]) for arm in arms} for opp in OPPONENTS}
        if any(len(v) != 1 for v in ids.values()):
            raise Invalid(f"seed {seed}: the arms did not play the same deals")
        used.append(seed)
    if len(used) < MIN_SEEDS:
        raise Invalid(f"only {len(used)} complete seeds from {TEST_SEEDS[0]} on, {MIN_SEEDS} are required (arms {', '.join(arms)})")
    return used


def pair_mean(sessions, arm, seed):
    """Mean reward on counted hands over the two opponents, for one seed."""
    return statistics.fmean(window_mean(online(sessions, arm, opp, seed)) for opp in OPPONENTS)


def best_fixed(sessions, seeds):
    """The best single non-learning policy. It does not know its opponent, so it is one policy for both."""
    means = {arm: statistics.fmean(pair_mean(sessions, arm, s) for s in seeds) for arm in FIXED}
    return max(means, key=means.get), means


def versus_best(sessions, arm, seeds):
    best, _ = best_fixed(sessions, seeds)
    return interval([pair_mean(sessions, arm, s) - pair_mean(sessions, best, s) for s in seeds])


def versus_none(sessions, arm, opponent, seeds):
    return interval([window_mean(online(sessions, arm, opponent, s)) - window_mean(online(sessions, "none", opponent, s)) for s in seeds])


def specificity(sessions, arm, seeds):
    """Swap test. Per seed: mean reward on the opponent the adapter trained on, minus mean reward on the other opponent."""
    a, b = OPPONENTS
    def ev(trained, played, seed):
        return statistics.fmean(sessions[(arm, "frozen", played, seed, trained)]["rewards"])
    return interval([(ev(a, a, s) + ev(b, b, s) - ev(a, b, s) - ev(b, a, s)) / 2 for s in seeds])


def profile(sessions, arm, opponent, seeds):
    kinds = collections.Counter()
    for s in seeds:
        kinds += online(sessions, arm, opponent, s)["kinds"]
    total = sum(kinds.values()) or 1
    return {k: v / total for k, v in kinds.items()}


def fmt(triple):
    return f"{triple[0]:+.2f} [{triple[1]:+.2f}, {triple[2]:+.2f}]"


def judge(sessions, arm, seeds, out):
    delta = versus_best(sessions, arm, seeds)
    memory = {opp: versus_none(sessions, arm, opp, seeds) for opp in OPPONENTS}
    spec = specificity(sessions, arm, seeds)
    shares = {opp: profile(sessions, arm, opp, seeds) for opp in OPPONENTS}
    better = delta[1] > 0                                           # beats every single fixed behaviour over the two opponents
    specific = spec[1] > 0                                          # what an adapter learned is specific to its opponent
    harmless = all(memory[opp][2] >= 0 for opp in OPPONENTS)        # against neither opponent significantly worse than no memory
    collapsed = all(max(shares[opp].values(), default=0) >= COLLAPSE_SHARE for opp in OPPONENTS)
    label = ("PASS" if better and specific and harmless else "collapse" if collapsed
             else "worse than no memory against one opponent" if better and specific
             else "better but not specific" if better else "specific but not better" if specific else "no learning detected")
    out(f"  {arm} minus best single non-learning policy, mean of both opponents: {fmt(delta)} big blinds per hand, "
        f"hands {WINDOW.start + 1} to {WINDOW.stop}")
    for opp in OPPONENTS:
        out(f"  {arm} minus none, {opp}: {fmt(memory[opp])} big blinds per hand")
        out(f"  {arm} actions, {opp}: " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(shares[opp].items())))
    out(f"  {arm} swap test (own opponent minus other opponent): {fmt(spec)} big blinds per hand, {EVAL_HANDS} frozen hands per cell")
    out(f"  {arm} verdict: {label}")
    return label


def controls(root, out=print, sessions=None):
    """Stage 0. The fixed policies alone, and one harness check: always check or call must score zero against the calling station."""
    sessions = sessions or load(root)
    seeds = seeds_with(sessions, FIXED[:3])
    for opp in OPPONENTS:
        for arm in FIXED[:3]:
            out(f"  {arm}, {opp}: {fmt(interval([window_mean(online(sessions, arm, opp, s)) for s in seeds]))} big blinds per hand, {len(seeds)} seeds")
    values = [window_mean(online(sessions, "cc", OPPONENTS[0], s)) for s in seeds]
    mean, standard_error = statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))
    if abs(mean) > 3 * standard_error:
        raise Invalid(f"harness check: cc against {OPPONENTS[0]} is {mean:+.3f}, more than 3 standard errors ({standard_error:.3f}) from zero")
    out("CONTROLS: harness sound")
    return 0


def confirm(root, out=print):
    sessions = load(root)
    controls(root, lambda *_: None, sessions)
    seeds = seeds_with(sessions, FIXED + (PRIMARY,), need_swap=(PRIMARY,))
    configs = {sessions[(PRIMARY, "online", opp, s, None)]["config"] for opp in OPPONENTS for s in seeds}
    if len(configs) != 1:
        raise Invalid(f"the primary arm ran with more than one config on the test seeds: {sorted(configs)}")
    out(f"seeds {seeds[0]} to {seeds[-1]} ({len(seeds)} sessions per arm and opponent, {len(seeds) * (WINDOW.stop - WINDOW.start)} counted hands each)")
    for opp in OPPONENTS:
        out(f"  non-learning policies, {opp}: " + ", ".join(
            f"{a} {statistics.fmean(window_mean(online(sessions, a, opp, s)) for s in seeds):+.2f}" for a in FIXED))
    best, means = best_fixed(sessions, seeds)
    out("  non-learning policies, mean of both opponents: " + ", ".join(f"{a} {m:+.2f}" for a, m in means.items()) + f" -> best: {best}")
    label = judge(sessions, PRIMARY, seeds, out)
    for arm in LEARNERS:                               # the other learners are reported and do not change the exit code
        if arm == PRIMARY:
            continue
        try:
            judge(sessions, arm, seeds_with(sessions, FIXED + (arm,), need_swap=(arm,)), out)
        except Invalid as why:
            out(f"  {arm}: not judged ({why})")
    try:
        gate(root, out)
    except Invalid as why:
        out(f"  oracle: not judged ({why})")
    out(f"VERDICT: {'PASS' if label == 'PASS' else 'FAIL'} ({label})")
    return 0 if label == "PASS" else 1


def told_swap(sessions, seeds):
    """How much the right description is worth: the model told about its opponent minus the model told about the other one."""
    return interval([statistics.fmean(window_mean(online(sessions, "oracle", opp, s)) - window_mean(online(sessions, "oracle_other", opp, s))
                                      for opp in OPPONENTS) for s in seeds])


def gate(root, out=print):
    sessions = load(root)
    controls(root, lambda *_: None, sessions)
    seeds = seeds_with(sessions, FIXED + ("oracle",))
    best, means = best_fixed(sessions, seeds)
    d = versus_best(sessions, "oracle", seeds)
    out("  non-learning policies, mean of both opponents: " + ", ".join(f"{a} {m:+.2f}" for a, m in means.items()) + f" -> best: {best}")
    for opp in OPPONENTS:
        out(f"  oracle minus none, {opp}: {fmt(versus_none(sessions, 'oracle', opp, seeds))} big blinds per hand")
    out(f"  oracle minus best single non-learning policy, mean of both opponents: {fmt(d)} big blinds per hand, {len(seeds)} seeds "
        "(gate: interval above zero)")
    try:                                               # reported, not part of the gate: a scale for the swap test
        out(f"  told the right profile minus told the other profile, mean of both opponents: "
            f"{fmt(told_swap(sessions, seeds_with(sessions, ('oracle', 'oracle_other'))))} big blinds per hand")
    except Invalid as why:
        out(f"  told the right profile minus told the other profile: not measured ({why})")
    out(f"GATE: {'go' if d[1] > 0 else 'stop'}")
    return 0 if d[1] > 0 else 1


def dev(root, out=print):
    sessions = load(root)
    for arm in LEARNERS:
        scores = {}
        for config in sorted({v["config"] for k, v in sessions.items() if k[0] == arm and k[1] == "online" and k[3] in DEV_SEEDS}):
            rows = [window_mean(v) for k, v in sessions.items()
                    if k[0] == arm and k[1] == "online" and k[3] in DEV_SEEDS and v["config"] == config]
            if len(rows) != len(OPPONENTS) * len(DEV_SEEDS):
                raise Invalid(f"{arm} {config}: {len(rows)} dev sessions, {len(OPPONENTS) * len(DEV_SEEDS)} are required")
            scores[config] = statistics.fmean(rows)
            out(f"  {arm} {config}: {scores[config]:+.2f} big blinds per hand on the dev seeds, both opponents")
        if scores:
            out(f"DEV CHOICE {arm}: {max(sorted(scores), key=scores.get)}")
    return 0


def self_check():
    """Build fake traces for three cases and check the verdict of each: a real learner, a collapse, a missing session."""
    import random, tempfile

    def write(root, arm, opponent, seed, rewards, action="CHECK", mode="online", trained_on=None, train_seed=None):
        n = len(rewards)
        trace = {"status": "completed", "schedule": f"{opponent}_{n}_s{seed}",
                 "system": {"params": {"arm": arm, "config": "c1", "mode": mode, "trained_on": trained_on, "train_seed": train_seed}},
                 "instance_outcomes": [{"instance_id": f"poker:{opponent}:hand:seed{seed}_hand{i + 1}", "reward": r} for i, r in enumerate(rewards)],
                 "interactions": [{"query": {"metadata": {"min_raise": 20}},
                                   "response": {"action": {"action": action if i % 3 else "CHECK", "amount": 20 if action == "RAISE" else None}}}
                                  for i in range(n)]}
        folder = Path(root) / f"{arm}-{mode}-{opponent}-{seed}-{trained_on}"
        folder.mkdir(parents=True)
        (folder / "run_0000.json").write_text(json.dumps(trace))

    def world(root, learner_edge, own_edge, oracle_edge=3.0, skip=None, cc_edge=0.0):
        for opponent in OPPONENTS:
            for seed in TEST_SEEDS:
                rng = random.Random(f"{opponent}{seed}")
                luck = [rng.gauss(0, 6) for _ in range(HANDS)]                  # card luck, shared by all arms on the same deals
                for arm, edge in (("cc", cc_edge), ("minraise", 0.4), ("betonce", 0.2), ("none", -1.0), ("oracle", oracle_edge),
                                  ("oracle_other", oracle_edge - 1.0)):
                    if (arm, seed) != skip:
                        write(root, arm, opponent, seed, [x + edge + rng.gauss(0, 2) for x in luck])
                mine = learner_edge[opponent] if isinstance(learner_edge, dict) else learner_edge
                learner = [x + (mine if i >= 100 else 0) + rng.gauss(0, 2) for i, x in enumerate(luck)]
                write(root, "sd", opponent, seed, learner if learner_edge else [x for x in luck], "RAISE" if learner_edge else "CHECK")
                for played in OPPONENTS:
                    edge = own_edge if played == opponent else 0.0
                    write(root, "sd", played, seed + EVAL_SEED_SHIFT, [rng.gauss(edge, 6) for _ in range(EVAL_HANDS)],
                          mode="frozen", trained_on=opponent, train_seed=seed)

    quiet = lambda *_: None
    cases = (("a learner that beats the fixed policies and is opponent-specific", dict(learner_edge=3.0, own_edge=3.0), 0),
             ("a learner that became always check or call", dict(learner_edge=0.0, own_edge=0.0), 1),
             ("a missing session in the middle of the seeds", dict(learner_edge=3.0, own_edge=3.0, skip=("none", 2005)), 2))
    for name, kwargs, want in cases:
        with tempfile.TemporaryDirectory() as root:
            world(root, **kwargs)
            got = main([root], out=quiet)
            assert got == want, f"self-check failed: {name}: exit {got}, expected {want}"
            if want == 1:
                lines = []
                confirm(root, lines.append)
                assert any("verdict: collapse" in line for line in lines), "the collapse case must be labelled a collapse"
            if want == 0:
                lines = []
                assert gate(root, lines.append) == 0 and any("told the other profile, mean of both opponents: +1.0" in line for line in lines)
    labels = (("better but not specific", dict(learner_edge=3.0, own_edge=0.0)), ("specific but not better", dict(learner_edge=0.3, own_edge=3.0)),
              ("worse than no memory against one opponent", dict(learner_edge={"calling_station": 8.0, "fit_or_fold": -3.0}, own_edge=3.0)))
    for label, kwargs in labels:                                                 # every way to fail has its own label
        with tempfile.TemporaryDirectory() as root:
            world(root, **kwargs)
            lines = []
            assert confirm(root, lines.append) == 1 and any(f"sd verdict: {label}" in line for line in lines), f"expected the label {label!r}"
    with tempfile.TemporaryDirectory() as root:                                  # the gate must stop when the told model is no better
        world(root, learner_edge=3.0, own_edge=3.0, oracle_edge=0.3)
        assert main([root, "--gate"], out=quiet) == 1 and main([root, "--controls"], out=quiet) == 0
    with tempfile.TemporaryDirectory() as root:                                  # a trace cut in the middle is INVALID, with its name
        world(root, learner_edge=3.0, own_edge=3.0)
        broken = Path(root) / "cc-online-fit_or_fold-2003-None/run_0000.json"
        broken.write_text(broken.read_text()[:500])
        lines = []
        assert main([root], out=lines.append) == 2 and "cc-online-fit_or_fold-2003-None" in lines[0] and "cannot be read" in lines[0]
    with tempfile.TemporaryDirectory() as root:                                  # a harness whose check-or-call policy wins must be refused
        world(root, learner_edge=3.0, own_edge=3.0, cc_edge=1.0)
        assert main([root, "--controls"], out=quiet) == 2 and main([root], out=quiet) == 2
    assert abs(interval([1.0, 2.0, 3.0, 4.0])[1] - (2.5 - 3.182 * statistics.stdev([1, 2, 3, 4]) / 2)) < 1e-9
    print("referee self-check pass: PASS, FAIL (collapse), INVALID, the gate and the harness check behave as registered")
    return 0


def main(argv, out=print):
    if "--self-check" in argv:
        return self_check()
    roots = [a for a in argv if not a.startswith("--")]
    if len(roots) != 1:
        print(__doc__)
        return 2
    try:
        mode = controls if "--controls" in argv else gate if "--gate" in argv else dev if "--dev" in argv else confirm
        return mode(roots[0], out)
    except Invalid as why:
        out(f"INVALID: {why}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
