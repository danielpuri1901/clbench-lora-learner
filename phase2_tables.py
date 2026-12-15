"""Tables from the phase 2 slim traces. A second code path beside referee.py: it shares no code with it.

    python3 -I phase2_tables.py results/phase2 > results-tables/phase2-stage1.md

Prints counts, rates and means only. A slim trace holds no prompt, no reply and no card.
"""
import collections, json, random, re, statistics, sys
from pathlib import Path

OPPONENTS = ("calling_station", "fit_or_fold")
ORDER = ("cc", "minraise", "betonce", "none", "oracle", "oracle_other", "sd", "pg", "naive")
SCHEDULE = re.compile(r"^(calling_station|fit_or_fold|loose_aggressive)_(\d+)_s(\d+)$")
STAGE1 = ("cc", "minraise", "betonce", "none", "oracle", "oracle_other")     # the arms of the registered stage 1
T975 = dict(enumerate([12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
                       2.110, 2.101, 2.093], start=1))     # two-sided 95% Student t, by degrees of freedom


def sessions(root):
    out = collections.defaultdict(dict)          # (arm, config, mode, trained_on, opponent) -> {seed: trace}
    for path in sorted(Path(root).rglob("slim/*/run_*.json")):
        trace = json.loads(path.read_text())
        p, match = trace["system"]["params"], SCHEDULE.match(trace["schedule"])
        out[p["arm"], p.get("config", ""), p.get("mode", "online"), p.get("trained_on"), match[1]][int(match[3])] = trace
    return out


def rewards(trace, window=slice(100, 200)):
    return [o["reward"] for o in trace["instance_outcomes"]][window]


def hands(trace):
    """The interactions of a trace, grouped by hand."""
    out = collections.OrderedDict()
    for step in trace["interactions"]:
        out.setdefault(step["query"]["metadata"]["hand_num"], []).append(step)
    return out


def letter(step):
    return step["response"]["action"]["thinking"].split()[-1]


def interval(values):
    mean, n = statistics.fmean(values), len(values)
    half = T975[n - 1] * statistics.stdev(values) / n ** 0.5
    rng = random.Random(0)                       # and a bootstrap over seeds, which needs no t table
    boot = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(10000))
    return f"{mean:+.2f} [{mean - half:+.2f}, {mean + half:+.2f}]", f"[{boot[250]:+.2f}, {boot[9750]:+.2f}]"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")
    print()


def main(root):
    data = sessions(root)
    every_arm = {(arm, opp): {s: t for s, t in by_seed.items() if s >= 2000} for (arm, config, mode, trained, opp), by_seed in data.items()
                 if mode == "online" and opp in OPPONENTS}
    every_arm = {k: v for k, v in every_arm.items() if v}
    online = {k: v for k, v in every_arm.items() if k[0] in STAGE1}
    arms = [a for a in ORDER if (a, OPPONENTS[0]) in online]
    seeds = sorted(set.intersection(*[set(v) for v in online.values()]))
    print("# Phase 2, stage 1: the gate, cross-checked\n")
    print(f"Computed by `phase2_tables.py` from the slim traces, without `referee.py`. Seeds {seeds[0]} to {seeds[-1]}, "
          f"{len(seeds)} sessions per arm and opponent. Rewards are big blinds per hand.\n")

    print("## 1. Reward per arm\n")
    rows = []
    for arm in arms:
        for opp in OPPONENTS:
            every = [r for s in seeds for r in rewards(online[arm, opp][s], slice(0, 200))]
            counted = [r for s in seeds for r in rewards(online[arm, opp][s])]
            rows.append([arm, opp, f"{statistics.fmean(every):+.3f}", f"{statistics.fmean(counted):+.3f}", f"{statistics.pstdev(counted):.2f}",
                         f"{min(counted):+.1f}", f"{max(counted):+.1f}"])
    table(["arm", "opponent", "mean, all 200 hands", "mean, hands 101 to 200", "SD per hand", "worst hand", "best hand"], rows)

    print("## 2. The gate number, by a second code path\n")
    pair = {arm: [statistics.fmean(statistics.fmean(rewards(online[arm, opp][s])) for opp in OPPONENTS) for s in seeds] for arm in arms}
    fixed = [a for a in ("cc", "minraise", "betonce", "none") if a in pair]
    best = max(fixed, key=lambda a: statistics.fmean(pair[a]))
    table(["policy", "mean of both opponents, hands 101 to 200"], [[a, f"{statistics.fmean(pair[a]):+.3f}"] for a in arms])
    rows = []
    for arm in [a for a in arms if a not in fixed]:
        rows.append([f"{arm} minus {best} (best single non-learning policy), mean of both opponents",
                     *interval([x - y for x, y in zip(pair[arm], pair[best])])])
        for opp in OPPONENTS:
            rows.append([f"{arm} minus none, {opp}", *interval([statistics.fmean(rewards(online[arm, opp][s])) -
                                                                 statistics.fmean(rewards(online["none", opp][s])) for s in seeds])])
    if "oracle_other" in pair:
        rows.append(["oracle minus oracle_other, mean of both opponents", *interval([x - y for x, y in zip(pair["oracle"], pair["oracle_other"])])])
    table(["difference", "mean and 95% t interval over seeds", "95% bootstrap interval over seeds"], rows)

    print("## 3. What each arm does: share of menu choices, all 200 hands\n")
    print("A fold, B check or call, C minimum raise, D minimum raise plus half the pot.\n")
    rows = []
    for arm in arms:
        for opp in OPPONENTS:
            count, per_street = collections.Counter(), collections.defaultdict(collections.Counter)
            for s in seeds:
                for step in online[arm, opp][s]["interactions"]:
                    count[letter(step)] += 1
                    per_street[step["query"]["metadata"]["phase"]][letter(step)] += 1
            n = sum(count.values())
            raise_by_street = " / ".join(f"{100 * (c['C'] + c['D']) / max(1, sum(c.values())):.0f}%" for c in
                                         (per_street[p] for p in ("PREFLOP", "FLOP", "TURN", "RIVER")))
            rows.append([arm, opp, n, *[f"{100 * count[k] / n:.1f}%" for k in "ABCD"], raise_by_street])
    table(["arm", "opponent", "decisions", "A", "B", "C", "D", "raise share: preflop / flop / turn / river"], rows)

    print("## 4. Does the model bet its good hands? Calling station only\n")
    print("The calling station never folds, so every hand is shown down and a card-blind bettor wins half of its bets.")
    print("Hands are grouped by how many raises the system made. \"Won\" is the share of hands with a positive reward.\n")
    rows = []
    for arm in [a for a in arms if a not in ("cc", "minraise", "betonce")]:
        groups = collections.defaultdict(list)
        for s in seeds:
            trace = online[arm, OPPONENTS[0]][s]
            reward = {i + 1: o["reward"] for i, o in enumerate(trace["instance_outcomes"])}
            for hand, steps in hands(trace).items():
                raises = sum(letter(x) in "CD" for x in steps)
                groups["0 raises" if raises == 0 else "1 raise" if raises == 1 else "2 or more raises"].append(reward[hand])
        for name in ("0 raises", "1 raise", "2 or more raises"):
            g = groups[name]
            if g:
                rows.append([arm, name, len(g), f"{100 * sum(r > 0 for r in g) / len(g):.0f}%", f"{statistics.fmean(g):+.2f}",
                             f"{statistics.fmean(abs(r) for r in g):.2f}"])
    table(["arm", "hands with", "hands", "won", "mean reward", "mean stake"], rows)

    print("## 5. After a bet was called: does the model bet again? Fit or fold only\n")
    print("Fit or fold never folds once it has called after the flop. A second bet without a strong hand loses chips.\n")
    rows = []
    for arm in [a for a in arms if a not in ("cc", "minraise", "betonce")]:
        again = total = 0
        for s in seeds:
            for steps in hands(online[arm, OPPONENTS[1]][s]).values():
                post = [x for x in steps if x["query"]["metadata"]["phase"] != "PREFLOP"]
                for i, step in enumerate(post[:-1]):
                    if letter(step) in "CD":                     # a bet that was called, because a later decision exists
                        total += 1
                        again += letter(post[i + 1]) in "CD"
        rows.append([arm, total, again, f"{100 * again / max(1, total):.0f}%"])
    table(["arm", "bets after the flop that were called", "followed by another bet on the next street", "share"], rows)

    pilot = [(k, v) for k, v in data.items() if k[0] == "sd" and k[2] == "online" and 999 in v]
    if pilot:
        (arm, config, _, _, opp), by_seed = pilot[0]
        trace = by_seed[999]
        print(f"## 6. The one timed learner session (`sd`, {config}, {opp}, seed 999, not a registered seed)\n")
        by_hand = hands(trace)
        rows = []
        for lo in range(0, 200, 50):
            block = [o["reward"] for o in trace["instance_outcomes"]][lo:lo + 50]
            count = collections.Counter(letter(x) for h, steps in by_hand.items() if lo < h <= lo + 50 for x in steps)
            n = max(1, sum(count.values()))
            rows.append([f"{lo + 1} to {lo + 50}", f"{statistics.fmean(block):+.2f}", sum(count.values()),
                         *[f"{100 * count[k] / n:.0f}%" for k in "BCD"], sum(x["invalid"] for x in trace["interactions"])])
        table(["hands", "mean reward", "decisions", "B", "C", "D", "invalid actions in the session"], rows)

    explore(data, every_arm, dict(zip(seeds, pair[best])), best)


def explore(data, online, best_pair, best):
    """Exploratory arms, run after the gate stop. Not part of the registered test."""
    learners = [a for a in ("sd", "teach") if all((a, opp) in online for opp in OPPONENTS)]
    if not learners:
        return
    frozen = collections.defaultdict(dict)        # (arm, trained_on, played) -> {train seed: trace}
    for (arm, config, mode, trained, opp), by_seed in data.items():
        if mode == "frozen":
            frozen[arm, trained, opp].update({seed - 1000: trace for seed, trace in by_seed.items()})
    print("# Exploratory run after the gate stop\n")
    print("The registered result is the gate stop above. These arms ran afterwards, on Daniel's word, outside the registration.")
    print("`sd` is the hindsight learner with one config fixed in advance. `teach` is the same learner with a card-reading script as its teacher.\n")

    scripted = [a for a in ("script", "script_other") if all((a, opp) in online for opp in OPPONENTS)]
    if scripted:
        print("## 7. The scripts played directly, through the menu\n")
        rows = []
        for arm in scripted:
            for opp in OPPONENTS:
                by_seed = online[arm, opp]
                every = [r for t in by_seed.values() for r in rewards(t, slice(0, 200))]
                rows.append([arm, opp, len(by_seed), f"{statistics.fmean(every):+.2f}", f"{statistics.pstdev(every):.1f}"])
        if len(scripted) == 2:
            common = sorted(set.intersection(*[set(online[a, o]) for a in scripted for o in OPPONENTS]))
            ideal = [statistics.fmean(statistics.fmean(rewards(online["script", o][s], slice(0, 200))) -
                                      statistics.fmean(rewards(online["script_other", o][s], slice(0, 200))) for o in OPPONENTS) for s in common]
            rows.append(["script minus script_other", "mean of both opponents", len(common), interval(ideal)[0], ""])
        table(["arm", "opponent", "seeds", "mean reward, all 200 hands", "SD per hand"], rows)
        print("`script` plays the script made for its opponent, `script_other` the one made for the other opponent.")
        print("Their difference is what a perfect opponent-specific learner could show in the swap test.\n")

    for arm in learners:
        seeds = []
        for seed in range(2000, 2020):            # the first seeds with every session of this arm, as the referee counts them
            if all(seed in online[arm, o] for o in OPPONENTS) and all(seed in frozen[arm, t, p] for t in OPPONENTS for p in OPPONENTS):
                seeds.append(seed)
            else:
                break
        print(f"## {8 if arm == 'sd' else 9}. `{arm}`: {len(seeds)} seeds ({seeds[0] if seeds else '-'} to {seeds[-1] if seeds else '-'})\n")
        if len(seeds) < 4:
            print("Fewer than 4 complete seeds: no interval.\n")
            continue
        own = [statistics.fmean(statistics.fmean(rewards(online[arm, o][s])) for o in OPPONENTS) for s in seeds]
        rows = [[f"{arm} minus {best} (best single non-learning policy), mean of both opponents, hands 101 to 200",
                 *interval([x - best_pair[s] for x, s in zip(own, seeds)])]]
        for other in ("none", "script"):
            for opp in OPPONENTS:
                if all(s in online.get((other, opp), {}) for s in seeds):
                    rows.append([f"{arm} minus {other}, {opp}, hands 101 to 200", *interval([
                        statistics.fmean(rewards(online[arm, opp][s])) - statistics.fmean(rewards(online[other, opp][s])) for s in seeds])])
        cell = lambda trained, played, s: statistics.fmean(rewards(frozen[arm, trained, played][s], slice(0, 100)))
        a, b = OPPONENTS
        rows.append([f"{arm} swap test: frozen adapters, own opponent minus other opponent",
                     *interval([(cell(a, a, s) + cell(b, b, s) - cell(a, b, s) - cell(b, a, s)) / 2 for s in seeds])])
        table(["number", "mean and 95% t interval over seeds", "95% bootstrap interval over seeds"], rows)
        table(["frozen adapter trained on", "played against", "mean reward, 100 hands"],
              [[t, p, f"{statistics.fmean(cell(t, p, s) for s in seeds):+.2f}"] for t in OPPONENTS for p in OPPONENTS])
        rows = []
        for opp in OPPONENTS:
            for lo in range(0, 200, 50):
                mine = [r for s in seeds for r in rewards(online[arm, opp][s], slice(lo, lo + 50))]
                base = [r for s in seeds for r in rewards(online["none", opp][s], slice(lo, lo + 50))]
                count = collections.Counter(letter(x) for s in seeds for h, steps in hands(online[arm, opp][s]).items()
                                            if lo < h <= lo + 50 for x in steps)
                n = max(1, sum(count.values()))
                rows.append([opp, f"{lo + 1} to {lo + 50}", f"{statistics.fmean(mine):+.2f}", f"{statistics.fmean(base):+.2f}",
                             *[f"{100 * count[k] / n:.0f}%" for k in "ABCD"]])
        table(["opponent", "hands", f"{arm} mean reward", "none mean reward, same deals", "A", "B", "C", "D"], rows)
        invalid = sum(x["invalid"] for o in OPPONENTS for s in seeds for x in online[arm, o][s]["interactions"])
        updates = [online[arm, o][s].get("system_artifacts") or {} for o in OPPONENTS for s in seeds]
        print(f"Invalid actions in the {arm} training sessions: {invalid}. Updates per session: "
              f"{statistics.fmean(u.get('updates', 0) for u in updates):.0f} on average.\n")
        if arm == "teach":                        # the system counted how often the student picked the letter of its teacher
            def share(traces, block=None):
                counts = [(t.get("system_artifacts") or {}).get("teacher_agreement") or {} for t in traces]
                pairs = [v for c in counts for k, v in c.items() if block is None or k == block]
                return f"{100 * sum(p[0] for p in pairs) / max(1, sum(p[1] for p in pairs)):.0f}%"
            print("Share of the student's decisions that are the script's letter. The target puts 90% on that letter.\n")
            table(["opponent", *[f"hands {lo + 1} to {lo + 50}" for lo in range(0, 200, 50)]],
                  [[opp, *[share([online[arm, opp][s] for s in seeds], str(lo + 1)) for lo in range(0, 200, 50)]] for opp in OPPONENTS])
            table(["frozen adapter trained on", "played against", "share equal to the script for the played opponent"],
                  [[t, p, share([frozen[arm, t, p][s] for s in seeds])] for t in OPPONENTS for p in OPPONENTS])


if __name__ == "__main__":
    main(sys.argv[1])
