"""Tables behind docs/process-review.md, computed from the first attempt's local traces and server logs.

Run: python3 -I review_tables.py > results-tables/first-attempt-review.md
Prints counts only. It never prints a prompt, a reply or a card, so the output is safe to commit.
"""
import collections, json, re, statistics
from pathlib import Path

ROOT = Path(__file__).parent / "results"
CS, FF = "azure-a100-2026-12-14", "azure-a100-2026-12-15-fit-or-fold"
TRACES = "clb_results/exploitable_poker/traces"
GROUPS = {  # (opponent, arm) -> trace folder
    ("calling_station", "none"): f"{CS}/{TRACES}/2026-12-14T22-18-12.131180Z",
    ("calling_station", "lora"): f"{CS}/{TRACES}/2026-12-14T22-18-12.130836Z",
    ("calling_station", "prompt"): f"{CS}/{TRACES}/2026-12-15T01-24-52.223498Z",
    ("fit_or_fold", "none"): f"{FF}/{TRACES}/2026-12-15T08-51-07.339909Z",
    ("fit_or_fold", "lora"): f"{FF}/{TRACES}/2026-12-15T08-51-07.340006Z",
}
PASSES = ["baseline", "run_0000", "run_0001", "run_0002"]
RUNS = PASSES[1:]
ECHO = re.compile(r"no bet to call|need \d+ to call", re.I)      # wording that the environment's prompt uses
MENU = re.compile(r"What's your action\?.*?only used for RAISE\.", re.S)


def load(group, name):
    return json.load(open(ROOT / GROUPS[group] / f"{name}.json"))


def hands(trace):
    """Interactions grouped by hand, in the order played."""
    out = collections.OrderedDict()
    for step in trace["interactions"]:
        out.setdefault(step["query"]["instance_id"], []).append(step)
    return out


def action(step):
    return step["response"]["action"]["action"].upper()


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")
    print()


def main():
    print("# First attempt: tables for the process review\n")
    print("Computed by `review_tables.py` from the local traces and model server logs. Rewards are big blinds.\n")

    print("## 1. Every pass, per arm\n")
    rows = []
    for group in GROUPS:
        for name in PASSES:
            t = load(group, name)
            rewards = [o["reward"] for o in t["instance_outcomes"]]
            acts = collections.Counter(action(s)[:5] for s in t["interactions"])
            n = sum(acts.values())
            played = len(hands(t))
            rows.append([*group, name, len(rewards), played, f"{sum(rewards):+.1f}", f"{statistics.pstdev(rewards):.1f}",
                         f"{min(rewards):+.1f}", f"{max(rewards):+.1f}", f"{100 * acts['RAISE'] / n:.0f}%",
                         f"{100 * acts['CHECK'] / n:.0f}%"])
    table(["opponent", "arm", "pass", "hands", "hands with a decision", "total", "SD per hand", "worst hand", "best hand",
           "raise share", "check share"], rows)

    print("## 2. The runs replay the same 30 deals\n")
    print("Number of deals (of 30) whose reward is identical in two passes of the same arm.\n")
    rows = []
    for group in GROUPS:
        per = {n: {o["instance_id"]: o["reward"] for o in load(group, n)["instance_outcomes"]} for n in PASSES}
        ids = set(per["baseline"])
        assert all(set(per[n]) == ids for n in PASSES), "passes must hold the same deal ids"
        pairs = [(a, b) for i, a in enumerate(RUNS) for b in RUNS[i + 1:]]
        rows.append([*group, len(ids), *[sum(per[a][i] == per[b][i] for i in ids) for a, b in pairs]])
    table(["opponent", "arm", "distinct deal ids over all 4 passes", "run 1 = run 2", "run 1 = run 3", "run 2 = run 3"], rows)

    print("## 3. Calling station: who wins the showdown on the 30 deals, by seat\n")
    print("Taken from LoRA run 3, which checks every deal down, so the reward sign is the showdown result.\n")
    t = load(("calling_station", "lora"), "run_0002")
    reward = {o["instance_id"]: o["reward"] for o in t["instance_outcomes"]}
    seats = collections.Counter()
    for iid, steps in hands(t).items():
        seat = "big blind" if "Your position: Big blind" in steps[0]["query"]["prompt"] else "button"
        seats[seat, "win" if reward[iid] > 0 else "loss" if reward[iid] < 0 else "tie"] += 1
    table(["seat", "wins", "losses", "ties"], [[s, seats[s, "win"], seats[s, "loss"], seats[s, "tie"]] for s in ("button", "big blind")])
    none = load(("calling_station", "none"), "run_0001")
    reward = {o["instance_id"]: o["reward"] for o in none["instance_outcomes"]}
    stake = collections.defaultdict(list)
    for iid, steps in hands(none).items():
        seat = "big blind" if "Your position: Big blind" in steps[0]["query"]["prompt"] else "button"
        stake[seat].append(abs(reward[iid]))
    table(["seat", "median size of the no-memory arm's result per deal"], [[s, statistics.median(v)] for s, v in stake.items()])
    print("Does the no-memory arm bet more when it holds the better hand? Mean size of its result, all 4 passes, deals without a fold.\n")
    size = collections.defaultdict(list)
    for name in PASSES:
        t = load(("calling_station", "none"), name)
        reward = {o["instance_id"]: o["reward"] for o in t["instance_outcomes"]}
        for iid, steps in hands(t).items():
            if any(action(s) == "FOLD" for s in steps):
                continue
            seat = "big blind" if "Your position: Big blind" in steps[0]["query"]["prompt"] else "button"
            size[seat, "won" if reward[iid] > 0 else "lost"].append(abs(reward[iid]))
    table(["seat", "deals won", "mean size when won", "deals lost", "mean size when lost"],
          [[s, len(size[s, "won"]), f"{statistics.mean(size[s, 'won']):.1f}", len(size[s, "lost"]),
            f"{statistics.mean(size[s, 'lost']):.1f}"] for s in ("button", "big blind")])

    print("## 4. Raises by number of updates done (LoRA arm, 3 runs pooled)\n")
    rows = []
    for opponent in ("calling_station", "fit_or_fold"):
        pool = collections.defaultdict(lambda: [0, 0])
        for name in RUNS:
            for i, steps in enumerate(hands(load((opponent, "lora"), name)).values()):
                pool[i][0] += sum(action(s).startswith("RAISE") for s in steps)
                pool[i][1] += len(steps)
        for lo, hi in ((0, 1), (2, 4), (5, 9), (10, 14), (15, 29)):
            r = sum(pool[i][0] for i in range(lo, hi + 1) if i in pool)
            n = sum(pool[i][1] for i in range(lo, hi + 1) if i in pool)
            rows.append([opponent, f"{lo} to {hi}", r, n, f"{100 * r / n:.0f}%"])
    table(["opponent", "updates done", "raises", "actions", "raise share"], rows)

    print("## 5. Replies that reuse the environment's wording, and invalid actions\n")
    print("A reply counts when its reasoning text contains \"no bet to call\" or \"need N to call\".\n")
    rows = []
    for group in GROUPS:
        if group[1] == "prompt":
            continue
        first = last = nf = nl = invalid = glued = 0
        for name in RUNS:
            hs = list(hands(load(group, name)).values())
            for part, chunk in (("first", hs[:5]), ("last", hs[-10:])):
                hit = sum(bool(ECHO.search(s["response"]["action"]["thinking"])) for steps in chunk for s in steps)
                n = sum(len(steps) for steps in chunk)
                if part == "first":
                    first, nf = first + hit, nf + n
                else:
                    last, nl = last + hit, nl + n
            for steps in hs:
                invalid += sum(s["observation"]["content"].startswith("Invalid") for s in steps)
                glued += sum(bool(re.fullmatch(r"RAISE \d+", action(s))) for s in steps)
        rows.append([*group, f"{first} of {nf}", f"{last} of {nl}", invalid, glued])
    table(["opponent", "arm", "first 5 hands", "last 10 hands", "invalid actions", "action field holds \"RAISE N\""], rows)

    print("## 6. What the update trains on (LoRA arm, characters per hand)\n")
    rows = []
    for opponent in ("calling_station", "fit_or_fold"):
        c, shown, n = collections.Counter(), collections.Counter(), 0
        for name in RUNS:
            for steps in hands(load((opponent, "lora"), name)).values():
                n += 1
                for s in steps:
                    prompt = s["query"]["prompt"] or ""
                    menu = MENU.search(prompt)
                    brief = max(prompt.find("Hand #"), 0)
                    c["fixed action menu and schema line"] += len(menu.group(0)) if menu else 0
                    c["fixed task brief"] += brief
                    c["state block (labels, cards, pot)"] += len(prompt) - brief - (len(menu.group(0)) if menu else 0)
                    for word in re.findall(r"[A-Z]+", (re.search(r"Opponent's actions?: (.*)", prompt) or [0, ""])[1]):
                        shown[word] += 1
                    obs = s["observation"]["content"]
                    if obs.startswith("Hand "):
                        c["hand result text"] += len(obs)
                        line = re.search(r"Net chip change this hand: [+-]\d+ chips", obs)
                        c["reward line inside the result text"] += len(line.group(0)) if line else 0
                    else:
                        c["other feedback"] += len(obs)
        total = sum(v for k, v in c.items() if not k.startswith("reward line"))
        for k, v in c.items():
            rows.append([opponent, k, round(v / n), f"{100 * v / total:.1f}%"])
        rows.append([opponent, "opponent actions shown in prompts", " ".join(f"{k} {v}" for k, v in sorted(shown.items())), ""])
    table(["opponent", "part of the trained text", "characters per hand", "share"], rows)

    print("## 7. Update loss on the trained text (LoRA arm)\n")
    rows = []
    for opponent, folder in (("calling_station", CS), ("fit_or_fold", FF)):
        runs, total = [[]], 0
        for line in open(ROOT / folder / "model_server_8002.log", errors="replace"):
            if line.startswith("/reset"):
                runs.append([])
            elif line.startswith("/update"):
                runs[-1].append(json.loads(line.split(" ", 1)[1]))
                total += 1
        long = [r for r in runs if len(r) > 3]
        for at in (0, 2, 5, 9, 19):
            rows.append([opponent, at + 1, " ".join(f"{r[at]['loss_before']:.2f}" for r in long)])
        rows.append([opponent, "updates per run", " ".join(str(len(r)) for r in long)])
        rows.append([opponent, "updates in the whole arm", total])
    table(["opponent", "update number", "loss before the update, runs 1 to 3"], rows)

    print("## 8. Fit or fold: deals that end before the system acts\n")
    rows = []
    for arm in ("none", "lora"):
        for name in RUNS:
            history = load(("fit_or_fold", arm), name)["result"]["metrics"]["hand_history"]
            rows.append([arm, name, sum(not any(a["player"] == "system" for a in h["actions"]) for h in history), len(history)])
    table(["arm", "run", "deals with no system action", "deals"], rows)

    print("## 9. Fit or fold, no-memory arm: where the chips go (3 runs pooled)\n")
    split = collections.defaultdict(lambda: [0, 0.0, 0])
    for name in RUNS:
        t = load(("fit_or_fold", "none"), name)
        first = {iid: steps[0]["query"]["prompt"] for iid, steps in hands(t).items()}
        raises = {iid: sum(action(s).startswith("RAISE") for s in steps) for iid, steps in hands(t).items()}
        for h in t["result"]["metrics"]["hand_history"]:
            iid = h["instance_id"]
            if iid not in first:
                key = "opponent folds before the system acts"
            else:
                seat = "big blind" if "Your position: Big blind" in first[iid] else "button"
                end = "opponent folds" if h["actions"][-1] == {"player": "opponent", "action": "FOLD", "amount": None} \
                    else "system folds" if any(a["player"] == "system" and a["action"] == "FOLD" for a in h["actions"]) \
                    else "showdown"
                key = f"system on the {seat}, {end}"
            split[key][0] += 1
            split[key][1] += h["profit"] / 10
            split[key][2] += raises.get(iid, 0)
    table(["case", "deals", "total", "mean per deal", "system raises per deal"],
          [[k, v[0], f"{v[1]:+.1f}", f"{v[1] / v[0]:+.2f}", f"{v[2] / v[0]:.1f}"] for k, v in sorted(split.items())])

    print("## 10. Calling station, prompt-memory arm: one script repeated\n")
    rows = []
    for name in RUNS:
        t = load(("calling_station", "prompt"), name)
        free_folds = sum(action(s) == "FOLD" and s["query"]["metadata"]["chips_to_call"] == 0 for s in t["interactions"])
        scripts = collections.Counter(" ".join(action(s)[:5] for s in steps) for steps in hands(t).values())
        rows.append([name, free_folds, scripts.most_common(1)[0][1], len(scripts)])
    table(["run", "folds with nothing to call", "deals that follow the most common action sequence", "distinct action sequences"], rows)


if __name__ == "__main__":
    main()
