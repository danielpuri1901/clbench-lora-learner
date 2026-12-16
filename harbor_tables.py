"""Tables of the Harbor jobs, computed from their summary files. Exploratory: nothing here is a registered result.

    python3 -I harbor_tables.py smoke results/harbor/smoke-1     > results-tables/harbor-smoke-1.md
    python3 -I harbor_tables.py forks results/harbor/forks-1     > results-tables/harbor-forks-1.md
    python3 -I harbor_tables.py --self-check

The output holds counts, times and task names only. No task text, no model text.
Intervals are 95% Wilson intervals. The lesson test uses Fisher's exact test, two-sided.
"""
import json, math, sys
from pathlib import Path


def wilson(passed, n, z=1.96):
    if not n:
        return "-"
    p, d = passed / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{passed}/{n} = {p:.2f} [{max(0, mid - half):.2f}, {min(1, mid + half):.2f}]"


def fisher(a, n1, b, n2):
    """Two-sided p of a passed of n1 against b passed of n2."""
    total, k = n1 + n2, a + b
    prob = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(total, k)
    seen = prob(a)
    return sum(prob(x) for x in range(max(0, k - n2), min(n1, k) + 1) if prob(x) <= seen * (1 + 1e-9))


def smoke(folder):
    out = ["# Harbor smoke job: two agent models on 20 fixed OpenThoughts-TBLite tasks", "",
           "Exploratory. Agent terminus-2, one attempt per task, sandboxes on Daytona tier 1.", ""]
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("summary_*.json"))]
    out += ["| Model | Passed of measured | Agent failures | Infrastructure errors | Cut or not started | Minutes per task | Tokens out per second | 100 tasks: hours, EUR |",
            "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['label']} | {wilson(r['passed'], r['measured'])} | {r['agent_failures']} {r['agent_failure_causes']} | {r['infrastructure_errors']} | "
                   f"{r['stopped_by_the_time_limit'] + r['not_started']} | {r['minutes_per_task_mean']} | {r['server_tokens_out_per_second']} | "
                   f"{r['projected_hours_100_tasks']}, {r['projected_eur_100_tasks']} |")
    out += ["", "| Task | " + " | ".join(r["label"] for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for task in sorted(rows[0]["per_task"]):
        cell = lambda r: (lambda t: t["outcome"] + (f" ({t['cause']})" if t.get("cause") else ""))(r["per_task"][task])
        out.append(f"| {task} | " + " | ".join(cell(r) for r in rows) + " |")
    return out


def forks(folder):
    r = json.loads((folder / "summary.json").read_text())
    out = [f"# Harbor fork job: replay from a middle step, model {r['model']}", "",
           "Exploratory. The agent is the replay agent of this repository, not terminus-2: its pass rates do not compare with the smoke job.", ""]
    probe = r.get("fork_probe") or {}
    out += ["## Test A: can a live sandbox be copied", "", "| Test | Step | Result | Facts |", "|---|---|---|---|"]
    for test in ("a1_hot_fork", "a2_cold_copy"):
        for s in probe.get(test, []):
            facts = ", ".join(f"{k} {v}" for k, v in s.items() if k not in ("step", "ok"))
            out.append(f"| {test} | {s['step']} | {'ok' if s['ok'] else 'refused or failed'} | {facts[:300]} |")
    if r.get("tasks"):
        out += ["", "## Test B: pass rate of replays from a step of one recorded run", "",
                "| Task | Recorded run | Steps | Replays from step: passed of measured | Largest change after step |", "|---|---|---|---|---|"]
        for name, t in r["tasks"].items():
            cells = "; ".join(f"step {k}: {wilson(c['passed'], c['measured'])}" for k, c in t["steps"].items())
            out.append(f"| {name} | {t['backbone']['outcome']} ({t['backbone']['end']}) | {t['backbone']['steps']} | {cells} | "
                       f"{t.get('decisive_after_step')} ({t.get('change')}) |")
        s = r.get("replayed_states") or {}
        out += ["", f"Replayed state against the recorded hash at the same step: same {s.get('same')}, different {s.get('different')}, "
                    f"not compared {s.get('not_compared')}, different rate {s.get('different_rate')}.", "",
                "## Test C: the same step with and without a lesson", "", "| Task | Step | Without lesson | With lesson | Fisher p |", "|---|---|---|---|---|"]
        for name, t in r["tasks"].items():
            if "lesson" in t:
                (a, n1), (b, n2) = t["lesson"]["without"], t["lesson"]["with"]
                p = f"{fisher(a, n1, b, n2):.3f}" if n1 and n2 else "-"
                out.append(f"| {name} | {t['lesson']['step']} | {wilson(a, n1)} | {wilson(b, n2)} | {p} |")
        run = r.get("run") or {}
        out += ["", f"Runs measured {run.get('measured')}, infrastructure errors {run.get('infrastructure_errors')}, "
                    f"cut by the time limit {run.get('stopped_by_the_time_limit')}, not started {run.get('not_started')}, wall minutes {run.get('wall_minutes')}."]
    return out


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        assert wilson(5, 14) == "5/14 = 0.36 [0.16, 0.61]" and wilson(0, 0) == "-", wilson(5, 14)
        assert abs(fisher(1, 8, 7, 8) - 0.0101) < 1e-3 and abs(fisher(4, 8, 4, 8) - 1.0) < 1e-9, fisher(1, 8, 7, 8)
        print("harbor_tables self-check pass")
    else:
        print("\n".join({"smoke": smoke, "forks": forks}[sys.argv[1]](Path(sys.argv[2]))))
