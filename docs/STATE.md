# State

Read this first in every session. Rewrite it, do not append. Keep it under 60 lines.

## Goal
Decide whether a small open model can learn across episodes on Continual Learning Bench by updating its weights, with play that depends on the opponent.

## Where we are (2026-12-15, about 17:40 CET)
The registered result is fixed: the gate stopped plan A (`referee.py --gate` exit 1).
Told about its opponent, Qwen3-4B does not beat the best single fixed policy: -0.04 big blinds per hand, 95% interval [-0.25, +0.18], 20 seeds.
Daniel then chose an **exploratory** learner run on the 4B model and skipped the plan B gate (relayed by the main session).
That run is prepared and not started. Its rules are the newest entry of `docs/DECISIONS.md`. Nothing it produces is a registered result.
No app is running. The main session does every Azure portal action; the phase 2 agent never opens the portal.

## The exploratory stage (`job.json` on main, stage `learn`)
- CPU first: `script` and `script_other` (card-reading scripts as fixed policies), 12 seeds, both opponents. 48 sessions, about a minute.
- Then `sd` (config `lr1.5e-4_m8`), seeds 2000 to 2011, both opponents, each with its two frozen swap sessions. 24 chains.
- Then `teach` (the same learner, target from the script), seeds 2000 to 2005, both opponents, with swap. 12 chains.
- One model server, float32, one session at a time. Projection: about 9.1 hours, about 42 EUR. Cap 50 EUR.
- No new learner starts 10 hours after the start line. Stuck rule for the main session: no DONE or FAILED after 10 h 45 min.

## What exists
- `docs/process-review.md`, `docs/research/`: phase 1.
- `docs/design.md`: the pre-registration with amendment 1. `referee.py`: frozen, SHA-256 in `docs/DECISIONS.md`.
- `results/phase2/stage01`: plan A stage 1, 241 slim traces and the raw archive (git-ignored). Two failed starts beside it, logs only.
- `results-tables/`: `headroom.md`, `phase2-stage1.md`, `phase2-stage1-referee.txt`, `phase2-stage1-evidence.sha256`.
- `lora_online/scripts.py`: the two scripts. `headroom.py` plays the same functions and reproduces its table exactly.

## Findings so far
- The fixed policies measured in the benchmark agree with `headroom.py`: cc -0.01 and +0.17, minraise -0.07 and +0.45, betonce -0.03 and +0.47.
- The told model changes its play against the calling station but gains little. Against fit or fold it ignores the advice and bets again after a call in 99% of cases.
- bf16 letter scores are up to 0.60 nats from float32, so the model runs in float32 with TF32 products.
- One timed `sd` session (seed 999, calling station) scored +2.0 per hand. One session, not evidence.

## Next
1. Main session: read the credit, start `memory-arms` on the commit that holds stage `learn`, check the first STATUS lines.
2. When STATUS ends with DONE or FAILED: `python3 -I fetch_results.py <app url> results/phase2/explore01`, then stop the app.
3. Phase 2 agent: `python3 -I referee.py results/phase2` (report the exit code as exploratory), then
   `python3 -I phase2_tables.py results/phase2 > results-tables/phase2-explore.md`, hashes of the evidence, ledger entry.
4. Then `WRITEUP.md`: the gate stop as the result, the exploratory run in its own section, second novelty check.

## How a stage runs
The app fetches the main branch as a tarball and runs `run_on_gpu.sh`, which runs `run_stage.py` with `job.json`.
STATUS first line: `start app=... stage=...`. Last line: `all sessions finished: N done, M failed`, then a file `DONE` or `FAILED`.
A line that starts with `FAILED:` means the run stopped early. The app bills until it is stopped. A stop destroys the results: copy first.

## Caps
- Phase 2 wall clock: 30 hours from 2026-12-15 12:55 CET.
- Money: phase 2 has cost about 10.3 EUR. Credit left about 135 EUR (main session's estimate, the portal lags). Floor 20 EUR. About 4.5 EUR per A100 hour.
- This stage: 50 EUR.

## Azure state (as reported by the main session)
Resource group `rg-danielpuri1901-4976`, Sweden Central. App `memory-arms`: Stopped since about 15:13 UTC. App `gpu-quota-check`: no GPU. No second app.

## Known broken or unverified
- Not yet run on a GPU: the `teach` update, the frozen swap sessions, the time limit and the hourly pack. All ran in the rehearsal with a fake model.
- The time of an `sd` session against fit or fold (660 s) is an estimate from the decision counts of stage 1. Only the calling-station time is measured.
- The script's winnings are simulated in `headroom.py`, not yet measured in the benchmark. The runner checks them before `teach` starts.
- Daniel has been told about amendment 1 and the harness decisions only through the main session.
