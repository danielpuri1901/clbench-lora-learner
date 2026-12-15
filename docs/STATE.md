# State

Read this first in every session. Rewrite it, do not append. Keep it under 60 lines.

## Goal
Decide whether a small open model can learn across episodes on Continual Learning Bench by updating its weights, with play that depends on the opponent.

## Where we are (2026-12-15, about 16:30 CET)
Phase 2 is in progress. The registered gate stopped plan A: `referee.py --gate` exit 1.
Told about its opponent, Qwen3-4B does not beat the best single fixed policy: -0.04 big blinds per hand, 95% interval [-0.25, +0.18], 20 seeds.
No app is running. The main session does every Azure portal action; the phase 2 agent never opens the portal.
**Waiting for Daniel's choice** (newest entry of `docs/DECISIONS.md`): write up now, or run the plan B gate (18 to 23 EUR), or an exploratory `sd` run on the 4B model (about 28 EUR, not registered).

## What exists
- `docs/process-review.md`, `docs/research/`: phase 1.
- `docs/design.md`: the pre-registration with amendment 1. `referee.py`: frozen, current SHA-256 in `docs/DECISIONS.md`.
- `results/phase2/stage01`: plan A stage 1, 241 slim traces and the raw archive (git-ignored). Two failed starts beside it, logs only.
- `results-tables/`: `headroom.md`, `phase2-stage1.md` (cross-check and action tables), `phase2-stage1-referee.txt`, `phase2-stage1-evidence.sha256`.
- `job.json` on main: the plan B gate (Qwen/Qwen3-14B, precision probe first, 12 seeds, one app).

## Findings so far
- The fixed policies measured in the benchmark agree with `headroom.py`: cc -0.01 and +0.17, minraise -0.07 and +0.45, betonce -0.03 and +0.47.
- The told model changes its play against the calling station (bets less, and its bet hands win 62%) but gains little. Against fit or fold it ignores the advice and bets again after a call in 99% of cases.
- bf16 letter scores are up to 0.60 nats from float32, so the model runs in float32 with TF32 products.
- One timed `sd` session (seed 999, calling station) scored +2.0 per hand. One session, not evidence.

## Next
- On "write up now": `WRITEUP.md` with the gate stop as the result, second novelty check.
- On "plan B gate": main session starts `memory-arms`; copy to `results/phase2-planB/stage01` (its own folder, the referee refuses mixed models); `python3 -I referee.py results/phase2-planB --gate`.
- On "exploratory run": new `job.json` (stage `test`, arms `sd`, config `lr1.5e-4_m8`, model 4B float32, 12 seeds), reported as exploratory.

## How a stage runs
The app fetches the main branch as a tarball and runs `run_on_gpu.sh`, which runs `run_stage.py` with `job.json`.
STATUS first line: `start app=... stage=...`. Last line: `all sessions finished: N done, M failed`, then a file `DONE` or `FAILED`.
A line that starts with `FAILED:` means the run stopped early. The app bills until it is stopped. A stop destroys the results: copy first with `fetch_results.py`.

## Caps
- Phase 2 wall clock: 30 hours from 2026-12-15 12:55 CET.
- Money: phase 2 has cost about 10.3 EUR. Credit left about 135 EUR (main session's estimate, the portal lags). Floor 20 EUR. About 4.5 EUR per A100 hour.

## Azure state (as reported by the main session)
Resource group `rg-danielpuri1901-4976`, Sweden Central. App `memory-arms`: Stopped since about 15:13 UTC. App `gpu-quota-check`: no GPU. No second app.

## Known broken or unverified
- Plan B code (14B load, sequential precision probe, disk check) has not run on a GPU. The disk size of the container is unknown; the job fails in the first second if less than 45 GB is free.
- Plan B times are the 4B times scaled by the parameter count. Not measured.
- The frozen swap sessions and the `pg` and `naive` updates have not run on a GPU.
- Daniel has been told about amendment 1 and the harness decisions only through the main session.
