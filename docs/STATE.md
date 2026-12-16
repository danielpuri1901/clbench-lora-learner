# State

Read this first in every session. Rewrite it, do not append. Keep it under 60 lines.

## Goal
Decide whether a small open model can learn across episodes by updating its weights.
First bench: Continual Learning Bench poker. Under test since 2026-12-15: terminal tasks run through Harbor.

## Where we are (2026-12-16, about 04:50 CET)
Poker is closed for now. Registered result: the gate stopped plan A (`referee.py --gate` exit 1).
Exploratory stage `learn`: own-hindsight learner `sd` shows no learning; the perfect-teacher control `teach` learns (swap test +0.82 [+0.25, +1.38], 6 seeds). Copy in `results/phase2/explore01`.
Harbor job `smoke-1` ended 03:32 UTC, exit 0, copied to `results/harbor/smoke-1` (git-ignored).
- terminus-2, 20 fixed TBLite tasks: OpenThinkerAgent-32B passed 10 of 18 measured, OpenThinkerAgent-8B-RL 5 of 14.
- 14.2 and 9.2 minutes per task; a 100-task pass costs about 32 and 26 EUR. About 4 Daytona sandboxes ran at once: the tier sets the speed.
Job `forks-1` runs on `memory-arms` since 03:38:21 UTC and ends by 06:17 UTC: 32B model, 4 named tasks, replay from 3 steps, 8 repeats, then lessons.
Its probe: no VM snapshot in region eu, so no live fork yet; the cold copy of a container sandbox works.
Job `probe-2` is the active `job.json`: the fork probe alone, in region us and with our own VM snapshot. The chain starts it after `forks-1`.

## Harbor code
- `harbor_stage.py` (smoke stage), `forks_stage.py`, `replay_agent.py`, `fork_probe.py`, `chain.py`. Templates: `job.harbor-smoke.json`, `job.forks.json`. Active job: `job.json`.
- How they are built and tonight's settings: the four newest entries of `docs/DECISIONS.md`.
- Sandboxes: Daytona tier 1 (10 vCPU, 10 GiB, 30 GiB at once; restricted egress). Env var: `DAYTONA_API_KEY` from the secret `daytona-api-key`.
- The replay agent is not terminus-2. Its pass rates do not compare with `smoke-1` or with model cards.

## What exists
- `docs/process-review.md`, `docs/research/`: phase 1, and `2026-12-16-replay-from-a-middle-step.md` (prior work on replay; same-state replay as a gate for lessons is not new). `docs/design.md`: the pre-registration with amendment 1.
- `referee.py`: frozen, SHA-256 in `docs/DECISIONS.md`. `phase2_tables.py`: the second code path.
- `harbor_tables.py`: tables of the Harbor jobs from their summary files; `results-tables/harbor-smoke-1.md` is the first. `job.poker-learn.json`: the poker job that `test_system.py` reads.
- `results/phase2/stage01` and `explore01` (git-ignored). `results-tables/`: tables, referee outputs and evidence hashes for both.
- `lora_online/scripts.py`: the two card-reading scripts used by `teach`, `script` and `script_other`.

## Next
1. Main session: copy `/forks-1/` and `/probe-2/`, stop the app by 07:00 UTC, check Daytona for leftover sandboxes.
2. Fill the formulas of section 6 of the replay research note from the measured pass rates.
3. Morning report to Daniel. `WRITEUP.md` for poker only after he has been asked about scope and structure.

## How a stage runs
The app fetches the main branch as a tarball and runs `run_on_gpu.sh`, which runs `chain.py`: the job of `job.json` first.
Then it runs every job with a new `"id"` that appears in `job.json` on main (checked every 2 minutes), until `"chain_deadline_utc"`.
A container restart fetches main again and runs its `job.json` from zero. Each job has its folder `/<id>/` under the served directory.
A job ends with `all sessions finished: N done, M failed` and a file `DONE` or `FAILED` in its folder; the chain ends with the same words.
The app bills until it is stopped. A stop destroys the results: copy first.

## Caps
- Money (estimates, the portal lags): stage `learn` about 37 EUR, `smoke-1` about 11.6 EUR. Credit left about 81 EUR before `forks-1`.
- Tonight after `learn`: at most 6 A100 hours (about 27 EUR). The GPU app must be stopped by 07:00 UTC on 2026-12-16.
- Never upgrade the Azure trial or the Daytona tier. No card on either.

## Rules that hold
- The main session does every Azure portal action. Agents never open the portal.
- Nothing from a benchmark goes into git: no task text, prompts, replies or trajectories. Only script-computed tables.
- No outward action without Daniel. Drafts go to `docs/HELD.md`.

## Known broken or unverified
- The extra tries of `fork_probe.py` (region us, own VM snapshot) have not run against the real platform.
- Costs for 14B models are scaled from 4B timings, not measured.
