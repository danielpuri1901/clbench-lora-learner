# State

Read this first in every session. Rewrite it, do not append. Keep it under 60 lines.

## Goal
Decide whether a small open model can learn across episodes by updating its weights.
First bench: Continual Learning Bench poker. Under test since 2026-12-15: terminal tasks run through Harbor.

## Where we are (2026-12-16, about 00:45 CET)
The registered poker result is fixed: the gate stopped plan A (`referee.py --gate` exit 1).
Told about its opponent, Qwen3-4B does not beat the best single fixed policy: -0.04 big blinds per hand, 95% interval [-0.25, +0.18], 20 seeds.
The exploratory stage `learn` is running on `memory-arms` since 16:43:44 UTC (commit 8d80e92). Nothing it produces is a registered result.
`sd` finished at 22:26 UTC (24 of 36 chains, 0 failed). The `teach` control is at chain 29 of 36 and should end near 00:55 UTC.
Daniel asked for a Harbor smoke test after this run. The phase 2 agent is building it; its files are not committed yet.

## Harbor smoke test (in progress, not committed)
- Files in the working tree: `harbor_stage.py`, `job.harbor-smoke.json`, changes in `run_stage.py` and `test_system.py`.
- Plan: preflight on Daytona without a model, then OpenThinkerAgent-8B-RL and OpenThinkerAgent-32B on 20 fixed OpenThoughts-TBLite tasks with the terminus-2 agent.
- Output: pass rate and minutes per task for each model, and the price of a full 100-task pass.
- Sandboxes: Daytona, tier 1 (10 vCPU, 10 GiB and 30 GiB at once; 4 vCPU, 8 GiB and 10 GiB per sandbox; restricted egress).
- The key is the secret `daytona-api-key` on `memory-arms`. The main session adds the env var `DAYTONA_API_KEY` as a reference to it.
- Daniel approved the overnight plan on 2026-12-16: this smoke test, then fork tests A to C (newest entry of `docs/DECISIONS.md`).
- The app must take a second job without a restart; the agent adds that to the launch path.

## What exists
- `docs/process-review.md`, `docs/research/`: phase 1. `docs/design.md`: the pre-registration with amendment 1.
- `referee.py`: frozen, SHA-256 in `docs/DECISIONS.md`. `phase2_tables.py`: the second code path.
- `results/phase2/stage01`: plan A stage 1 (git-ignored). `results-tables/`: the stage 1 tables and hashes.
- `lora_online/scripts.py`: the two card-reading scripts used by `teach`, `script` and `script_other`.

## Next
1. When STATUS ends with DONE or FAILED: `python3 -I fetch_results.py <app url> results/phase2/explore01`, check the copy, stop the app.
2. `python3 -I referee.py results/phase2` (report the exit code as exploratory), then
   `python3 -I phase2_tables.py results/phase2 > results-tables/phase2-explore.md`.
3. Only after step 1: copy `job.harbor-smoke.json` over `job.json`, push, add the env var, start the app.
4. `WRITEUP.md` for poker: the gate stop as the result, the exploratory run in its own section.

## How a stage runs
The app fetches the main branch as a tarball and runs `run_on_gpu.sh`, which runs `run_stage.py` with `job.json`.
A container restart fetches main again, so `job.json` on main must match the stage that should run.
STATUS first line: `start app=... stage=...`. Last line: `all sessions finished: N done, M failed`, then a file `DONE` or `FAILED`.
The app bills until it is stopped. A stop destroys the results: copy first.

## Caps
- Money: phase 2 before this stage about 10.3 EUR; stage `learn` about 39 EUR when it ends (estimate). Credit left after it about 93 EUR (estimate, the portal lags).
- Tonight after `learn`: at most 6 A100 hours (about 27 EUR). The GPU app must be stopped by 07:00 UTC on 2026-12-16.
- Never upgrade the Azure trial or the Daytona tier. No card on either.

## Rules that hold
- The main session does every Azure portal action. Agents never open the portal.
- Nothing from a benchmark goes into git: no task text, prompts, replies or trajectories. Only script-computed tables.
- No outward action without Daniel. Drafts go to `docs/HELD.md`.

## Known broken or unverified
- The Harbor stage has never run: the Harbor result layout, vLLM with a 61 GiB model, Daytona tier limits and egress are all untested.
- Stage `learn` results are not copied or analysed yet. The interim look (6 of 12 `sd` seeds, no gain) is partial.
- Costs for 14B and 32B models are scaled from 4B timings, not measured.
