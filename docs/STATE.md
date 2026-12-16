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
Daniel asked for a Harbor smoke test after this run. Its code is on main and has never run. `job.json` on main is still stage `learn`.

## Harbor smoke test (code on main, not started)
- Files: `harbor_stage.py`, `job.harbor-smoke.json` (not active), `chain.py`. How it is built: newest entry of `docs/DECISIONS.md`.
- Plan: preflight on Daytona without a model, then OpenThinkerAgent-8B-RL and OpenThinkerAgent-32B on 20 fixed OpenThoughts-TBLite tasks with terminus-2.
- Output per model: pass rate, minutes per task, and the hours and EUR of a 100-task pass. Cap 3 hours.
- Sandboxes: Daytona tier 1 (10 vCPU, 10 GiB, 30 GiB at once; restricted egress). The stage starts a task only when the account has room.
- The only env var it needs: `DAYTONA_API_KEY` (secret `daytona-api-key` on `memory-arms`).
- Daniel approved the overnight plan on 2026-12-16: this smoke test, then fork tests A to C.
- Fork job `forks-1` (code on main, not started): `forks_stage.py`, `replay_agent.py`, `fork_probe.py`, `job.forks.json`. Replays of agent runs from a middle step, a probe of Daytona's fork, lessons. Exploratory. At most 2.4 hours.

## What exists
- `docs/process-review.md`, `docs/research/`: phase 1. `docs/design.md`: the pre-registration with amendment 1.
- `referee.py`: frozen, SHA-256 in `docs/DECISIONS.md`. `phase2_tables.py`: the second code path.
- `results/phase2/stage01`: plan A stage 1 (git-ignored). `results-tables/`: the stage 1 tables and hashes.
- `lora_online/scripts.py`: the two card-reading scripts used by `teach`, `script` and `script_other`.

## Next
1. When STATUS ends with DONE or FAILED: `python3 -I fetch_results.py <app url> results/phase2/explore01`, check the copy, stop the app.
2. `python3 -I referee.py results/phase2` (report the exit code as exploratory), then
   `python3 -I phase2_tables.py results/phase2 > results-tables/phase2-explore.md`.
3. Only after step 1: copy `job.harbor-smoke.json` over `job.json` (id `smoke-1`), push, add the env var, start the app.
4. `WRITEUP.md` for poker: the gate stop as the result, the exploratory run in its own section.

## How a stage runs
The app fetches the main branch as a tarball and runs `run_on_gpu.sh`, which runs `chain.py`: the job of `job.json` first.
Then it runs every job with a new `"id"` that appears in `job.json` on main (checked every 2 minutes), until `"chain_deadline_utc"`.
A container restart fetches main again and runs its `job.json` from zero. Each job has its folder `/<id>/` under the served directory.
A job ends with `all sessions finished: N done, M failed` and a file `DONE` or `FAILED` in its folder; the chain ends with the same words.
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
- The Harbor stages and the chain have never run in the container. Tested only with stand-ins: Harbor, vLLM, Daytona, the installs, the downloads.
- Stage `learn` results are not copied or analysed yet. The interim look (6 of 12 `sd` seeds, no gain) is partial.
- Costs for 14B and 32B models are scaled from 4B timings, not measured.
