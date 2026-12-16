# State

Read this first in every session. Rewrite it, do not append. Keep it under 60 lines.

## Goal
Decide whether a small open model can learn across episodes by updating its weights.
First bench: Continual Learning Bench poker. Under test since 2026-12-15: terminal tasks run through Harbor.

## Where we are (2026-12-16, about 02:15 CET)
The registered poker result is fixed: the gate stopped plan A (`referee.py --gate` exit 1).
Told about its opponent, Qwen3-4B does not beat the best single fixed policy: -0.04 big blinds per hand, 95% interval [-0.25, +0.18], 20 seeds.
The exploratory stage `learn` ended 00:51:09 UTC: 156 sessions, 0 failed, copied to `results/phase2/explore01`, app stopped. Nothing in it is a registered result.
Its referee run: exit 1, `sd` "no learning detected" (-0.64 [-0.96, -0.33] against the best fixed policy). The control `teach` learns from a good target: swap test +0.82 [+0.25, +1.38], 6 seeds.
Job `smoke-1` runs on `memory-arms` since 00:58:22 UTC (reported by the main session): preflight passed, the first model was downloading.

## Harbor smoke test (code on main, not started)
- Files: `harbor_stage.py`, `job.harbor-smoke.json` (not active), `chain.py`. How it is built: newest entry of `docs/DECISIONS.md`.
- Plan: preflight on Daytona without a model, then OpenThinkerAgent-8B-RL and OpenThinkerAgent-32B on 20 fixed OpenThoughts-TBLite tasks with terminus-2.
- Output per model: pass rate, minutes per task, and the hours and EUR of a 100-task pass. Cap 3 hours.
- Sandboxes: Daytona tier 1 (10 vCPU, 10 GiB, 30 GiB at once; restricted egress). The stage starts a task only when the account has room.
- The only env var it needs: `DAYTONA_API_KEY` (secret `daytona-api-key` on `memory-arms`).
- Daniel approved the overnight plan on 2026-12-16: this smoke test, then fork tests A to C.
- Fork job `forks-1` (code on main, not started): `forks_stage.py`, `replay_agent.py`, `fork_probe.py`, `job.forks.json`. Replays of agent runs from a middle step, a probe of Daytona's fork, lessons. Exploratory. At most 2.4 hours.

## What exists
- `docs/process-review.md`, `docs/research/`: phase 1, and `2026-12-16-replay-from-a-middle-step.md` (prior work on replay; same-state replay as a gate for lessons is not new). `docs/design.md`: the pre-registration with amendment 1.
- `referee.py`: frozen, SHA-256 in `docs/DECISIONS.md`. `phase2_tables.py`: the second code path.
- `results/phase2/stage01` and `explore01` (git-ignored). `results-tables/`: tables, referee outputs and evidence hashes for both.
- `lora_online/scripts.py`: the two card-reading scripts used by `teach`, `script` and `script_other`.

## Next
1. Main session: when `smoke-1` ends, copy `/smoke-1/`, set `"model"` in `job.forks.json`, copy it over `job.json`, push. The chain starts `forks-1`.
2. After `forks-1`: fill the formulas of section 6 of the replay research note from the measured pass rates.
3. `WRITEUP.md` for poker only after Daniel has been asked about scope and structure.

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
- Costs for 14B and 32B models are scaled from 4B timings, not measured.
