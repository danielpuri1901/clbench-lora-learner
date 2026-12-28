# State

Read this first in every session. Rewrite it, do not append. Keep it under 60 lines.

## Goal
Decide whether a small open model can learn across episodes by updating its weights.
First bench: Continual Learning Bench poker. Second, since 2026-12-15: terminal tasks run through Harbor with Daytona sandboxes.

## Where we are (2026-12-28)
The workshop paper is stopped (Daniel, 2026-12-28, see DECISIONS). Focus now: learn Harbor and Terminal-Bench the way research teams use them. The findings below are from 2026-12-17 and before.
First result, exploratory (`credit_check.py`, `results-tables/credit-check.md`): on saved poker hands the outcome is close to a coin as credit, and progress with a perfect critic finds the worst mistake in 36% and 31% of lost hands.
The Azure trial was cancelled at 17:36 CET on 2026-12-17 (Daniel: "Cancel it"). There is no GPU app any more. Azure deletes everything in it after 30 days. The SEAL redo of the texting model is finished (`seal-a100-1` and `seal-a100-2`): no gain. Results are in the private repo `daniel-llm` (`docs/redo-plan.md`). Daytona holds 0 sandboxes of ours.
Poker is closed for now. Registered result: the gate stopped plan A (`referee.py --gate` exit 1).
Exploratory stage `learn`: own-hindsight learner `sd` shows no learning; the perfect-teacher control `teach` learns (swap test +0.82 [+0.25, +1.38], 6 seeds).
Harbor, four jobs in the night, all exit 0, copies under `results/harbor/` (git-ignored), tables under `results-tables/harbor-*.md`:
- `smoke-1` (terminus-2, 20 fixed TBLite tasks): OpenThinkerAgent-32B passed 10 of 18 measured, OpenThinkerAgent-8B-RL 5 of 14. 14.2 and 9.2 minutes per task.
- `forks-1` (32B, replay agent, 99 runs): replays restore the recorded state 56 of 56. `sign-vector-game`: 2/8 from step 0, 3/8 from step 5, 7/7 from step 11. Lesson test on one task: 1/8 without, 2/8 with.
- `probe-2`: no live VM fork on this Daytona account (no `linux-vm` runners in eu; VM snapshot not available in eu or us). The cold copy of a container sandbox works: snapshot 12 s, restore 2 to 4 s.
- `forks-2` (8B, one task, 19 runs): 3/6, 5/6, 6/6 from steps 0, 5, 10. Replays the same state 12 of 12. No lesson test: the recorded run passed.
Reading: the restore works; pass-rate curves exist for 2 of 5 task and model pairs; there is no failed run with a decisive step and no lesson effect, so experiment D has no training data yet.

## Harbor code
- `harbor_stage.py` (smoke stage), `forks_stage.py`, `replay_agent.py`, `fork_probe.py`, `chain.py`, `harbor_tables.py`. Templates: `job.harbor-smoke.json`, `job.forks.json`. `job.json` now holds `seal-a100-2`: a new start runs it again from zero.
- How they are built and the night's settings: the five newest entries of `docs/DECISIONS.md`.
- Sandboxes: Daytona tier 1 (10 vCPU, 10 GiB, 30 GiB at once; restricted egress). Env var: `DAYTONA_API_KEY` from the secret `daytona-api-key`.
- The replay agent is not terminus-2. Its pass rates do not compare with `smoke-1` or with model cards.

## What exists
- `docs/process-review.md`, `docs/research/`: phase 1, and `2026-12-16-replay-from-a-middle-step.md` (prior work on replay, the design of D and E, the night's numbers and sample sizes).
- `docs/design.md`: the poker pre-registration with amendment 1. `referee.py`: frozen, SHA-256 in `docs/DECISIONS.md`. `phase2_tables.py`: the second code path.
- `results/phase2/stage01` and `explore01` (git-ignored) and their tables in `results-tables/`.

## Next (2026-12-28: the paper is stopped, Harbor and Terminal-Bench are the focus)
1. The texting post is live on danielpuri.com.
2. Poker write-up: optional and not decided, because the credit paper is stopped. Ask Daniel about scope and structure first. Use only the claims that the audit of 2026-12-16 leaves standing (`docs/research/2026-12-16-paper-audit.md`): the gain rewards a collapse for a weak model; an action-only, ungated hindsight target gave no learning; the update rule learns from a scripted teacher.
3. Harbor and Terminal-Bench (`docs/LEDGER.md`, 2026-12-28). How research teams do it: train on a task pool that is not the benchmark, first SFT on a teacher's runs, then RL with an outcome-only estimator (RLOO in SkyRL), Daytona sandboxes, Terminal-Bench 2.0 as the test. Harbor runs and grades; a separate trainer updates the weights. No run of Branching Policy Optimization itself (see DECISIONS).
   Nothing is being built (Daniel, 2026-12-28: no build plans unless he asks). Candidate portfolio project, not confirmed: train a small terminal agent end to end on our own task pool with a cheat check (`docs/LEDGER.md`, second entry of 2026-12-28). The hindsight test is dropped.
4. Azure: cancelled. The invoice of 2027-01-09 should be 0 EUR (the portal shows amount due 0.00 and 147.18 EUR before credits). Check it once.
Facts for later: Daytona tier 1 is a pool of 10 vCPU, 10 GiB and 30 GiB; E2B Hobby allows 10 sandboxes at once; the Azure trial has no quota for frontier models.

## How a stage runs
The app fetches the main branch as a tarball and runs `run_on_gpu.sh`, which runs `chain.py`: the job of `job.json` first.
Then it runs every job with a new `"id"` that appears in `job.json` on main (checked every 2 minutes), until `"chain_deadline_utc"`.
A start of the app runs the `job.json` of main from zero: change `job.json` before any new start, or the last job runs again.
The app bills until it is stopped. A stop destroys the results: copy first.

## Caps
- GPU: only Kaggle's free hours (30 per week). No Azure, no AWS without Daniel's OK.
- Daytona: 1.07 USD spent, 98.91 USD free credit left.
- Never upgrade the Azure trial or the Daytona tier. No card on either.

## Rules that hold
- The main session does every Azure portal action. Agents never open the portal.
- Nothing from a benchmark goes into git: no task text, prompts, replies or trajectories. Only script-computed tables.
- No outward action without Daniel. Drafts go to `docs/HELD.md`.

## Known broken or unverified
- Not tried: our own VM snapshot in region us, and Daytona's route that lists the sandbox classes an organization can use.
- The lesson test ran on one task with 8 runs per arm. It can show nothing smaller than a lift of about 0.6.
- Costs for 14B models are scaled from 4B timings, not measured.
