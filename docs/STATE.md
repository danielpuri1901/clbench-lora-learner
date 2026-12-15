# State

Read this first in every session. Rewrite it, do not append. Keep it under 60 lines.

## Goal
Decide whether a small open model can learn across episodes on Continual Learning Bench by updating its weights, with play that depends on the opponent.

## Where we are (2026-12-15)
Phase 1 is done. Daniel approved `docs/design.md` on 2026-12-15 ("Yes, start it", typed to the main session). Phase 2 is in progress.
Two starts of stage `controls+gate` failed fast, about 0.4 EUR each, and no model session has run yet. App stopped.
Start 1: the model server's self-test was wrong (fixed). Start 2: two sessions shared one run folder because the benchmark names runs by the microsecond (fixed: own folder per session, every trace checked).
The fixed-policy sessions and `referee.py --controls` passed in start 1 and agree with `results-tables/headroom.md`.
The model runs in float32 with TF32 products since a probe measured bf16 letter scores up to 0.60 nats off (`docs/DECISIONS.md`). The self-test passed in float32 on the GPU.
The main session does every Azure portal action (credit check, Start, Stop, second app) when the agent asks. The agent never opens the portal.
Next launch: app `memory-arms`, `job.json` stage `controls+gate`.

## Phase 1 results
- `docs/process-review.md`: the first attempt's update predicted the environment's text and had no reward term. The LoRA arm became the fixed policy "always check or call". All runs replayed the same 30 deals. The no-memory loss against the calling station was card luck.
- `docs/research/`: recommend hindsight self-distillation into a LoRA adapter with replay (ASCENT 2610.05303, CLaaS 2606.05559). Prior work on the benchmark: Learner Labs (weights, closed model, no poker) and `sr-networks/clbench-verifiers` (GRPO before the run for notepad use on poker, gain not separable from zero).
- `docs/design.md`: the pre-registration. `referee.py`: frozen, current SHA-256 in the newest entry of `docs/DECISIONS.md`, self-check passes.
- Amendment 1 (2026-12-15, before any GPU run): `headroom.py` showed the first pass rule could not be met against fit or fold (best fixed policy +0.48, best play found +0.70). The rule now compares with one fixed policy for both opponents. See `docs/DECISIONS.md`.

## The test in one paragraph
Qwen3-4B, float32, picks from a menu of actions by next-token scores. Arm `sd` trains a LoRA adapter after each hand toward the frozen model's hindsight choice.
Number: `sd` minus the best single non-learning policy (`cc`, `minraise`, `betonce`, `none`), mean over both opponents, big blinds per hand, hands 101 to 200, 20 seeds, 95% interval.
PASS: that interval above zero, the swap test above zero, and `sd` not clearly worse than `none` against either opponent.

## Next (phase 2)
1. Start `memory-arms` with stage `controls+gate`: fixed policies, `referee.py --controls`, then `none`, `oracle`, `oracle_other`, then `referee.py --gate`.
2. Copy: `python3 -I fetch_results.py <app url> results/phase2/stage01`. Then stop the app. Run the referee on the copy.
3. On go: `job.json` stage `dev`, start, copy, stop, `referee.py results/phase2 --dev`, put the chosen configs in `job.json`.
4. Stage `test` (it includes the swap test), copy, stop, `python3 -I referee.py results/phase2`. Tables, `WRITEUP.md`.
On stop at the gate: plan B once, then the "capability floor" write-up. The rules are in `docs/design.md`.

## How a stage runs
The app fetches the main branch as a tarball and runs `run_on_gpu.sh`, which runs `run_stage.py` with `job.json`.
STATUS first line: `start app=... stage=...`. Last line: `all sessions finished: N done, M failed`, then a file `DONE` or `FAILED`.
A line that starts with `FAILED:` means the run stopped early. The app bills until it is stopped. A stop destroys the results: copy first.

## Caps
- Phase 2 wall clock: 30 hours from 2026-12-15 12:55 CET.
- Money: Azure trial credit about 146 EUR on 2026-12-15. Floor 20 EUR. Plan A estimate 92 EUR, plan B 107 EUR. The main session reads the credit before each start.

## Azure state
Resource group `rg-danielpuri1901-4976`, Sweden Central. Environment `managedEnvironment-rgdanielpuri190-885e` with an A100 profile; quota 2 A100 and 2 T4.
App `memory-arms` is stopped (as last reported by the main session). App `gpu-quota-check` is a hello-world with no GPU.

## Known broken or unverified
- The model server and the model arms are tested with a fake server only. The fixed-policy arms, the schedules and the skipped baseline work in the real benchmark.
- `CONTAINER_APP_NAME` is assumed to be set by Azure. If it is not, the app takes the name `memory-arms`.
- The plan B model id (`Qwen/Qwen3-14B`) is from memory. Confirm it at launch.
- The speed numbers in the design are estimates made for bf16 and are probably too low. The gate stage measures them (one timed `sd` session, seed 999). Updates run one decision per pass; batching them is the first speed-up to try.
