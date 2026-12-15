# State

Read this first in every session. Rewrite it, do not append. Keep it under 60 lines.

## Goal
Decide whether a small open model can learn across episodes on Continual Learning Bench by updating its weights, with play that depends on the opponent.

## Where we are (2026-12-15)
Phase 1 is done. Daniel approved `docs/design.md` on 2026-12-15 ("Yes, start it"). Phase 2 is in progress.
The agent builds the stage 0 and stage 1 code; it is not committed yet. No GPU app has started.
The main session does every Azure portal action (credit check, Start, Stop, second app) when the agent asks. The agent never opens the portal.

## Phase 1 results
- `docs/process-review.md`: the first attempt's update predicted the environment's text and had no reward term. The LoRA arm became the fixed policy "always check or call". All runs replayed the same 30 deals. The no-memory loss against the calling station was card luck.
- `docs/research/`: recommend hindsight self-distillation into a LoRA adapter with replay (ASCENT 2610.05303, CLaaS 2606.05559). One weight-update submission exists on the benchmark (Learner Labs, closed model, no poker).
- `docs/design.md`: the pre-registration. `referee.py`: frozen, SHA-256 in `docs/DECISIONS.md`, self-check passes.

## The test in one paragraph
Qwen3-4B, bf16, picks from a menu of actions by next-token scores. Arm `sd` trains a LoRA adapter after each hand toward the frozen model's hindsight choice.
Number: `sd` minus the best non-learning policy (`cc`, `minraise`, `betonce`, `none`), big blinds per hand, hands 101 to 200, 20 seeds, 95% interval.
PASS: interval above zero against `calling_station` and `fit_or_fold`, and the swap test above zero.

## Next (phase 2, after the OK)
1. Stage 0, CPU: build the systems, run the fixed policies, `referee.py --controls`.
2. Stage 1, GPU: `none` and `oracle`, `referee.py --gate`. Stop rule and plan B are in the design.
3. Stages 2 to 4: dev, test, swap test. Stage 5: `referee.py results/phase2`, tables, `WRITEUP.md`.

## Caps
- Phase 1 wall clock: 4 hours, used about 1. Phase 2 wall clock: 30 hours.
- Money: Azure trial credit about 146 EUR on 2026-12-15. Floor 20 EUR. Plan A estimate 89 EUR, plan B 107 EUR. Read the credit in the portal before each stage.

## Azure state
Resource group `rg-danielpuri1901-4976`, Sweden Central. Environment `managedEnvironment-rgdanielpuri190-885e` with an A100 profile; quota 2 A100 and 2 T4.
App `memory-arms` is stopped. It fetches this repository's main branch as a tarball and runs `run_on_gpu.sh`.
App `gpu-quota-check` is a hello-world with no GPU.
Phase 1 did not open Azure.

## Known broken or unverified
- The benchmark aborts a whole run when one model call fails.
- The plan B model id (`Qwen/Qwen3-14B`) is from memory. Confirm it at launch.
- The speed numbers in the design are estimates. Stage 1 measures them.
- `model_server.py`, `lora_online/system.py` and `run_on_gpu.sh` are still the first attempt's code.
