# State

Read this first in every session. Rewrite it, do not append. Keep it under 60 lines.

## Goal
Decide whether a small open model can learn across episodes on Continual Learning Bench by updating its weights, with play that depends on the opponent.

## Result so far (first attempt, 2026-12-14 and 2026-12-15)
Qwen3-4B, 4-bit, LoRA r=16, 3 AdamW steps at 1e-4 after each hand, loss on the environment's text only, empty prompt for each hand.
Big blinds per 30 hands, 3 runs per arm, Azure A100:
- calling station: none -69, prompt memory -115, LoRA -1.
- fit or fold: none -54, LoRA +4. Best possible +45.
- LoRA runs stop raising after 2 to 8 updates against both opponents. Verdict: one fixed behaviour, not learning.
The benchmark's gain metric leans on one 30-hand baseline per arm; the same no-memory procedure gave -45.5, -0.5, -12.5, -41.0 and -57.5.

## Why it failed (docs/process-review.md, 2026-12-15)
- The update predicts the environment's text. It has no reward term and no anchor. The LoRA arm became the fixed policy "always check or call".
- All runs replay the same 30 deals of seed 42. "3 runs" is one sample. No interval was reported.
- The no-memory loss against the calling station is card luck on those deals. Against fit or fold the model never gives up a bluff.
- "+45 is the best possible" is wrong. It is a fixed reference for the regret curve.

## In progress
Phase 1, started 2026-12-15 11:42 CET. Done: process review. Open: research, design, referee.

## Next
1. `docs/research/`, `docs/design.md`, `referee.py`.
2. The 200-word message for Daniel. Wait for his OK.
3. Phase 2: GPU runs, referee, `WRITEUP.md`.

## Caps
- Phase 1 wall clock: 4 hours. Phase 2 wall clock: 30 hours.
- Money: Azure trial credit about 146 EUR on 2026-12-15 (153.27 EUR before a run of about 1.6 A100 hours). One A100 cost about 4.4 EUR per hour so far. Floor 20 EUR.

## Azure state
Resource group `rg-danielpuri1901-4976`, Sweden Central. Environment `managedEnvironment-rgdanielpuri190-885e` with an A100 profile; quota 2 A100 and 2 T4.
App `memory-arms` is stopped. It fetches this repository's main branch as a tarball and runs `run_on_gpu.sh 30 3`. Results are served at its URL under `/STATUS`.
App `gpu-quota-check` is a hello-world with no GPU.

## Known broken
- The benchmark aborts a whole run when one model call fails.
- The README still holds the first attempt's verdicts. `docs/process-review.md` lists the ones that do not hold.
