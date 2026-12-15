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

## In progress
Phase 1: process review, failure analysis, research, design. Started 2026-12-15.

## Next
1. `docs/process-review.md`, `docs/research/`, `docs/design.md`, `referee.py`.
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
- LoRA arm made 84 updates in the fit-or-fold run where 120 were expected. Cause not checked.
- The benchmark aborts a whole run when one model call fails.
