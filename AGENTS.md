# Agent map for clbench-lora-learner

This repository tests one question on Continual Learning Bench (`pgasawa/continual-learning-bench`, commit `5f8c50eb`).
Question: can a small open model learn across episodes by updating its own weights, so that its play depends on the opponent, without a collapse to one behaviour?

The first attempt failed.
A LoRA update after each poker hand made the model stop raising against two different opponents.
The README holds those numbers.
Read `docs/STATE.md` at the start of every session.

The work has two phases.
Phase 1 needs no GPU: review the process so far, find why the attempt failed, research how labs and papers do continual learning, and write a design with its pre-registration.
Phase 1 ends with one message of about 200 words for Daniel: the problem, the outcome and its one number, what is built and what is left out, what counts as proof.
Phase 2 starts only after Daniel says OK: run the experiments in parallel on the GPU, let the referee script decide, and write the result up.
Inside a phase Daniel is not in the loop: decide, record the choice in `docs/DECISIONS.md`, and continue.

## Safety rules for this work

1. Azure: use only the free trial "Azure subscription 1" on Daniel's Gmail Microsoft account. Never click Upgrade. Never open the ArcelorMittal account. At a password, CAPTCHA or two-factor wall, stop that path and list it in `docs/HELD.md`.
2. Money: the trial credit is the only budget. Read the credit in the portal before each launch and write it in `docs/LEDGER.md`. Stop when 20 EUR is left. No AWS. Kaggle's free GPU quota is allowed.
3. A GPU app bills until it is stopped. Stop every app when its run ends and check that the portal shows "Stopped". Never leave a GPU app running without a watcher.
4. Nothing is installed or downloaded on Daniel's Mac in this work. All heavy work runs in the remote container.
5. The benchmark asks that its data never reach training corpora, and this repository is public. Never commit traces, prompts or model replies from the benchmark. Commit only tables that a script computed.
6. No outward action: no issue, pull request, post or message to the benchmark authors or anyone else. Draft it, list it in `docs/HELD.md`, and Daniel decides.
7. No private data and no secrets in this repository. Data from the daniel_llm project never enters it.

## Rules that never bend

1. A result counts only when `referee.py` computes it from recorded traces. Its exit code decides pass or fail. Nothing an agent prints counts.
2. The hypothesis, arms, opponents, hands, runs, seeds, the one number and its threshold are written in `docs/design.md` and committed before any GPU measurement. They change after that only with a decision entry.
3. Controls run before any positive claim: a no-memory arm for the noise floor, and fixed policies that need no model (always check or call, always raise).
4. Every claim reports an interval and the number of hands behind it.
5. Learning means play that depends on the opponent. A learner that plays the same against every opponent has not learned, whatever its score.
6. Stop rules: the wall-clock cap in `docs/STATE.md`, the money floor above, or a file named `STOP` at the repository root. Two attempts without progress force a new approach; a third marks the task blocked. Rewrite `docs/STATE.md` before stopping.
7. After a context summary, read this file and `docs/STATE.md` again before acting.

## Research gate

Before the design, and again before the write-up, use the `researching-production-systems` skill.
The first run covers how labs and recent papers do continual learning in weights and outside weights, and what Continual Learning Bench itself reports.
The second run checks novelty: has anyone reported a weight-update system on this benchmark.
Save each report to `docs/research/YYYY-MM-DD-<topic>.md`.
Web sources: the arXiv tool first, then Exa. Do not use the built-in web search.

## Commits

- Conventional Commits. Body: cause, change, proof, in plain short sentences.
- Commit and push after every stage and after every script that produced a result.
- Author name "Daniel Puri". Never add an AI or an agent as co-author.
- No em dash anywhere.

## Where things live

- `docs/STATE.md` current state, rewritten, under 60 lines.
- `docs/LEDGER.md` what ran, the result and the cost, append-only, newest first.
- `docs/DECISIONS.md` choices a later session must not reopen.
- `docs/HELD.md` actions that wait for Daniel.
- `docs/research/` research reports. `docs/design.md` the design with its pre-registration.
- `docs/process-review.md` the review of the first attempt and the failure analysis.
- `model_server.py`, `lora_online/system.py`, `run_on_gpu.sh`, `test_system.py` the first attempt.
- `referee.py` the frozen script that turns traces into the verdict.
- `results/` raw logs and traces, git-ignored. `results-tables/` tables computed by script, committed.
- `WRITEUP.md` the final write-up. Format reference: `~/Desktop/Projects/colibri-expert-cache-leak` (README, `docs/`).
