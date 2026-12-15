# Decisions

Choices a later session must not reopen. Newest first.

## [2026-12-15] The model server picks its precision at start by a fixed rule (harness decision, before the gate data)
The first paid start stopped in the model server's self-test with "an update does not move the policy" and no numbers.
Two faults of the test itself are certain. It trained toward the letter C without checking which letter the base model already prefers, so a model that already prefers C fails it. It compared two neighbouring steps, so one noisy step fails it.
One open question is real: the model runs in bf16, which rounds every value to about 3 digits. Small adapter steps and small differences between letters can be lost in that rounding.
Rule, fixed before any model result exists:
1. At start the server scores two made-up prompts with the bare model in bf16 and in exact float32 (log line "probe").
2. It uses bf16 when the largest gap between the two is at most 0.05 nats and the adapter passes the self-test in bf16. Otherwise it uses float32 storage with TF32 products.
3. The self-test trains 40 steps toward the letter the model likes less. It passes when the fresh adapter is a no-op, the adapter weights are float32, the first step has a gradient and moves the weights, the trained letter rises by more than 0.05, the mean loss of the last 5 steps is more than 0.02 below that of the first 5, the base model is unchanged, and a reset restores the start. It prints every number before it decides (log line "selftest").
4. If the self-test fails in float32 too, the server stops and the stage does not run.
5. All servers of a start use the precision the first one picked. With float32 at most 3 servers run on one GPU.
Why 0.05: a policy over four letters with a gap of 0.05 nats differs by at most about 5% in any probability, which is small against the hindsight signal. This number is a judgment, not a measurement.
This changes how scores are computed only if the rule picks float32. It does not touch the registration.

## [2026-12-15] Amendment 1 to the pre-registration: one fixed policy for both opponents (before any GPU measurement)
**What was wrong.** The registered rule asked the learner to beat the best fixed policy against each opponent separately, and the gate asked the told model to be 1.1 big blinds per hand above it against each.
`headroom.py` plays simple policies against a model of the two opponents with the registered menu (`results-tables/headroom.md`).
Against fit or fold the fixed policy "bet once" already wins +0.47, and the best policy found wins +0.70.
So nobody can be 1.1 above the best fixed policy there, and a gap of 0.22 is too small to rest a test on.
The gate would have stopped every model, with the wrong label "capability floor".
**Cause.** The rule let the comparator know its opponent. "Bet once" is the exploit of fit or fold written as a script. A non-learning policy does not know whom it plays.
The planning value for the noise (14) also came from the first attempt's bet sizes, not from the menu.
**Change.**
1. The number: `sd` minus the best single non-learning policy, both as the mean over the two opponents. Interval above zero.
2. The swap test stays as it was. It is now the condition that shows learning of the opponent.
3. New: `sd` must not be clearly worse than `none` against either opponent (the 95% interval of the difference must not lie wholly below zero).
4. Gate: the interval of `oracle` minus the best single non-learning policy, mean of both opponents, is above zero.
5. New diagnostic arm at stage 1: `oracle_other`, the model told about the other opponent. Reported, does not decide.
6. Sample size section: planning values from the simulation.
**What did not change.** Hypothesis in substance, opponents, menu, learner and comparator arms, update rules, hands, seeds, counted hands, the controls, plan B.
**State of knowledge at the time.** No session had run on a GPU or in the benchmark. The simulation uses no model.
**Old rule, for the record.** PASS: interval above zero against `calling_station`, and against `fit_or_fold`, each versus that opponent's best policy of `cc`, `minraise`, `betonce`, `none`; and the swap test above zero. Gate: `oracle` minus that opponent's best policy at least 1.1 on both. Referee SHA-256 before: `c1cd3673d1b44cde1673be8c2ec2a8367feedd8e73da9d9f1ad4c6c5841eae66`.
**Referee SHA-256 after:** `9f800a196dd3dbcd5fee8377212dadecfae5fd5d65797fe5ed32e722e409b563`. `python3 -I referee.py --self-check` passes.
Known weakness of the amended rule: condition 1 can be met by generic good play (bet good hands against everybody). Only the swap test separates that from learning the opponent.
This amendment changes the rule that Daniel approved. The main session was told before the first start.

## [2026-12-15] How phase 2 is run (no change to the registration)
- One system, `lora_online`, runs all eight arms. The benchmark finds a system by its folder name, so the fixed policies are arms of the same system.
- The swap test of a training session runs right after it, on the same model server, with the adapter still in memory. Adapters are not saved. The server refuses a frozen session whose tag does not match the adapter it holds.
- The letter scores are computed in float32 from the last hidden state and the output rows of the offered letters. A bf16 logit is rounded to steps of about 0.1, which is too coarse for a policy over four letters.
- The container writes slim traces (numbers and action names, no prompt) for the referee and one archive of the full traces. Only these are copied to the Mac: the uncompressed full traces of all stages would take about 2 GB. The referee reads the same values from a slim trace as from the full one (`test_system.py` checks this).
- Stages 0 and 1 run in one start of the app (`controls+gate`): the fixed policies first, then `referee.py --controls`, then the gate sessions. A failed harness check stops the run before any model session.

## [2026-12-15] Phase 2 approval, as relayed, and who operates Azure
The main session reported that Daniel read the shape message and answered "Yes, start it".
The agent that runs phase 2 did not see his message, so it does not treat the report as his consent for billed actions.
Division of work: the main session, which holds his answer, reads the credit, presses Start and Stop, and creates a second app if one is needed.
The phase 2 agent builds, tests and pushes the code, reads the results over HTTP, runs the referee and writes the report.

## [2026-12-15] The referee is frozen
`referee.py` decides the result. SHA-256 at freeze: `c1cd3673d1b44cde1673be8c2ec2a8367feedd8e73da9d9f1ad4c6c5841eae66`.
A change to it, or to the hypothesis, arms, opponents, hands, seeds, the number or its threshold in `docs/design.md`, needs a new entry here with the reason, before the run it affects.
`python3 -I referee.py --self-check` must pass after any change.

## [2026-12-15] The learner is hindsight self-distillation
Primary arm `sd`: a frozen copy of the model sees how the hand ended and gives the target; the LoRA adapter is trained toward it with replay.
Reason: ASCENT (arXiv 2610.05303) reports that this works in the one-pass setting and that imitation, reward-gated imitation and REINFORCE collapse there. CLaaS (arXiv 2606.05559) reports that replay decides sample efficiency.
`pg` (reward-only policy gradient) is reported and does not decide. `naive` (the first attempt's rule) is the known-bad arm.
Rejected: distilling in-context memory into weights. It needs a teacher that plays well from history in its prompt, and neither our model nor the frontier systems do on poker.

## [2026-12-15] The model picks from a menu by next-token scores
No free-text replies. Reason: the training signal sits on the action only, the action distribution is exact, and a hand costs a fraction of a second, which pays for 20 seeds.
Cost of this choice: the result is about learning in weights, not about the benchmark's leaderboard.

## [2026-12-15] Poker stays the task, with two passive opponents
`calling_station` and `fit_or_fold` need opposite play, and "always check or call" scores about zero against both, so a passive collapse cannot pass.
Poker has a numeric reward per hand, runs on the CPU, and has deterministic opponents, so fixed-policy controls cost nothing.
`loose_aggressive` is exploratory only.

## [2026-12-15] The benchmark's gain is not the decision number
The gain compares with one baseline pass, and the rollouts permute the same deals.
The decision number is the learner minus the best non-learning policy, paired by seed, with an interval over seeds.

## [2026-12-15] No claim of "first weight-update system on this benchmark"
Learner Labs reported one in pull request 32 of the benchmark repository (closed model, three tasks, no poker).
The claim that is still open is in `docs/research/2026-12-15-novelty.md`.
