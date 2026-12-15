# Decisions

Choices a later session must not reopen. Newest first.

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
