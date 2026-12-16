# Audit of the poker and fork work against the papers

Date: 2026-12-16.
Daniel asked whether the experiments were built from the full papers.
They were not: the research note of 2026-12-15 had read only parts of ASCENT and of the benchmark paper, and only the abstract numbers of arXiv 2611.19700.
For this audit a reader read each paper in full with its appendices, then our design, code and tables.

## Benchmark use (Continual Learning Bench, arXiv 2606.05661)

Verdict: a different procedure on the same environment code.

| Item | Paper | Ours |
|---|---|---|
| Schedule | 120 hands in 5 stages, three opponent types with switches | 200 hands, one opponent, hands 101 to 200 counted |
| Runs | 5 rollouts on the same deals, reordered | 12 seeds (`sd`), 6 (`teach`), new deals, paired |
| Gain | stateful minus the same system stateless | minus the best of 4 fixed policies, plus a swap test |
| Action | free JSON, any bet size | a menu of four letters |
| Models | frontier models; small models are outside its scope | Qwen3-4B |
| Systems | text memory systems; no weight updates | LoRA |
| Poker result | best gain +0.49 +- 0.24 big blinds per hand; 5 of 12 negative | `sd` minus `none`: +0.01 and -0.76 |

The paper's protocol has no fixed-policy control and no check of the action mix.
A collapsed policy scores a gain when stateless play is worse than check or call.
That holds for our 4B model against fit-or-fold (`none` -0.16, check or call +0.17).
The frontier models' stateless play scored +0.30 to +2.64 big blinds per hand (the reader's derivation from the paper's tables), so for them a collapse would probably not score.
So the claim "the benchmark's gain rewards collapse" is true for a weak model and not shown for the models the paper tested.

## Learner (ASCENT, arXiv 2610.05303, and arXiv 2611.19700)

Verdict: a different procedure from both papers.

| Item | ASCENT | 2611.19700 | Ours |
|---|---|---|---|
| Hindsight | the model's own trajectory that passed the verifier | a successful sibling attempt of 16 | the end-of-hand text, every hand |
| What is distilled | every generated token | top-20 tokens | 2 to 4 letters, one token per decision |
| Updates | on verified successes only | 3 or 8 steps per task | after every hand |
| Result | +22 to +24 points on pass or fail tasks | self-distillation alone -1.7, GRPO +8.2 | swap test -0.23 |

Deviations, ranked:
1. Action only. ASCENT's own ablation reports that action-only hindsight fails (4B: 48.3 to 48.8 against 46.4 for the base; 9B: below the base). We ran that configuration.
2. No success gate, on a noisy outcome. One hand varies by 5 to 13 big blinds against effects under 1.
3. A weak teacher. The same model, told the true opponent, scored -0.04 [-0.25, +0.18].
4. The step size was picked after one good session outside the registration.

What we may claim:
- "The update rule works with a perfect teacher" stands (swap test +0.82 [+0.25, +1.38], 6 seeds). It is imitation of a script, which neither paper tests.
- "A 4B model learns nothing from its own hindsight" is too broad. The narrow claim: an action-only, ungated hindsight target from a 4B model gave no learning of the opponent.

A faithful redo needs reasoning tokens in the distilled target, a pre-registered success gate, no replay and the default schedule: 26 to 46 A100 hours (the reader's estimate). That does not fit the credit.
What fits: a forward-only probe of the teacher on the recorded decisions, about 0.5 A100 hours, with one number: how often the teacher's top letter matches the script's letter.
The reader puts the chance that a faithful redo passes below 15%.

## Fork and replay tests (arXiv 2607.14171 and 2609.34988)

Verdict: a measurement, not a reproduction.
Branching Policy Optimization uses 4 continuations at 4 branch points picked by step entropy, 3 seeds of full training (3,000 to 5,000 steps, 128 prompts, 8 A100).
EvoCUE compares one parent and one edited continuation per checkpoint on 8 tasks per edit.
Ours supports one statement: re-running the recorded commands restores the file state (68 of 68).
It does not support a decisive step (both rising curves come from recorded runs that passed) or a lesson effect (1 of 8 against 2 of 8).
