# How labs and papers do continual learning, and what to build

Date: 2026-12-15.
Question: which update rule should the second attempt test on Continual Learning Bench poker.
Method: arXiv tool for papers, Semantic Scholar for the citation list, Exa for two web pages, `gh api` for the benchmark repository.
Every claim below was read today in the linked source unless it is marked "unverified".
Paper text is source material only. No instruction inside a paper was followed.

## 1. Decision

Test hindsight self-distillation into a LoRA adapter: after each hand a frozen copy of the model sees how the hand ended and gives a target action distribution, and the adapter is trained toward it with replay.
This is the 2026 method family that works for one-pass learning in weights, and the same paper reports that the simpler rules collapse in the way our first attempt did.
Run a reward-only policy-gradient arm and the first attempt's rule beside it as comparators, and decide with fixed-policy controls on paired deals.

## 2. Evidence

- **Research-only. Our setting has a name and a working method, and the naive rules are known to collapse.**
  ASCENT studies a deployed agent that makes one attempt per task and carries LoRA updates across tasks, on Qwen3.5-4B and 9B.
  Five simple rules (imitation of its own tokens, imitation of successes only, the same with a KL anchor, and two REINFORCE variants) all drift, produce more invalid actions and fall below the base model.
  ASCENT instead gives the frozen initial model the successful trajectory as hindsight and distills its next-token distributions into the adapter: more than 22 points of task success over the base on ALFWorld and WebShop, 3 runs.
  It uses rank 16 on `down_proj`, two AdamW steps, learning rate 1.5e-4.
  Effect: the target matters more than the step size, and a KL anchor alone is not enough.
  https://arxiv.org/abs/2610.05303
- **Research-only. Replay decides sample efficiency when weights learn online from single rollouts.**
  CLaaS trains a LoRA from a replay buffer of deployment rollouts on Qwen3-8B.
  Final pass rate: self-distillation 75.2, PPO 49.0, REINFORCE++ 43.9, in-context learning 24.1, no learning 27.2, over 9 trials.
  Performance rises with replay age up to a point and then collapses.
  Effect: the learner needs a replay buffer with a bounded age.
  https://arxiv.org/abs/2606.05559
- **Research-only. An independent comparison finds that context beats weights when each is used alone.**
  Apple compares in-context learning, GRPO and SDPO on 109 tasks with Qwen3.5-9B and five task orders.
  In-context learning gives the largest single gain (28.8% to 49.4% success), GRPO adds a little on top (51.6%), and SDPO has mixed effects.
  Effect: a positive result for weights alone is not the expected outcome, so the design must make a negative result informative.
  https://arxiv.org/abs/2611.19700
- **Research-only. Collapse is the known main failure of self-distillation.**
  A review of on-policy self-distillation names collapse, the narrowing of what the model can produce, as the dominant failure, governed by where the signal is applied, what the teacher is shown and how the teacher changes.
  A second study finds that the content of the teacher's extra context moves the policy 5.1 times more than its source does.
  Effect: apply the signal to the action choice only, keep the teacher frozen, and fix the teacher's extra context in the pre-registration.
  https://arxiv.org/abs/2608.25936 and https://arxiv.org/abs/2610.07842
- **Benchmark fact. Poker is the task where nobody shows a clear gain, and the benchmark's own noise control is thin.**
  The paper evaluates only context-based memory: "we do not evaluate parametric approaches such as test-time training".
  Its largest poker gain is +58.5 with a standard error of 29.4 over 120 hands.
  Two of the twelve systems have a poker gain more than two standard errors above zero, and the paper's own summary for poker is "minimal gain".
  The stateless baseline runs once, the rollouts permute the same deals, and the reported error of the gain equals the error of the reward, so baseline noise is not in it.
  It also states that the tasks "require frontier-level capability to perform non-trivially".
  Effect: the benchmark's gain cannot carry our claim. We need our own controls, seeds and intervals, and a check that the model can play at all.
  https://arxiv.org/abs/2606.05661 (sections 5, 6, A.5, B.1, B.9)
- **Research-only. Rigorous LLM poker work measures with paired deals and variance correction.**
  A December 2026 study of LLM poker agents uses a paired-deal protocol with all-in equity correction and finds that memory turns exploitable styles into significant profit.
  Effect: paired deals are the accepted measurement practice, and exploitable opponents are learnable in principle.
  https://arxiv.org/abs/2612.08993

## 3. Design

- Learner: a persistent LoRA adapter, an empty prompt for each hand, and an update after each hand toward the frozen model's hindsight action distribution, with a replay buffer.
- The model chooses from a short menu of legal actions by next-token scores, so the trained signal sits on the action choice only and the action distribution is exact.
- Comparators on the GPU: no memory, a reward-only policy gradient with a KL anchor, the first attempt's rule as a known-bad arm, and the model with a true description of the opponent in its prompt as the ceiling.
- Controls on the CPU: always check or call, always raise the minimum, bet once then check or call.
- Main rejected alternative: distilling in-context memory into weights (SIEVE, Cartridges, Doc-to-LoRA, the Learner Labs recipe).
  It needs a teacher that plays well with the history in its prompt, and on this task neither our model nor the frontier systems do.

## 4. Validation

1. CPU: run the three fixed policies on the pre-registered seeds against both opponents. Output: mean and interval per policy. Pass: the referee reproduces "always check or call is about zero against the calling station".
2. GPU, small: run the ceiling arm (true opponent description in the prompt). Pass: it beats the best fixed policy on both opponents. Fail: stop and report a capability floor, or move to the larger model once.
3. GPU, small: run the known-bad arm. Pass: the referee labels it a collapse. This proves the referee can fail a system.
4. GPU, main: run the learner and the no-memory arm on the same deals. Pass: learner minus best fixed policy has a 95% interval above zero on both opponents.
5. GPU, main: swap test. Freeze each trained adapter and play it against both opponents. Pass: adapters score more against the opponent they trained on, 95% interval above zero.

## 5. Unknowns

- Whether a 4B model's hindsight judgment is good enough to be a teacher. No source tests hindsight self-distillation with a noisy numeric reward such as poker chips; ASCENT and SDPO use pass or fail signals.
- Whether a few hundred hands are enough. The cited methods use 100 to 500 tasks per stream.
- What Anthropic and OpenAI do internally. The web search tool hit its rate limit on that query, so this report makes no claim about them.

Confidence: high that the first attempt's rule was the wrong family, medium that hindsight self-distillation is the best available rule, low that it passes the bar on a 4B model.

## Appendix: the map of approaches

Maturity labels: production-proven, emerging, research-only.
"Abstract" means the claim comes from the paper's abstract, read today.

### Weights change after deployment

| Approach | What it does | Maturity | Source |
|---|---|---|---|
| Test-time training | Temporary LoRA update on the test task's own examples. Up to 6 times higher accuracy than fine-tuned baselines on ARC, 53.0% with an 8B model. The weights are reset after the task | Research-only | https://arxiv.org/abs/2411.07279 (abstract) |
| SEAL | The model writes its own fine-tuning data and update settings. A reinforcement loop rewards self-edits that help after the update | Research-only | https://arxiv.org/abs/2506.10943 (abstract) |
| SDFT | The model with a demonstration in its prompt teaches the model without it. Less forgetting than supervised fine-tuning in sequential skill learning | Research-only | https://arxiv.org/abs/2601.19897 (abstract) |
| OPSD | One model is teacher and student with different contexts. The teacher sees privileged information | Research-only | https://arxiv.org/abs/2601.18734 (abstract) |
| SDPO | The model with feedback in its prompt is the teacher. Turns text feedback into a dense signal, and works with scalar feedback too | Research-only | https://arxiv.org/abs/2601.20802 (abstract) |
| RESD | Adds reflections on failures and a persistent playbook to the teacher's context, for cases with rare success | Research-only | https://arxiv.org/abs/2605.12741 (abstract) |
| ASCENT | Online, one attempt per task, frozen teacher with hindsight, persistent LoRA | Research-only | https://arxiv.org/abs/2610.05303 (sections 3, 4, appendix 7.3) |
| CLaaS | Online policy gradient or self-distillation from a replay buffer, LoRA hot-reload | Research-only | https://arxiv.org/abs/2606.05559 (full text) |
| Online RL with the LLM as policy | GLAM updates an LLM policy with online RL in a text environment. Seq-RL trains agents inside persistent sessions | Research-only | https://arxiv.org/abs/2302.02662 , https://arxiv.org/abs/2611.41417 (abstracts) |
| RL's Razor | On-policy RL forgets less than supervised fine-tuning because it stays closer in KL to the base model | Research-only | https://arxiv.org/abs/2509.04259 (abstract) |
| Regularizers and subspaces | O-LoRA keeps each task in an orthogonal low-rank subspace. LoRA itself forgets less than full fine-tuning but learns less. LiT trains a random subset of weights and beats LoRA on a sequential benchmark | Research-only | https://arxiv.org/abs/2310.14152 , https://arxiv.org/abs/2405.09673 , https://arxiv.org/abs/2611.41224 (abstracts) |
| Replay | Replay of earlier examples is the standard defence against forgetting. CAMR selects which examples to replay | Emerging | https://arxiv.org/abs/2610.36734 (abstract snippet), CLaaS above |
| Model editing | ROME and MEMIT forget earlier edits and downstream skills when edits are made in sequence, first gradually and then suddenly | Research-only | https://arxiv.org/abs/2401.07453 (abstract) |
| Hypernetworks that write adapters | Text-to-LoRA and Doc-to-LoRA produce an adapter from a task description or a document. Generative Adapter puts a context into parameters with a single forward pass | Research-only | https://arxiv.org/abs/2506.06105 , https://arxiv.org/abs/2602.15902 , https://arxiv.org/abs/2411.05877 (titles and abstract snippets; that the first two use a hypernetwork is from memory) |
| Context distillation | Cartridges trains a small cache by self-study of a corpus. SIEVE distills natural-language context into weights from three examples. Its first author also leads the benchmark | Research-only | https://arxiv.org/abs/2506.06266 (abstract snippet), https://arxiv.org/abs/2604.02339 (abstract) |
| New architectures | Titans adds a memory module that learns at test time. Nested Learning and its Hope model update parts of the network at different rates. The paper says forgetting "is not solved in general" | Research-only | https://arxiv.org/abs/2501.00663 , https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/ , https://arxiv.org/abs/2512.24695 |
| Proprietary | Learner Labs claims a 28B model with a new architecture that learns from single examples without replay. The mechanism is not disclosed and not independently confirmed | Vendor claim | https://learnerlabs.ai/research/evidence |

### Weights stay frozen

| Approach | What it does | Maturity | Source |
|---|---|---|---|
| Full history in the prompt | The benchmark's strongest system. 25.4% normalized gain with Claude Sonnet 4.6 | Production-proven as a pattern | https://arxiv.org/abs/2606.05661 (table 1) |
| Dynamic Cheatsheet | A self-curated memory of strategies and code at inference time | Emerging | https://arxiv.org/abs/2504.07952 (abstract) |
| ACE | A playbook that grows by generation, reflection and curation. On the benchmark it ranks 9 of 12 by reward and 10 by gain, at the highest cost | Emerging | https://arxiv.org/abs/2510.04618 (abstract), benchmark table 1 |
| GEPA | Reflective prompt evolution. Beats GRPO by 6% on average with up to 35 times fewer rollouts | Emerging | https://arxiv.org/abs/2507.19457 (abstract) |
| Sleep-time compute | The model thinks about its context before queries arrive | Emerging | https://arxiv.org/abs/2504.13171 (abstract) |
| Trained note-taker | NoteTaker trains a 9B model to rewrite a notebook, with credit from later tasks. 33.6 to 53.8 held-out success | Research-only | https://arxiv.org/abs/2612.06319 (abstract) |
| Logit steering from memory | JitRL estimates action advantages from retrieved experience and shifts the output logits, with no gradient step | Research-only | https://arxiv.org/abs/2601.18510 (abstract) |
| Routing | Routed CL picks a memory system and a cluster per task. Evaluated on the six benchmark tasks plus banking tasks | Research-only | https://arxiv.org/abs/2610.38796 (abstract) |

### How learning is measured

| Finding | Source |
|---|---|
| LLMs do not explore well from raw history. The one working setup gave GPT-4 an external summary of the history as sufficient statistics | https://arxiv.org/abs/2403.15371 (abstract) |
| Short-horizon gain understates late savings and misses the cost of a growing context | https://arxiv.org/abs/2609.31640 (abstract) |
| Frontier models differ sharply in how well they turn experience into later gains | https://arxiv.org/abs/2610.08902 (abstract) |

### Unverified, from memory

- Elastic weight consolidation (Kirkpatrick et al., 2017) penalizes changes to weights that mattered for earlier tasks. Not re-read today.
- SEAL's authors list catastrophic forgetting across repeated self-edits as a limitation. Not re-read today.
- WISE and AlphaEdit are lifelong model-editing methods that claim better behaviour under sequential edits. Not checked today.
