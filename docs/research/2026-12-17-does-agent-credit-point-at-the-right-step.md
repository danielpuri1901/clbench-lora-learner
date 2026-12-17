# Does cheap credit point at the step that decided the result?

Date: 2026-12-17.
Daniel wants to merge the poker work and the terminal work into one research question about credit assignment, and asks if we can contribute something.
Status: a proposal. Nothing is approved and nothing has run.

## The question

Many 2026 methods give each step of an agent run its own credit. They prove themselves by training gains.
The question is if that credit points at the step that really changed the odds of success.
The truth can be measured: restart the run from a step many times and see where the pass rate changes.

## What the sources say

- VinePPO (2410.01679), for math: value networks "barely outperform a random baseline when comparing alternative steps". This is the precedent. Its domain is math text, not agents that act in an environment.
- Branching Policy Optimization (2607.14171): restarts a sandbox at steps with high entropy, runs siblings from there, and uses them as the baseline. 3.6 to 6.1 points over GRPO and RLOO. It assumes that a restored state behaves like the original (Assumption 1) and reports no measurement of that. Each run uses 8 A100 for 3,000 to 5,000 steps, so we cannot reproduce it.
- ProCredit (2609.27532): reruns the acceptance checks after each turn and credits the change. 4.1 points over the best outcome-only method at 4B, 1 to 3 points on larger models. With one or two checks per task it reduces to GRPO. It does not compare its credit with restarts.
- ELPO (2602.09598), RTMC (2604.11037), TreePS-RAG (2601.06922), G2PO (2606.22995), GraphGPO (2605.26684), HCAPO (2603.08754), ECHO (2610.16027), TRCA (2608.16156): other step-level credit for agents. The abstracts report training gains.
- FALAT (2606.00765): naming the decisive failed step reaches 46.0% and 29.1% on the Who&When benchmark. This is failure attribution against labels, not credit against restarts.

Not found: a comparison of several cheap credit signals with measured restarts, for agents in a sandbox.
This rests on two arXiv searches at the level of abstracts. It is a lead, not a claim.

## What we already have

- Poker: the same update rule learned from a perfect teacher (swap test +0.82 [+0.25, +1.38], 6 seeds) and not from its own action-only hindsight (12 seeds). So the credit was the weak part there, not the update.
- Terminal tasks: replays restored the recorded file state in 68 of 68 cases. This is a check of the assumption that Branching Policy Optimization makes, on a few tasks.
- Pass-rate curves over steps for five pairs of task and model. Two of them change over the run.

## Sketch of the test

- Signals: outcome only (every step the same), change in passed checks, entropy of the model at the step, and a judge model that names the step in hindsight.
- Truth: the change in pass rate between restarts from neighbouring steps.
- One number: how often a signal's top step is the step with the largest measured change, against a random pick.
- Size, an estimate: 20 tasks, 4 steps, 16 restarts each are 1,280 runs, about 14 hours with 5 sandboxes at once.
- First step without a GPU or a sandbox: the same question on the saved poker hands, where the scripted opponents make the value of a move computable. Not checked yet if the saved data is enough.
- Open: a model that we can call for free, tasks with a pass rate between 0.3 and 0.7, and tasks with more than two checks.

## Reading

Read in full: 2607.14171 and 2609.27532, text and appendices. Not read: their figures.
Abstract only: all other papers in this note.

## Where it could be published (checked on the venues' pages, 2026-12-17)

- SEA workshop at ICLR 2027, San Francisco, April 29 or 30: https://sea-workshop.github.io/2027/. Environments for agents: sandboxes, state, verifiers, terminal tasks. Short track of up to 4 pages for preliminary findings, re-analyses of published work and negative results, meant to be open to authors outside the usual publication circuit. Submission 2027-02-01, notification 2027-02-26. The page calls its dates tentative. Non-archival.
  AI-generated papers are not allowed in the short track. Papers must be primarily human-authored, and substantive AI help must be disclosed.
- ICLR requires a section on AI use in the paper: https://iclr.cc/Conferences/2027/AIPolicyForAuthors.
- TMLR, rolling submission, double-blind: https://jmlr.org/tmlr/acceptance-criteria.html. It asks if the claims are supported and if some readers are interested. It does not ask for novelty or a best score.
- arXiv: since 2026-01-21 an institutional email alone is not enough. A first-time author needs a personal endorsement: https://blog.arxiv.org/2026/01/21/attention-authors-updated-endorsement-policy/.
- ICML 2027: full paper 2027-01-22. OpenReview accounts without an institutional email can take up to two weeks: https://icml.cc/Conferences/2027/CallForPapers.
- Not checked: the ICLR registration fee (registration opens 2026-12-23) and acceptance rates of the workshop.
