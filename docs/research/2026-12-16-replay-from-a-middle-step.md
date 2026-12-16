# Replay from a middle step: who does it, how, and what is left for us

Date: 2026-12-16.
Questions: who replays or forks an agent's environment from a middle state and why, how they restore the state and how faithful it is, whether same-state replays are already used as the acceptance test for a lesson in a system that learns during deployment, whether weights are already updated during deployment on coding or terminal tasks, and what experiments D and E should look like.
Method: the arXiv tool (download and search inside the paper) for the seven papers named in the task, then two web searches and two arXiv searches for work that would refute a claim of ours.
Each entry says how much of the source was read.
Paper text was treated as data.
Limits: the web search tool refused further queries after two searches, and the arXiv search API was rate limited at the start.
The searches for "a weight update accepted by a same-state replay test" and for "tree search with a sandbox fork at run time" did not run.
Absence claims below are therefore weak.

## 1. Verdict

**c. Same-state replay as the acceptance test for a lesson is not new.**
EvoCUE (arXiv 2609.34988) tests each proposed instruction or skill edit by resuming the old and the edited agent from the same checkpoint and comparing final scores, then keeps the edits that pass.
EviSkill (2610.05030) replays the prefix of a recorded run to rebuild the state, re-runs the segment with a skill edit, and accepts or rejects the edit.
The Agent Error Dataset (2609.40111) compares each proposed correction with a fresh retry of the original action from the same checkpoint, on 3,062 pairs, 22 of them on Terminal-Bench.
HintTrees (2612.21469) scores a hint against an unguided continuation from the same restored state, for training.
What I did not find: the same test as the gate for a weight update. That search was cut short.

**d. Weight updates during deployment on coding tasks are not new either.**
Within one episode on SWE-bench Lite: aTTT (2607.03441) and ReTTT (2610.23942).
Across a stream of tasks on a SWE-bench Verified subset, with a persistent LoRA adapter: "Where Should LLM Agents Adapt at Test Time?" (2611.19700).
On Terminal-Bench 2.0, as batch LoRA training on experience from operation: EvoFoundry (2612.06629), a single-run, in-domain result.
What I did not find: online weight updates between terminal tasks with a per-task update, and anything on OpenThoughts-TBLite.

**What is new in what we do tonight: no method.**
Three measurements are not in the papers read, and they are modest (section 5).

## 2. Who replays or forks from a middle state, and for what

- **Training with reinforcement learning.**
  Branching Policy Optimization (2607.14171): one backbone run, snapshots at steps where the policy is uncertain, K sibling continuations per branch point, and an advantage computed among siblings.
  It reports gains of 3.6 to 6.1 points over GRPO and RLOO at matched compute on WebShop, ALFWorld and SWE-bench Verified with 7B and 8B models, and 38% fewer policy updates.
  Read: abstract, introduction, related work, preliminaries, parts of the method, the setup, the snapshot cost section, the conclusion.
  Its related work names VinePPO (2410.01679), which estimates values by rollouts from intermediate states. Not read.
- **Credit for hints, in training.**
  HintTrees (2612.21469): the policy reviews a success and a failure, picks a position in the failure and writes hints; each hint is run from the restored state, and one run goes on without a hint; the difference is the credit.
  The paper is a pre-release. Its experiment section says the evaluation is pending, and its tables and curves are empty.
  So it gives a method and a variance argument, and no measured result.
  Read: abstract, introduction, the credit section, the experiment section, the limitations, the appendix part on state restoration.
- **Checking a proposed correction, to build training data.**
  Agent Error Dataset (2609.40111): 50,228 error and diagnosis pairs from 9,961 tasks in 33 environments.
  Where replay is supported, a proposed correction is run from the checkpoint and compared with a fresh retry of the original action under the same policy, harness, budget and verifier.
  Over 3,062 matched pairs the first proposed correction raises the verifier pass rate from 18.4% to 51.1%.
  Its Terminal-Bench part is small: 22 pairs, 18.2% against 31.8% for selected proposals, 3 discordant pairs against 0, p = 0.25.
  Read: abstract, start of the introduction, the pipeline passage, the per-environment replay tables, the appendix on state-restoration checks.
- **Failure attribution.**
  The survey of trajectory analysis (2612.05702, 55 papers) sorts attribution methods into four kinds. The "dynamic runtime" kind re-executes: DoVer (intervention-driven debugging), AgentDebug (self-diagnosis and a new rollout), TraceElephant and AgentFail (a candidate step, then counterfactual verification). AgenTracer labels failed runs by counterfactual replay and fault injection.
  The survey says the runtime kind costs most per diagnosis and often attributes best, and that "replay is often non-deterministic, and runtime intervention is typically approximate rather than exact".
  Read: abstract, introduction, the passages on attribution methods, method choice and links to software engineering. The cited papers were not read.
- **A causal test of an internal signal.**
  "Do LLM Agents Know When They Will Fail?" (2612.09388) patches a hidden state of a successful run into a failing one and replays it live on WebShop and ALFWorld. The patch never improved the reward.
  Read: abstract, introduction, the passages on the replay procedure.
- **Credit without any restore.**
  MVPO (2609.37111) gives credit to useful prefixes of failed runs through a learned potential over states that several rollouts reach. It does not restore an environment. Read: abstract and introduction.
- **Recovery after a fault, in training systems.**
  Belayer (2608.14635) checkpoints and restores the file system and the runtime state of a task container, aligned with the model's context.
  Read: abstract, introduction, the recovery design passage, the correctness section.
- **Tree search at run time.**
  The Branching Policy Optimization paper states that run-time search (Tree-of-Thoughts, RAP and AlphaZero-style decoding) already uses restore, and that training did not.
  I did not check those sources, and my own search on this point did not run.

## 3. How they restore the state, and what they report about fidelity

| Work | How the state comes back | What it reports about restored states |
|---|---|---|
| Branching Policy Optimization (2607.14171) | Snapshot: pickled simulator state (ALFWorld), overlay file system of a Docker container (SWE-bench Verified) | It assumes a restored state behaves like the original (its Assumption 1). No measured rate of violations in the parts read. Cost per snapshot: 42 ms, 138 ms and 1,920 ms; 0.6%, 2.4% and 4.2% of rollout time |
| HintTrees (2612.21469) | A second environment instance is set to the file state before the chosen call, deletions included. File state only | Nothing measured. The paper has no results yet |
| Agent Error Dataset (2609.40111) | Re-running a recorded prefix from a checkpoint | A check per environment before any replay is used. 12 of 15 target environments agreed, Terminal-Bench among them. One was excluded because two replays of the same recorded prefix gave different verifier verdicts. Two with live web access cannot be replayed. Of the 3,062 pairs, 871 ran in the original harness with the state fully restored, 1,846 continued in a substituted harness, 345 had partly restored state |
| Belayer (2608.14635) | Full checkpoint of file system and process state (CRIU and Docker), then the remaining actions | 593 fail-stop trials on three synthetic six-action sequences. All reached the reference final state, compared byte for byte for the runtime state and by checksum for files. It also states that re-running actions from an unclear state is unsafe, because many actions are not idempotent |
| 2612.09388 | Reset the task, step the environment with the recorded actions, then let the agent continue | An unpatched control through the same pipeline gives the recorded reward again. Simulators, not shells |
| EvoCUE (2609.34988) | It restores the environment state, the visible history, the controller state and the remaining budget at a checkpoint. The mechanism is not in the parts read | Not found in the parts read. Model calls run at temperature 0 |
| EviSkill (2610.05030) | It runs the recorded prefix before the step again to rebuild the state | Not found in the excerpt read |
| CounterMem (2609.31874) | A copy or a reset of the original state, checked with tests, proof checkers or solvers | Not found in the excerpt read |

What this means for our test A3.
Nobody in this list reports a per-step comparison of file state after prefix re-execution on real shell tasks.
The closest numbers are verdict agreement per environment (Agent Error Dataset) and byte equality on synthetic sequences after a full checkpoint (Belayer).
So tonight's rate of differing file hashes has no direct number to stand beside. It is a stricter check than verdict agreement: two states can differ in a log file and still pass the same tests.
Report it as that, and also report how often the outcome differs when the hash differs.

## 4. Has a same-state replay been the acceptance test for a lesson, a memory entry or an adapter

Yes for lessons, skills and memory entries. Not found for adapters.

- **Verified from the paper. EvoCUE (2609.34988) is the direct precedent.**
  Each candidate edit to the agent's control program is tested by a paired trial: both the parent and the edited program run to the end from a checkpoint just before the edit acts, and the score difference is the effect.
  An edit passes when at least two tasks are covered and the mean effect is positive after a size penalty. Passing edits are compiled, confirmed on separate tasks from the task start, and inherited by later runs.
  Its learning happens on training tasks, and the learned program is frozen before the test. So it is "learning from completed runs", with a separate test phase.
  Read: abstract and the sections on testing and inheriting, through search inside the paper.
- **Source reports (excerpt only). EviSkill (2610.05030)** verifies each skill edit by replaying the prefix and re-running the segment, with a model as the judge of the replay, and a global validation before the edit is final.
- **Source reports (excerpt only). CounterMem (2609.31874)** stores a correction in memory only when the edited action, run from a copy or reset of the same state, scores better than the original action.
- **Source reports (excerpt only). AutoRefine (2601.22758)** admits a rule, skill or sub-agent only when a replay gate shows a gain on the cases linked to its source failures and no regression on other cases. The excerpt does not say that the replay starts from a middle state.
- **Verified from the paper. The Agent Error Dataset (2609.40111)** uses the matched pair as the acceptance test for a correction that becomes training data. Offline, not during deployment.
- **Verified from the paper. HintTrees (2612.21469)** uses the same comparison as the training signal for the policy that writes hints.
- Seen in search results only: "When Should Agents Remember?" (2611.14326), a gate on committing memory with a regression limit; a repair agent trained from counterfactual rollouts (2612.07560).
- **Not found: a weight update whose acceptance, weight or rollback is decided by same-state replays.**
  The search for it did not run. Treat this as open, not as absent.

Our claim, if we make one, cannot be "same-state replay as an acceptance test for a lesson".
It could at most be "applied to weight updates" (experiment D), and only after the missing search is done.

## 5. Weight updates during deployment on coding or terminal tasks

| Work | Tasks | When the weights change | Reported |
|---|---|---|---|
| aTTT (2607.03441) | ALFWorld, SWE-bench Lite | Inside an episode, every 5 steps; adapter reset between episodes | SWE-bench Lite 35.6% to 38.4% (9B) and 57.8% to 62.7% (27B). It uses vLLM's runtime LoRA route, at 1.9 times the cost |
| ReTTT (2610.23942) | ALFWorld, ScienceWorld, first 60 of SWE-bench Lite | Inside an episode, on lessons the agent writes | Up to 12.14 points over trajectory-based test-time training |
| Where Should LLM Agents Adapt at Test Time? (2611.19700) | Streams from SWE-bench Verified (one repository), AppWorld, ScienceWorld, a SQL set; 9B model | Between tasks, persistent rank-32 LoRA, GRPO or self-distillation | On the SWE-bench stream 13.4% frozen, 21.8% with GRPO, 16.8% with self-distillation. Text memory alone does more: mean of the four streams 28.8% to 49.4%, and 51.6% with GRPO added |
| EvoFoundry (2612.06629) | Terminal-Bench 2.0 | Batch LoRA on verified successful and corrective runs, after a phase of operation | 2 to 4 points on the first attempt across three open checkpoints. A lesson for a retry, with no weight change, adds 10 to 12 points for two closed models. The paper calls these single-run, in-domain results with assisted lesson preparation |
| TTC-RL (2510.04786) | Math and competitive coding problems | Before answering, RL on a curriculum picked for the task | pass@1 on CodeElo about 2.1 times higher for an 8B model. Not agent tasks |
| ASCENT (2610.05303) | ALFWorld, WebShop, AppWorld | Between tasks, persistent LoRA, self-distillation with hindsight | No coding or terminal task |

Read: for aTTT, ReTTT and 2611.19700 the abstract, setup and result table as returned by the search; for EvoFoundry, ASCENT and TTC-RL the abstract only.
Also relevant, without weights: a two-phase continual-learning evaluation of three harness optimizers on Terminal-Bench 2.0 (2607.14004) finds that gains carried over to new tasks only when the optimizer had regression control inside its loop. Abstract only.

Not found: a per-task online weight update between terminal tasks, and any weight update on OpenThoughts-TBLite.
Two cautions from these sources.
Text memory beats weight updates in the one study that compares them on the same streams.
The terminal-task result for LoRA is small and single-run.

## 6. Experiments D and E, if tonight's numbers allow them

Inputs to take from tonight (names used in the formulas below):
- `p0`: pass rate of fresh runs of our loop on a task (step 0 of test B).
- `pk`: pass rate of replays from step k.
- `f`: share of replays whose file hash equals the backbone's (test A3).
- `m`: mean minutes per run, and `c`: sandboxes at once.
- `z` = 1.96 + 0.84 = 2.80 for a two-sided 5% test with 80% power.

**How many replays a step needs.**
To see a change of size `d` between two steps with pass rates `pa` and `pb`:
`M >= z^2 * (pa*(1-pa) + pb*(1-pb)) / d^2` replays per step.
If replays with a differing state are dropped, run `M / f`.
Tonight's M = 4 can only show changes near 1.0. This formula says what a real test needs.

**D. An adapter trained on the decisive steps, weighted by replay-measured value.**
- Training data: for each failed backbone with a decisive step k, the continuations from step k that passed. Each is a corrective run with a verifier's verdict. Weight of a run: the measured change at that step, `p(k) - p(next step)`, or for a hint `V - U` as in HintTrees.
- Arms, all with the same number of training examples and steps: (1) no adapter; (2) adapter on decisive-step continuations with replay weights; (3) the same continuations with equal weights; (4) continuations from random steps; (5) the lesson as text in the prompt, no adapter. Arm 5 is needed because text beat weights in 2611.19700 and in EvoFoundry.
- The number that decides: pass rate on held-out tasks, fresh runs from the task start, arm 2 minus arm 1, paired by task, with a 95% interval above zero. Arm 2 minus arm 4 says whether the choice of step matters. Arm 2 minus arm 5 says whether weights add anything over text.
- A second number, required: the pass rate on tasks unrelated to the training tasks must not fall (the collapse check of the poker work).
- Held-out tasks needed to see a gain `g` with R runs per task and arm:
  `T >= z^2 * (s_between^2 + (p1*(1-p1) + p0*(1-p0)) / R) / g^2`,
  where `p1 = p0 + g` and `s_between` is the spread of the true gain over tasks. Take `s_between` from tonight's spread of `pk - p0` over tasks as a first guess.
- Training tasks needed: `N_examples / (share of failed backbones with a decisive step * passed continuations per such step)`. All three inputs come from tonight.
- Cost: `runs = T * R * arms + training rollouts`; `hours = runs * m / (60 * c)`; EUR = hours * 4.5.
- Do not start D before the missing search of section 4 is done.

**E. Several agents that share lessons.**
- Setup: agent A meets tasks, writes lessons and tests each by same-state replays (test C). Agent B gets lessons for tasks it has not seen.
- Arms for B: (1) no lessons; (2) lessons that passed A's gate; (3) lessons that failed A's gate; (4) all lessons.
- The number that decides: B's pass rate with gated lessons minus B's pass rate without lessons, on new tasks, paired by task. Arm 2 minus arm 4 is the value of the gate itself.
- The gate's precision: the share of lessons that help B, among those that passed, against the share among those that failed. Lessons needed per group to see a difference between shares `q1` and `q0`:
  `L >= z^2 * (q1*(1-q1) + q0*(1-q0)) / (q1 - q0)^2`.
- Tasks for B: the formula for T under D, with `g` the gain from gated lessons.
- EvoCUE already confirms accepted edits on separate tasks. E adds a second agent and the comparison of passed against failed lessons. Check EvoCUE's results section before claiming that.

**Which of tonight's numbers decide whether D and E are worth running.**
- `f` low (many replays end in another state): fix the restore first. A platform fork (test A) is then worth its limits.
- `pk` flat over k for most tasks: no decisive step exists at this resolution, and D has no data.
- A clear drop at some k on failed backbones, and lessons at that step that raise the pass rate: D and E both have something to train on and to share.

**The night's numbers (jobs `forks-1` and `forks-2`, 2026-12-16), put into the formulas above.**
Tables: `results-tables/harbor-forks-1.md` and `results-tables/harbor-forks-2.md`.
- `f` = 68 of 68: every replay from a middle step ended in the recorded file state (56 with the 32B model, 12 with the 8B model). Prefix re-execution was enough on these tasks. A platform fork is not needed for them.
- `m` = 3.3 minutes per run (32B) and 2.9 (8B). `c` = 2.6 and 3.9 sandboxes at once.
- Curves, passed of measured replays:
  - `sign-vector-game`, 32B, recorded run passed in 16 steps: 2/8 from step 0, 3/8 from step 5, 7/7 from step 11.
  - `acl-permissions-inheritance`, 8B, recorded run passed in 15 steps: 3/6 from step 0, 5/6 from step 5, 6/6 from step 10.
  - `etl_checkpoint_resume_bug`, 32B, recorded run failed in 14 steps: 1/8, 0/8, 0/8.
  - `jsonl-aggregator` and `acl-permissions-inheritance`, 32B, recorded runs passed: 8/8 at every step.
- Replays per step for the changes seen: the change from 0.38 to 1.00 needs 5, the change from 0.25 to 0.38 needs 212.
- Lesson test, one task, step 0: 1/8 without, 2/8 with (Fisher p = 1.0). To show a lift from 0.12 to 0.25 needs 149 runs per arm, about 6 GPU hours at this speed. A lift to 0.38 needs 44 per arm, about 2 hours.

**What these numbers say about D and E.**
- The restore works, so the first condition holds.
- Two of five task and model pairs show a stretch where the pass rate rises from below 0.5 to 1.0. Both are recorded runs that passed. A recorded pass can be a 1 in 4 event at the start: one run is a weak label for a task.
- The one failed recorded run shows no step where the run is lost. It fails from the start.
- So the third condition does not hold yet: there is no failed run with a decisive step, and no lesson that lifts the pass rate. D has no training data from this night.
- Before D or E: more failed recorded runs (tasks the model fails at a rate between 0.3 and 0.7 give the most information per run), and a lesson test with at least 44 runs per arm.

## 7. What is new in what we do tonight

No method.
Replays from a middle state, sibling comparisons, lessons judged against an unguided run from the same state, and checkpoint gates for agent edits all exist in the sources above.

Three measurements are not in the papers read. Each is small.
1. A per-step file-state comparison after prefix re-execution on real terminal tasks, with a service's sandboxes. The sources check verdicts per environment or bytes on synthetic sequences.
2. Whether a commercial sandbox service on its entry tier can fork a live sandbox with its processes, and what it costs in seconds. This is a fact about a platform.
3. A pass-rate curve over steps for single terminal tasks with an open model on one GPU. Branching Policy Optimization uses such branch points for training and does not report the curves as a finding in the parts read.

One combination is still open as far as this search reached: a weight update that is accepted or weighted by same-state replays (experiment D).
That search was incomplete, so this is a lead and no claim.

## 8. Not verified

- The two searches that did not run (section "Method").
- All sources marked "excerpt only", "abstract only" or "seen in search results only".
- The papers cited by the survey and by Branching Policy Optimization.
- Whether EvoCUE, EviSkill or CounterMem report fidelity numbers in sections I did not read.

## Sources

- Branching Policy Optimization: https://arxiv.org/abs/2607.14171
- HintTrees: https://arxiv.org/abs/2612.21469
- Learning from Viable Failure Prefixes (MVPO): https://arxiv.org/abs/2609.37111
- Agent Error Dataset: https://arxiv.org/abs/2609.40111
- A Survey for LLM Agent Trajectory Analysis: https://arxiv.org/abs/2612.05702
- Do LLM Agents Know When They Will Fail?: https://arxiv.org/abs/2612.09388
- Belayer: https://arxiv.org/abs/2608.14635
- EvoCUE: https://arxiv.org/abs/2609.34988
- EviSkill: https://arxiv.org/abs/2610.05030
- CounterMem: https://arxiv.org/abs/2609.31874
- AutoRefine: https://arxiv.org/abs/2601.22758
- When Should Agents Remember?: https://arxiv.org/abs/2611.14326
- Learning an Independent Repair Agent from Counterfactual Rollouts: https://arxiv.org/abs/2612.07560
- aTTT: https://arxiv.org/abs/2607.03441
- ReTTT: https://arxiv.org/abs/2610.23942
- Where Should LLM Agents Adapt at Test Time?: https://arxiv.org/abs/2611.19700
- EvoFoundry: https://arxiv.org/abs/2612.06629
- Do Agent Optimizers Compound?: https://arxiv.org/abs/2607.14004
- TTC-RL: https://arxiv.org/abs/2510.04786
- ASCENT: https://arxiv.org/abs/2610.05303
