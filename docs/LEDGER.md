# Ledger

Append-only, newest first. Entry format: `## [YYYY-MM-DD] type | title`, then What, Why, Cost, Next.

## [2026-12-28] research | Hydra (2612.35149), read in full by a reader agent
What: Daniel asked to dig into Hydra. A reader agent read the full text; the main session read its notes and the abstract.
Result:
- A team is K copies of one policy with one prompt and one shared sandbox. Only peer 0 differs: it plans and writes the final answer. Peers talk through a message tool. Training used K of 1, 2 and 4; tests went to 16.
- One reward per team. Every token of every peer gets the same advantage. There is no credit per agent.
- Base model GLM-5.3-Flash (321B, frozen, LoRA of rank 32), GRPO-style advantage, groups of 16 kept from 20 launched, 160 updates, 1,000 GPUs for about 5 days, up to 12,000 sandboxes.
- Reward: the graded answer minus a cost and time penalty that is relative to the group mean. Groups with no variation in reward are dropped.
- WANDR, one agent: 29.8% to 63.6%. Teams of 16: 56.9% untrained, 87.3% trained, at 5.58 USD against 0.95 USD for one agent.
- Admitted problems: RL taught the policy to look up benchmark answers (BrowseComp cheating 28.5% to 72.7%), a strong cost penalty collapsed effort (0.31 to 0.03 USD per rollout), and the time penalty lowered the score in their own table (74.6% to 70.2%).
- Hydra does not branch rollouts. It is many agents on one timeline; Forkworld is one agent on many timelines.
Why: to see what a small project can reuse. Reusable without a cluster: drop tied groups; do not score a sandbox failure as reward 0 and launch a few spare rollouts; keep the verifier out of the agent's reach and audit traces for lookups; a team of copies with one shared reward needs no new credit math.
Cost: 0.
Next: nothing. Daniel keeps Forkworld on Kaggle and Daytona (see DECISIONS).
Read: all sections, appendices A to D and tables 1 to 8, by the reader agent. Not read: the figure images (so curve values are missing), the values of Figure 18, the repository and the weights page.

## [2026-12-28] research | Which portfolio project fits Harbor, Terminal-Bench and RL
What: a wider search after Daniel asked for one project and how long it takes. No build.
Result:
- Generic terminal-agent RL is taken by teams with real compute. Tmax (2606.23321): open recipe, data and code, 33% on Terminal-Bench 2.0 with 9B, and one RL run costs about 3,150 USD of Daytona sandboxes. TMin (2612.04874): the same result class on 4 workstation GPUs, about 335 USD per run by a third-party estimate, with released code and task pools; it finds that verifier-only RL about doubles reward hacking.
- Branching RL as a solo demo exists: Forkworld (github.com/ermolushka/forkworld, post of 2026-12-14). Qwen3-1.7B with LoRA on one L40S, 390 generated bug tasks, 35 to 75 USD per run. Plain GRPO ended at 26.1% against 22.7% for the tree version, one seed.
- The pass-rate curve from a middle step, as in our `forks-1`, is published as Executable Prefix Values (2610.17633).
- Runtime snapshots in Harbor are an open RFC by others (harbor-framework/harbor issues 4526 and 4908), so an upstream pull request there is not a free gap.
- Terminal-Bench 3.0 and Terminal-Bench-Science take task contributions with authorship credit, but the windows named on their pages have passed (end of May 2026 and 2026-12-01), and Science needs domain experts.
- Solo projects that worked used a narrow domain of their own with a hard held-out gate: a Godot fine-tune (38.3% to 82.7%, about 50 USD of GPU and 100 USD of API, 9 days of evenings, 3 of 4 training cycles failed) and a DSL debugger (50.5% to 86.1% with SFT then RL on 2 A100).
- The same recipe appears in every source: tasks that are not the benchmark, SFT first, RL only on tasks with a middle solve rate (10 to 80%), a held-out test. AfterQuery: 3.1% to 13.5% with SFT and to 17.0% with RL on Terminal-Bench 2.0.
- Tinker's free model needs a card and a positive balance. That breaks Daniel's no-card rule.
Why: to pick one project instead of jumping between builds.
Cost: 0.
Next: Daniel picks or rejects the candidate: our own small task pool in Harbor format, SFT then RL of a model of about 2B on Kaggle's free T4s with Daytona sandboxes, a held-out gate and a cheat check. It is not new research. A model of that size scores near zero on Terminal-Bench itself.
Read: Forkworld post and AfterQuery post (extracts by query); abstracts of 2606.23321, 2612.04874 and 2610.17633; search extracts of the Terminal-Bench contribution pages, Harbor issues 4526 and 4908, the Tinker and Harbor Hub pricing pages, and three solo write-ups. Not read: the Tmax and TMin papers, their code.

## [2026-12-28] research | How research teams train terminal agents, and what Harbor does in it
What: a short read of Harbor's docs, the OpenThoughts-Agent release and four papers, after Daniel stopped the workshop paper.
Result:
- Harbor runs the agent in a sandbox and grades each run. It does not update weights. Its docs say "Harbor focuses on trajectory generation. You'll need an RL training framework", and its RL tutorial pairs it with a trainer (Tinker). https://github.com/harbor-framework/docs/blob/main/examples/rl-optimization.mdx and https://docs.harborframework.com/tutorials/tinker
- OpenThoughts-Agent, which is built on Harbor: full SFT of Qwen3-32B on 100,000 teacher runs lifts Terminal-Bench 2.0 from 7.5 to 26.2 and TBLite from 13.7 to 41.3. RL is explored "briefly": Qwen3-8B, 9,437 SFT runs first, then RLOO in SkyRL on 5,000 tasks that are not a benchmark, 8 samples per task, Daytona sandboxes. https://huggingface.co/open-thoughts/OpenThinkerAgent-32B and https://huggingface.co/open-thoughts/OpenThinkerAgent-8B-RL
- Branching Policy Optimization (2607.14171) was tested on WebShop, ALFWorld and SWE-bench with Qwen2.5-7B and 8 A100-80GB per run, not on Terminal-Bench. Counterfactual Rollout Replay (2609.33875) is the same idea for SWE-bench: 41.7% against 36.7% for GRPO at equal wall-clock, with a 14B policy. Both are research-only.
- Terminal-Bench 2.0 has 89 tasks, and frontier agents score under 65% (2601.11868).
Why: Daniel's picture was "Harbor trains with the benchmarks, Daytona runs the VMs, BPO is the RL method inside". Two corrections: Harbor does not train, and the benchmark is the test, not the training set. One missing part: SFT comes first and gives most of the gain.
Cost: 0.
Next: Daniel confirms the next step. Proposed: Harbor and vLLM in one Kaggle notebook, 3 tasks of `smoke-1` again. His T4 test of 2026-11-23 (repo `gpu-experiments`) served a 7B model at 231 output tokens per second with 16 parallel requests, so this is plausible but not tried.
Read: the OpenThoughts blog post in full; search extracts of the Harbor README, the Harbor RL pages, both model cards and the RL dataset card; abstracts of 2601.11868, 2607.01415 and 2609.33875; section 6.1 of 2607.14171. Not read: the OpenThoughts paper, the SkyRL code.

## [2026-12-17] research | Saved poker hands: cheap credit misses the move that mattered
What: `credit_check.py` measures the true value of 14,573 saved moves of `sd` and compares two signals with it. Table: `results-tables/credit-check.md`. Reading: last section of the research note.
Result: the outcome of the hand finds the direction of a move in 54% and 52% of cases, close to a coin. Progress with a perfect critic finds it in 78% and 71%, but finds the worst mistake in only 36% and 31% of lost hands, not more often than the rule "blame the first move" (40% and 49%).
Fix on the way: the first version let later moves ignore earlier ones. The check of the first move failed and showed it.
Why: Daniel chose the SEA workshop paper with the rule "zero cost". This was the free check before anything else.
Cost: 0. About 20 seconds of CPU per run.
Next: the hindsight signal needs the 4B model on Kaggle's free GPU. Daniel decides. The mail to the organizers waits in `docs/HELD.md`.

## [2026-12-17] research | One question for poker and terminal tasks: does cheap credit point at the right step
What: `docs/research/2026-12-17-does-agent-credit-point-at-the-right-step.md`. Branching Policy Optimization and ProCredit read in full, two arXiv searches.
Why: Daniel wants to merge the two lines of work and asks if we can contribute to research.
Cost: 0.
Next: Daniel decides on the question. Then a one-page plan, before anything runs.

## [2026-12-17] infra | The Azure trial is cancelled
What: Daniel confirmed "Cancel it" after he was told that everything in the subscription, also his Foundry project, is deleted after 30 days. The portal says "Your subscription was canceled".
Why: the work on the GPU is finished and the credit ends on 2026-12-22.
Cost: the portal shows amount due 0.00 EUR. Charges before credits: 147.18 EUR, without the runs of today. About 11 EUR of credit was left, an estimate.
Next: check the invoice of 2027-01-09. Daniel deletes the Kaggle token in his Kaggle settings.

## [2026-12-17] run | `seal-a100-2`: real notes, the gate failed, the app is stopped
What: QUICK run and seed 0, both exit 0. The notes had a median of 10 lines and 384 tokens. The gate failed, so `memory-arms` was stopped at about 15:35 UTC: the portal shows "Stopped" and the address answers 404. All 3 uploads to the private dataset passed. Seed 1 had just started and has no result.
Numbers are in `daniel-llm`, `docs/redo-plan.md`.
Why: the rule written before the run says to stop when the gate fails.
Cost: about 4 EUR, an estimate from 34 minutes at 6.6 EUR per hour. About 11 EUR of credit is left, also an estimate.
Next: no more GPU runs for the texting model. Rewrite the post. Daniel deletes the Kaggle token and cancels the Azure trial.

## [2026-12-17] fix | `seal-a100-2`: the SEAL rerun with a base-model note writer is started
What: `job.json` and `job.seal.json` hold `seal-a100-2`: 2.0 hours at most, no gradient checkpointing, a new private results dataset, and lines and tokens per note set on the status page. The self-check of `kaggle_notebook_stage.py` knows the new setting `CHECKPOINTING`.
The notebook fix is in `daniel-llm` (commit `d796c9c`), and the rules for the run were committed there before the start.
Checks: both self-checks pass. The QUICK run on the GPU had not finished when this entry was written.
Why: Daniel said "Fix and rerun" after the first run trained on notes of about 10 tokens.
Cost: not known yet. About 15 EUR of credit was left before the start, an estimate.
Next: read the note lengths and the gate, stop `memory-arms`, record the result.

## [2026-12-17] run | `seal-a100-1`: two seeds finished, no gain, and a flaw in the notebook's note writer
What: QUICK run, seed 0 (stopped at its gate, 35 minutes) and seed 1 (complete, 2.2 hours). Seed 2 was cut off by the stop of the app. All 13 uploads to the private results dataset passed.
Result: updates on a new chat made its later replies 1.3% harder to predict. The notes were a median of 10 tokens, so this is not a test of SEAL's notes. Numbers and the flaw are in `daniel-llm`, `docs/redo-plan.md`.
Fix on the way: kaggle 2.2.5 imports `six` without declaring it. `six==1.17.0` is now a pin in `job.json` and `job.seal.json`.
Lesson: the status page shows numbers only, so it must also show counts that prove the input is what we think (lines and tokens per note set).
Why: Daniel asked to use the remaining Azure credit for the SEAL redo.
Cost: about 20 EUR, an estimate from 3.1 hours at 6.6 EUR. The portal does not show today's cost yet (35.13 EUR credit remaining).
Next: Daniel decides whether the notebook is fixed and the gate runs again. `memory-arms` is stopped.

## [2026-12-17] feat | Stage `kaggle-notebook`: run a private Kaggle notebook on the A100
What: `kaggle_notebook_stage.py`, `job.seal.json`, one hook in `run_stage.py`, and `chain.py` keeps the Kaggle token from its web server. `job.json` is now `seal-a100-1`.
Checks: `kaggle_notebook_stage.py --self-check`, `chain.py --self-check` and `test_system.py --rehearse` pass.
Why: Daniel asked to use the remaining Azure credit for the SEAL redo. See the decision of today.
Cost: 0 so far.
Next: wire the secret `kaggle-api-token` to the variable `KAGGLE_API_TOKEN`, start `memory-arms`, watch it, stop it.

## [2026-12-17] correction | The A100 costs about 6.6 EUR per hour, not 4.5. 38.54 USD of credit is left
What: read in the portal at 10:30 CET. Cost of the subscription so far: 147.18 EUR (`memory-arms` 146.97, `gpu-quota-check` 0.21). Per day: 16.41 EUR on Dec 14, 90.08 on Dec 15, 40.69 on Dec 16, 0 on Dec 17. Banner: 38.54 USD left, 5 days.
On Dec 16 the app ran about 6.2 hours (00:00 to 00:55 and 00:58 to 06:13 UTC), so one hour costs about 6.6 EUR.
Every EUR estimate in older entries used 4.5 EUR per hour and is too low by about a third. The old estimate came from a cost page that lagged.
State: `memory-arms` shows "Stopped" and its address answers 404.
Why: Daniel asked to use the remaining credit for the texting-model redo.
Cost: 0.
Next: a SEAL run from the private notebook on this app is being built. It starts only after Daniel has put his Kaggle token in the app's secrets. About 35 EUR is about 5.3 hours.

## [2026-12-16] research | Audit against the full papers: the poker learner and the fork tests were not the papers' procedures
What: Daniel asked whether the experiments were built from the full papers. They were not. Readers then read each paper in full and compared it with our design, code and tables.
Result: `docs/research/2026-12-16-paper-audit.md`.
- Benchmark use: a different procedure on the same environment code (other schedule, a menu of four letters, a small model).
- Learner: we ran the action-only hindsight configuration that ASCENT's own ablation reports as failing, without its success gate.
- The claim "learns nothing" is narrowed to: an action-only, ungated hindsight target from a 4B model gave no learning of the opponent. The perfect-teacher result stands.
- "The benchmark's gain rewards collapse" holds for a weak model and is not shown for the models the paper tested.
- Fork tests: a measurement only. One statement holds: replay restores the file state, 68 of 68.
The audit of the texting model is in the private repo `daniel-llm` (`docs/paper-audit.md`): one of five stages was a fair run.
Why: a write-up must claim only what the runs support.
Cost: 0.
Next: no redo without Daniel. A faithful learner redo needs 26 to 46 A100 hours and does not fit the credit. A teacher probe of about 0.5 hours fits.

## [2026-12-16] probe | E2B as a second sandbox provider: 10 sandboxes at once on the free plan, and Harbor 0.28.0 supports it
What: read-only check after Daniel chose "Check E2B limit".
- E2B docs (`docs.e2b.dev/billing`, `e2b.dev/pricing`): the Hobby plan allows 10 running sandboxes at once, 1 new sandbox per second, at most 1 hour of continuous run time, and up to 8 vCPU and 8 GiB memory per sandbox. It needs no card and has a one-time credit of 100 USD.
- The limit is a count per sandbox, not a shared pool as on Daytona tier 1. Ten TBLite sandboxes fit at once whatever each task declares (no task asks for more than 4 vCPU and 8 GiB).
- Harbor v0.28.0 has an E2B environment (`src/harbor/environments/e2b.py`, extra `harbor[e2b]`, env var `E2B_API_KEY`). It builds a template from the task's Dockerfile with the task's cpus and memory, and it waits for a free slot when the account is at its limit.
- Price from the pricing page: 2 vCPU and 4 GiB cost about 0.17 USD per sandbox hour.
- Not confirmed: the plan and the credit left of Daniel's account. The E2B console showed its sign-in page, and the session does not sign in.
- Not checked: the free disk size on Hobby (one page says 25 GiB, another 10 GiB), whether every TBLite image builds on E2B, and the file-state check of replays on E2B.
Why: the paper-based step needs about 760 runs. At 2.6 sandboxes at once that is about 17 GPU hours; at 10 it is about 4.5 (estimate from the measured 44 runs per hour).
Cost: 0.
Next: Daniel decides whether the next run uses E2B. It needs his E2B key as a secret on the Azure app and a preflight before any model run.

## [2026-12-16] probe | Why runs were slow: the Daytona tier pool, not Harbor. The Azure trial has no quota for frontier models
What: three read-only checks after Daniel asked why only about 5 sandboxes ran at once and why no hosted frontier model was used.
- Daytona limits page (`docs/en/limits.md`): tier 1 is one shared pool of 10 vCPU, 10 GiB memory and 30 GiB disk for all running sandboxes. Tier 2 is 100 vCPU, 200 GiB and 300 GiB and needs a linked credit card and a 25 USD top-up.
- Job `forks-1` reached 7 vCPU, 10 GiB and 28 GiB of that pool at its peak. Memory and disk were the limit. Our own setting `at_once: 5` sits on top of the pool.
- Harbor docs: the standard call is one `harbor run -d <dataset> --env daytona --n-concurrent 100`. We start one `harbor run -n 1` per task and schedule them ourselves, because `-n` knows no account totals. With tier 1 both ways give the same number of sandboxes.
- The GPU was not the limit: the server gave 42.9 tokens per second (32B) and 75.7 (8B) with 2.6 and 3.9 sandboxes at once.
- Microsoft Foundry quota page of the trial subscription, "Show all": every Claude, GPT-5, GPT-6, Grok and DeepSeek row shows 0 tokens per minute. Not zero: Llama-3.3-70B-Instruct and Llama-4-Scout with 20,000 tokens per minute each, one embedding model, 10 fine-tuned deployments. Nothing was deployed and no quota was requested.
Why: the next experiment needs many runs from the same state. The number of sandboxes at once decides how long that takes.
Cost: 0.
Next: Daniel decides on Daytona tier 2 (card and 25 USD, against his no-card rule) or another model route. A frontier model through this Azure trial is not possible without a quota request.

## [2026-12-16] run | Job `forks-2` finished (8B model, one task); the GPU app is stopped; the night's Harbor runs are complete
What: job `forks-2`, 05:55:35 to 06:11:55 UTC, exit code 0. Copied to `results/harbor/forks-2` (28 files). Table: `results-tables/harbor-forks-2.md`.
Model OpenThinkerAgent-8B-RL, replay agent, 19 runs, all measured.
- The stage took one task only, `acl-permissions-inheritance`: it plans 30 minutes per task (`minutes_per_task`) and the job had 36.
- The recorded run passed in 15 steps, so no lesson test ran (it needs a failed recorded run).
- Replays of 6: step 0: 3 of 6, step 5: 5 of 6, step 10: 6 of 6. Replayed state the same 12 of 12.
- 2.94 minutes per run, 3.93 sandboxes at once on average.
No fourth job: 25 minutes were left, and a lesson test of that size cannot show an effect below about 0.45.
Stop: the main session stopped `memory-arms` in the portal at 06:13 UTC. The portal shows "Stopped" after a refresh, and the app's address answers 404.
The second app, `gpu-quota-check`, shows "Scaled to 0" with 0 replicas. It was not touched.
Daytona after the night (dashboard, 06:15 UTC): 0 sandboxes, 16 snapshots, all of them system snapshots. The Linux VM snapshots show no region; the Windows VM snapshots show region us-west-4.
Why: use the GPU time that was left for a second model, then stop as soon as nothing useful fits.
Cost: the app ran from 00:58:22 to 06:13 UTC, 5.25 A100 hours, about 24 EUR of trial credit (estimate; cap was 6 hours). The portal's banner showed 74.78 EUR left at 05:56 UTC and lags.
Daytona: 1.07 USD spent this month in total, 98.91 USD of free credit left, no card.
Next: morning report to Daniel. He decides what follows.

## [2026-12-16] run | Job `forks-1` finished: replays restore the same state 56 of 56 times; one task shows a decisive stretch; the lesson test shows nothing at 8 runs per arm
What: app `memory-arms`, job `forks-1`, 03:38:21 to 05:52:58 UTC, exit code 0 (2.24 hours). Copied to `results/harbor/forks-1` (109 files, git-ignored). Table: `results-tables/harbor-forks-1.md`.
Model OpenThinkerAgent-32B, replay agent of this repository, 100 runs started, 99 measured, 1 infrastructure error (verifier timeout). 3.27 minutes per run (median 1.5), 2.61 sandboxes at once on average, at most 5.
- Test A3, replay fidelity: 56 replays from a middle step, the file hash equals the recorded hash 56 times.
- Test B, pass rate of 8 replays from a step of one recorded run:
  - `sign-vector-game` (recorded run passed, 16 steps): step 0: 2 of 8, step 5: 3 of 8, step 11: 7 of 7. The recorded pass was a 1 in 4 outcome at the start and certain after step 11.
  - `etl_checkpoint_resume_bug` (recorded run failed, 14 steps): step 0: 1 of 8, step 5: 0 of 8, step 9: 0 of 8.
  - `jsonl-aggregator` and `acl-permissions-inheritance` (recorded runs passed): 8 of 8 at every step. No information.
- Test C, lesson at step 0 of `etl_checkpoint_resume_bug`: without 1 of 8, with 2 of 8, Fisher p = 1.0. No effect can be shown or excluded.
Why: the first measurement of the fork test on real terminal tasks.
Sample sizes these rates ask for (formula of section 6 of the research note, 5% two-sided, 80% power):
- the change of 0.62 between steps 5 and 11 of `sign-vector-game` needs 5 replays per step, so 8 were enough;
- the change of 0.12 between steps 0 and 5 needs 212 per step;
- a lesson that lifts 0.12 to 0.25 needs 149 runs per arm (about 6 GPU hours at tonight's speed); one that lifts 0.12 to 0.38 needs 44 per arm (about 2 hours).
Cost: 2.24 A100 hours, about 10 EUR of trial credit (estimate).
Next: job `forks-2`, the same test with the 8B agent model, started 05:55:35 UTC and ends by 06:31 UTC.

## [2026-12-16] run | Job `probe-2`: no live VM fork on this Daytona account, in region eu or us
What: job `probe-2`, 05:52:59 to 05:53:35 UTC, exit code 0. Copied to `results/harbor/probe-2`.
- `daytona-vm-small` in region eu: refused, "Snapshot daytona-vm-small is not available in region eu" (status 400).
- The same with the client's region set to `us`: refused with the same message for region us.
- Our own VM snapshot from `ubuntu:22.04`: refused, "No runners are configured in region 'eu' for sandbox class 'linux-vm'. Try a different region or sandbox class." (status 400). This request went to the default region only.
- The cold copy of a container sandbox worked again: snapshot 12.9 s, new sandboxes 4.0 s and 1.7 s, files the same.
The probe left 0 sandboxes. The account holds 16 snapshots and 65.0 GB, as before the night.
Why: the first refusal named a snapshot, not a rule, so two more ways were tried.
Daytona's docs (pages Regions, Sandboxes, Linux Sandboxes, read 2026-12-16) list eu and us as shared regions for all organizations and name no tier for VM sandboxes. The platform's answers differ from that for this account.
Not tried: our own VM snapshot in region us, and the API route that lists the sandbox classes an organization can use. One call to that route would settle it.
Cost: under 1 minute of GPU app time.
Next: for the fork test the cold copy is enough: replays restored the same state 56 of 56 times without a platform fork.

## [2026-12-16] fix | The poker test reads its own job file; the Harbor tables come from a script
What: `test_system.py` failed with `KeyError: 'configs'` since `job.json` became a Harbor job, because the test read the active job. The poker job of commit 8d80e92 is back as `job.poker-learn.json` and the test reads it. `python3 test_system.py` passes.
New `harbor_tables.py`: it turns a Harbor job's summary files into a Markdown table with 95% Wilson intervals, and Fisher's exact test for the lesson test. Its self-check passes.
`results-tables/harbor-smoke-1.md` is its output for `smoke-1`: counts, times and task names only.
Why: a red test hides the next real failure, and a number in a report must come from a script, not from a chat message.
Cost: none.
Next: `python3 -I harbor_tables.py forks results/harbor/forks-1` after the fork job is copied.

## [2026-12-16] run | Job `smoke-1` finished: 32B agent model 10 of 18, 8B agent model 5 of 14. Fork job `forks-1` started
What: app `memory-arms`, job `smoke-1`, started 00:58:22 UTC, ended 03:32:19 UTC with exit code 0 (2.57 hours). Copied to `results/harbor/smoke-1` (57 files, git-ignored).
Preflight: 2 of 2 oracle tasks passed on Daytona, so sandboxes, package installs and result parsing work on this tier.
Agent terminus-2, 20 fixed OpenThoughts-TBLite tasks, one attempt each, at most 5 sandboxes at once:
- OpenThinkerAgent-8B-RL: 18 started, 5 passed of 14 measured (0.357). 9 agent failures (8 timeouts, 1 wrong result), 2 infrastructure errors, 2 cut by the job's window, 2 not started. 9.2 minutes per task, 187 output tokens per second. A 100-task pass: about 5.7 hours, about 26 EUR.
- OpenThinkerAgent-32B: 20 started, 10 passed of 18 measured (0.556). 8 agent failures (6 timeouts, 2 wrong results), 2 infrastructure errors. 14.2 minutes per task, 38.7 output tokens per second. A 100-task pass: about 7.0 hours, about 32 EUR.
- The infrastructure errors are a fetch inside the agent's steps that the Daytona tier blocks. No sandbox was left behind.
The published TBLite number for the 32B model is 41.3% over 100 tasks; 18 tasks cannot confirm or contradict it.
Then `forks-1` started at 03:38:21 UTC with the settings of the decision entry of 03:40 UTC (commit dbed001).
Its probe: the VM snapshot `daytona-vm-small` is not available in region eu, so no live fork yet; the cold copy of a container sandbox works (snapshot 11.9 s, new sandbox 4.0 s and 1.5 s).
Job `probe-2` is queued behind it (decision entry of 03:45 UTC).
Why it matters: both models are off the floor on terminal tasks, so a learning experiment has room in both directions. The sandbox tier, not the GPU, sets the speed: about 4 sandboxes ran at once.
Cost: 2.57 A100 hours, about 11.6 EUR (estimate; the portal lags). Credit left about 81 EUR (estimate). Daytona: not read yet.
Next: copy `/forks-1/` and `/probe-2/`, stop the app by 07:00 UTC, check Daytona for leftovers.

## [2026-12-16] check | The `learn` entry below was checked against the outputs; evidence hashes and a research note added
What: `python3 -I referee.py results/phase2` gives exit 1 and the same text as `results-tables/phase2-explore-referee.txt`. `python3 -I phase2_tables.py results/phase2` gives the same text as `results-tables/phase2-explore.md`. Both were run again on the copied data.
Every number in the entry below matches these two outputs and the copied STATUS: 156 sessions, 0 failed, 317 files, 156 slim traces, archive 10,490,239 bytes, start 16:43:44 and end 00:51:09 UTC, and all intervals. No correction is needed.
One repair of form, no content changed: the heading of that entry had been inserted inside the line that explains the entry format. The format line and the heading are separate lines again.
Added `results-tables/phase2-explore-evidence.sha256`: SHA-256 of the 156 slim traces, the raw archive and STATUS of `results/phase2/explore01`. `shasum -a 256 -c` passes for it and for the stage 1 file.
Added `docs/research/2026-12-16-replay-from-a-middle-step.md`. Its verdict: same-state replay as the acceptance test for a lesson exists already (EvoCUE, arXiv 2609.34988), and weight updates during deployment on coding tasks exist already; a weight update accepted by same-state replays was not found, but that search was incomplete.
Why: the main session asked for the check, the hashes and the note. `WRITEUP.md` is not written: Daniel wants to be asked about scope first.
Cost: none.
Next: tonight's fork job gives the inputs for the formulas in section 6 of the note.

## [2026-12-16] run | Stage `learn` finished: 156 sessions, 0 failed. Own-hindsight learner shows no learning, the perfect-teacher control does
What: app `memory-arms`, commit 8d80e92, started 16:43:44 UTC on 2026-12-15, all sessions finished 00:51:09 UTC, stopped by the main session at about 00:55 UTC.
Copied to `results/phase2/explore01` (317 files, 156 slim traces, raw archive 10,490,239 bytes, same size as on the server).
Result, exploratory, outside the registration: `referee.py results/phase2` exit 1, "no learning detected" for `sd`.
`sd` minus the best single fixed policy: -0.64 [-0.96, -0.33] big blinds per hand, 12 seeds. Swap test -0.23 [-0.58, +0.11].
`teach` (same learner, target from the script), 6 seeds: minus `none` +1.14 [+0.62, +1.66] against the calling station and +0.58 [+0.09, +1.07] against fit or fold. Swap test +0.82 [+0.25, +1.38].
`teach` minus the best single fixed policy: +0.67 [-0.02, +1.36]. It stays far below the script itself against the calling station (-2.20 [-3.59, -0.81]).
The student's share of decisions equal to the script rose from 49% to 64% and from 60% to 74% over 200 hands.
Outputs: `results-tables/phase2-explore-referee.txt` and `results-tables/phase2-explore.md` (second code path).
Why it matters: the update path can learn opponent-specific play from a good target. With the 4B model's own hindsight as the target it does not.
Cost: 8.2 A100 hours, about 37 EUR (estimate; the portal lags).
Next: evidence hashes and `WRITEUP.md` for poker. The app now runs job `smoke-1` (started 00:58:22 UTC).

## [2026-12-16] prep | Fork job `forks-1` is on main; nothing has run
What: `replay_agent.py` (a Harbor agent that can start in the middle of a recorded run), `forks_stage.py` (probe, backbones, replays, lessons, summary), `fork_probe.py` (can Daytona copy a live sandbox), `job.forks.json` (not active). `harbor_stage.py` was split into reusable parts; its behaviour and its self-check are unchanged.
Checks on this Mac: `replay_agent.py --self-check` runs the real loop and a real replay against a local folder and a scripted model. `forks_stage.py --self-check` plays the whole job with stand-ins for harbor, vllm and the Daytona client, then again with a platform that refuses the fork, no smoke results and a time limit in the middle. Six planted faults each made a check fail (the commit message of 03a21b0 says seven; six is right).
Why: the overnight plan (DECISIONS), tests A to C.
Cost: none. Projection: at most 2.4 A100 hours, about 11 EUR.
Next: the main session sets `"model"` in `job.forks.json` from the smoke numbers, copies it over `job.json` and pushes while the chain waits.

## [2026-12-16] prep | Harbor smoke stage and the job chain are on main; nothing has run
What: `harbor_stage.py` (the smoke stage), `job.harbor-smoke.json` (its job, not active), `chain.py` (runs one job after another in one container), small changes in `run_stage.py`, `run_on_gpu.sh` and `test_system.py`. `job.json` is unchanged: stage `learn`.
Read, not installed: Harbor v0.28.0 source (result files, CLI, terminus-2, Daytona environment, error table), OpenThoughts-Agent eval configs, both model cards, Daytona's limits pages, PyPI metadata.
Checks on this Mac, all without Harbor, vLLM or a GPU: `harbor_stage.py --self-check` (summary code on a hand-made Harbor result folder, then the whole stage with stand-ins for harbor and vllm, then three early failures), `chain.py --self-check` (three made-up jobs from a folder that stands in for the main branch), `test_system.py --rehearse`, `bash -n run_on_gpu.sh`.
The stage's own task reader gave the job file's 20 names from the 100 real `task.toml` files, and matched a TOML parser on all 100.
Why: Daniel's "Yes, smoke test" and the overnight plan (DECISIONS).
Cost: none. Projection for the smoke job: 2.3 to 3 A100 hours, 10 to 14 EUR.
Next: the main session copies the poker results and stops the app. Then it copies `job.harbor-smoke.json` over `job.json`, adds an `"id"`, pushes, sets the env var and starts the app.

## [2026-12-16] decision | Daniel approved the overnight plan: smoke test, then sandbox fork tests
What: the plan, its caps and its rules are the newest entry of `docs/DECISIONS.md`.
The phase 2 agent got two more requirements for the launch path: sandbox limits of the Daytona tier, and running a second job without a restart of the app.
Working tree, still not committed by the agent: `harbor_stage.py`, `job.harbor-smoke.json`, changes in `run_stage.py` and `test_system.py`.
Why: Daniel wants tests that use what the sandbox service can do beyond start times, tied to learning from long runs.
Cost: none yet.
Next: stage `learn` ends near 00:55 UTC; copy, stop, referee and tables. Then the smoke job starts.

## [2026-12-15] infra | Stage `learn` is running; a Harbor smoke-test stage is being built beside it
What: the main session started `memory-arms` on commit 8d80e92 at 16:43:44 UTC (stage `learn`).
Start checks passed: 48 fixed-policy sessions with 0 failed, the script as a plain player scored +3.75 per hand against the calling station and +0.69 against fit or fold, and the model server self-test passed in float32.
The `sd` arm finished at 22:26 UTC (24 of 36 chains, 0 failed); the `teach` control arm is at chain 29 of 36 at 23:31 UTC and should end near 00:55 UTC.
Nothing is copied yet, so there is no result. An interim look at 6 of 12 `sd` seeds showed no gain over the fixed policies; it is partial and exploratory.
In the working tree, not committed: `harbor_stage.py`, `job.harbor-smoke.json` and a change to `run_stage.py`, written by the phase 2 agent for a smoke test of terminal tasks through Harbor (OpenThoughts-TBLite, terminus-2 agent, Daytona sandboxes, two open agent models).
Why: Daniel asked for the smoke test ("Yes, smoke test") to see if the weight-learning question fits terminal tasks better than poker. The poker models sit at a floor; an open 32B agent model reports 41.3% on TBLite.
Cost: stage `learn` so far about 7 A100 hours, about 31 EUR (estimate). The Harbor work has cost nothing yet.
Next: when `learn` ends, the main session copies to `results/phase2/explore01`, stops the app, and runs the referee and the tables. Only then does `job.json` on main change to the smoke job. The GPU app must be stopped by 07:00 UTC on 2026-12-16; at most 6 more A100 hours tonight.

## [2026-12-15] prep | Exploratory stage `learn` prepared: `sd` on 12 seeds and a perfect-teacher control on 6
What: new arms `teach`, `script`, `script_other` in `lora_online/` with the two scripts in `lora_online/scripts.py`; update rule `teach` in `model_server.py`; stage `learn` in `run_stage.py` with a time limit, a session timeout, an hourly pack and a check of the scripts' winnings; exploratory tables in `phase2_tables.py`; `job.json` holds the stage. `referee.py` is unchanged.
Why: Daniel chose the exploratory learner run and skipped the plan B gate (relayed by the main session). The rules are in DECISIONS, written before any session of the run.
Checks, all on this Mac without a model: `headroom.py` with the shared scripts reproduces `results-tables/headroom.md` exactly. The card parser read all 24,793 decisions of 41 stage 1 raw traces (every sixth trace), with no error. `python3 test_system.py --rehearse` plays the stage with a stand-in benchmark and a fake model server, then runs the unchanged referee on stage 1 and the stage together, then the tables. `phase2_tables.py` on the real stage 1 data still prints the committed table.
Cost: none. Projection for the run: about 9.1 A100 hours, about 42 EUR; cap 50 EUR.
Next: the main session reads the credit and starts `memory-arms`. Results go to `results/phase2/explore01`.

## [2026-12-15] run | Stage controls+gate, plan A: 241 sessions, 0 failed, gate verdict STOP
What: app `memory-arms`, commit 92b43a1, started 13:06:08 UTC, all sessions finished 15:09:55, stopped by the main session at about 15:13. Copied to `results/phase2/stage01` (241 slim traces, raw archive 20.6 MB, logs).
Result: `referee.py --controls` exit 0. `referee.py --gate` exit 1: oracle minus best single non-learning policy (betonce), mean of both opponents, -0.04 [-0.25, +0.18]. Outputs in `results-tables/phase2-stage1-referee.txt`, cross-check and action tables in `results-tables/phase2-stage1.md`, hashes in `results-tables/phase2-stage1-evidence.sha256`.
Times: none 147 s, oracle 157 s, oracle_other 163 s per session of 200 hands with three servers on a full GPU; the one `sd` session alone on the GPU 1041 s, 200 updates of 4.9 s. GPU memory 51.7 GB with three float32 servers, 63.9 GB during the `sd` session.
The model side worked on first full contact: self-test passed in float32, no server error, no invalid action, the training path ran 200 updates.
Cost: about 2.1 A100 hours, about 9.5 EUR (main session's estimate; the portal lags). Phase 2 so far about 10.3 EUR with the two failed starts. Credit left by the main session's estimate: about 135 EUR.
Next: Daniel's choice between the write-up now, the plan B gate, or an exploratory learner run (DECISIONS, newest entry). `job.json` holds the plan B gate.

## [2026-12-15] run | Second start of stage controls+gate: two sessions shared one run folder, the referee died on it
What: app `memory-arms`, commit ce8a4db, started 12:48:07 UTC by the main session, stopped at about 12:53 after the copy to `results/phase2/stage01-failed-2/`.
Result: 120 of 120 fixed-policy sessions reported done, then `referee.py --controls` exit 1 with no output, and the run stopped before any model session. The model server itself came up: probe, self-test passed in float32, "ready".
Cause, from the copied logs: 120 sessions but 119 run names. `cc` against fit or fold, seeds 2015 and 2016, both got the benchmark's run name `2026-12-15T12-49-18.333374Z` (a start time in microseconds) and wrote the same trace file.
Also found in the probe line: bf16 letter scores are up to 0.60 nats from float32; and the probe's own cast back to bf16 damaged the model's rotary buffers (1.95 nats). No model session ran on that model.
Fix: own run folder per session and a check of every trace; referee names an unreadable trace as INVALID and its error output goes to STATUS; traces are packed on FAILED; model loaded in float32 directly; probe uses its own copy; one lower rate in the `sd` dev grid. See DECISIONS.
Cost: about 5 minutes of one A100, about 0.4 EUR. Two failed starts together about 0.8 EUR.
Next: main session starts `memory-arms` again with the fixed commit.

## [2026-12-15] run | First start of stage controls+gate: controls passed, model server stopped in its self-test
What: app `memory-arms`, commit 864a8e7, started 12:32:37 UTC by the main session, stopped by it at about 12:37 after the copy to `results/phase2/stage01-failed-1/`.
Result: install 27 s, benchmark sync, 120 of 120 fixed-policy sessions done. The container's `referee.py --controls` exit 0, "CONTROLS: harness sound": cc -0.01 and +0.17, minraise -0.07 and +0.45, betonce -0.03 and +0.47 (calling station, fit or fold). These agree with `results-tables/headroom.md`. The model server stopped at 12:34:24 with "AssertionError: an update does not move the policy". No model session ran.
Why it stopped: the self-test asserted without printing numbers, trained toward a fixed letter, and compared two neighbouring steps. Which half failed is not known.
Fix: the self-test now prints every number and trains toward the less likely letter over 40 steps; a precision probe compares bf16 with float32; a fixed rule picks the precision (see DECISIONS). A passing start runs the whole stage; a failing one prints the cause and stops.
Cost: about 5 minutes of one A100, about 0.4 EUR. Credit banner unchanged at about 145.4 EUR (it lags).
Next: main session starts `memory-arms` again with the fixed commit.

## [2026-12-15] run | Stage controls+gate started on memory-arms
What: the main session started app `memory-arms` at 12:32:37 UTC with commit 864a8e7: 120 fixed-policy sessions, `referee.py --controls`, then 120 forward-only model sessions (`none`, `oracle`, `oracle_other`) and one timed `sd` session, then `referee.py --gate`.
Credit before the start, read by the main session: 159.55 USD, about 145.4 EUR. Cost shown so far for memory-arms: 36.67 EUR, about 4.5 EUR per A100 hour.
Why: stages 0 and 1 of `docs/design.md`, amendment 1.
Cost: open. Estimate 6 to 11 EUR.
Next: when STATUS shows "all sessions finished": `python3 -I fetch_results.py https://memory-arms.redsand-8a705ea5.swedencentral.azurecontainerapps.io/ results/phase2/stage01`, then stop the app, then `python3 -I referee.py results/phase2 --controls` and `--gate`.

## [2026-12-15] design | Amendment 1: the pass rule compares with one fixed policy for both opponents
What: `headroom.py` plays simple policies against a model of the two opponents with the registered menu (`results-tables/headroom.md`). `referee.py`, `docs/design.md` and the stage plan changed. New diagnostic arm `oracle_other`. Also added `test_system.py --rehearse`, which plays whole stages through the runner with a stand-in benchmark.
Result: against fit or fold the best fixed policy wins +0.48 and the best play found +0.70, so the first rule (beat the best fixed policy against each opponent, gate at +1.1) could not be met by anyone. One card-reading policy wins +1.6 to +2.4 over both opponents. The swap test is now the condition that shows learning of the opponent; two specialists differ by 1.0 there.
Why: found while preparing stage 0, before any GPU measurement. The decision entry holds the old rule and both referee hashes.
Cost: 0 EUR.
Next: main session starts `memory-arms`; stage `controls+gate`.

## [2026-12-15] build | Phase 2 code committed; a prior poker attempt added to the novelty report
What: `model_server.py` (menu scores, three update rules, replay, teacher pass, start-up self-test), `lora_online/system.py` (eight arms, frozen mode), `run_stage.py` with `job.json` (stages, workers, slim traces, raw archive), `fetch_results.py`, `test_system.py`. The novelty report now lists `sr-networks/clbench-verifiers`: GRPO on Qwen3.5-2B before the run, for notepad use on the poker task, gain not separable from zero (their README: -0.28, 95% interval -0.82 to +0.27).
Result: `python3 test_system.py` passes and was seen failing on two planted faults. `referee.py` is unchanged (same SHA-256). Nothing has run on a GPU or inside the benchmark.
Why: phase 2, preparation of stages 0 and 1.
Cost: 0 EUR.
Next: the main session starts `memory-arms`; stage `controls+gate`.

## [2026-12-15] infra | Phase 2 approved; code for stages 0 and 1 in progress
- What: Daniel approved the design ("Yes, start it", typed to the main session). The phase 2 agent is writing the menu player, the update rules and the job runner (`lora_online/system.py`, `model_server.py`, `run_on_gpu.sh`, `run_stage.py`, `fetch_results.py`, `job.json`). These files are not committed yet and the main session has not reviewed them. Also fixed this file's header: the backfill entry below had been inserted inside the header sentence.
- Why: the agent holds every paid Azure action, because the approval reached it as a relayed message. The main session does the portal clicks (credit check, Start, Stop, second app) when the agent asks.
- Cost: 0 EUR. No GPU app has started in phase 2.
- Next: the agent commits the stage code and asks the main session to start stage 0 and the stage 1 gate.

## [2026-12-15] backfill | Three deals behind the fit-or-fold loss stated exactly (51c1977)
What: a documentation commit by the phase 1 agent after its last ledger entry. It states which three deals carry the no-memory loss against fit-or-fold.
Why: inferred from the commit title; the process review claims the whole loss is 3 deals replayed 3 times.
Cost: 0 EUR.
Next: none. Also on this date the main session re-derived the agent's key claims: `referee.py --self-check` exits 0 and its SHA-256 matches `docs/DECISIONS.md`; every trace in both result folders holds one and the same set of 30 deals (12 of 12 and 8 of 8 traces); arXiv 2610.05303, 2606.05559 and 2611.19700 exist with the stated content; benchmark pull request 32 exists and is open.

## [2026-12-15] design | Pre-registration and frozen referee
What: `docs/design.md` fixes the hypothesis, arms, opponents, hands, seeds, the number and its threshold. `referee.py` computes the verdict from traces and has a self-check on fake data.
Result: self-check passes. The referee was seen to return PASS, four FAIL labels and INVALID on fake data for a missing seed, other deals, a failed session and a broken harness.
Why: Phase 1, deliverable 3. Rules 1 and 2 of AGENTS.md.
Cost: 0 EUR. Estimate for phase 2: plan A 20.2 A100 hours, about 89 EUR.
Next: the message for Daniel. Phase 2 waits for his OK.

## [2026-12-15] research | Continual learning approaches and novelty check
What: two reports in `docs/research/`. Sources: arXiv tool (abstracts of about 35 papers, full text of 3), Semantic Scholar (citing papers of the benchmark), Exa (3 pages), `gh api` on the benchmark repository.
Result: recommend hindsight self-distillation into a LoRA adapter with replay (ASCENT, CLaaS). The same paper reports that naive online updates collapse. One weight-update submission exists on the benchmark (Learner Labs, pull request 32, closed model, no poker), so "first weight-update system" is not claimable.
Why: research gate in AGENTS.md.
Cost: 0 EUR. The arXiv tool cached the text of 3 papers on the Mac (2606.05661, 2610.05303, 2606.05559). Exa hit its rate limit once; lab statements from Anthropic and OpenAI are not covered.
Next: `docs/design.md` and `referee.py`.

## [2026-12-15] review | Process review and failure analysis of the first attempt
What: read the first attempt's code, traces, server logs and the benchmark's opponent code. Wrote `docs/process-review.md`. `review_tables.py` writes the tables to `results-tables/first-attempt-review.md`.
Result: the update trains a predictor of the environment's text and has no reward term, so the collapse was fixed by design. The LoRA arm equals the fixed policy "always check or call". All runs replay the same 30 deals. The no-memory loss against the calling station is card luck on those deals. "84 updates" is explained: 9 deals per pass end before the system acts.
Why: Phase 1, deliverable 1.
Cost: 0 EUR. No GPU.
Next: research reports, then the design.
