# Decisions

Choices a later session must not reopen. Newest first.

## [2026-12-28] The portfolio project is a Forkworld-style build on Kaggle and Daytona
**Who decided.** Daniel: "I think we should do Forkworld with Kaggle and Daytona". After the check for a multi-agent alternative: "I like Forkworld on Kaggle Daytona".
**What it means.** Branching RL for a small coding agent: sandbox forks, sibling rollouts, and a tree version of GRPO compared with plain GRPO on held-out tasks. The reference is github.com/ermolushka/forkworld (Qwen3-1.7B with LoRA, 390 generated tasks, all on Modal). Ours uses Kaggle's free T4s for the model and Daytona for the sandboxes.
**Not decided.** The plan, the task pool, the model size and the size of a run. Nothing is built. Daniel asked for no build plans until he asks.
**Known risk.** One run of the reference took about 18 to 38 hours on an L40S (from its cost per run and Modal's price). A run on T4s must be smaller.
**Checked and set aside.** Hydra (2612.35149) and LEAD-RL (2611.17041) train teams of agents. Both need large models and large clusters. A team of copies with one shared reward can be a later step.

## [2026-12-28] The workshop paper is stopped; the focus is Harbor and Terminal-Bench
**Who decided.** Daniel: "We chose to do this paper, but I don't think that's going to happen" and "I think that that's already been found, already been researched". Then: "we were testing on stuff like Terminal Bench and Harbor. Let's focus on that now."
**Why.** VinePPO (2410.01679) already reports that value estimates barely beat a random baseline when they compare steps. Branching Policy Optimization (2607.14171), ProCredit (2609.27532) and Counterfactual Rollout Replay (2609.33875) already build step-level credit for agents. Our check was one 4B model on one game.
**What stops.** The SEA short paper, the go or no-go of 2026-12-31, the hindsight test on Kaggle, and Daniel's tasks for the paper (the OpenReview account and the mail to the organizers in `docs/HELD.md`).
**What stays.** `credit_check.py` and its table, as an exploratory result.

## [2026-12-17] Job `seal-a100-1`: the SEAL redo of the texting model runs on the A100, with nearly all the credit that is left
**Who decided.** Daniel: "can we use an azure gpu for this ... i kinda just wanna use the credits and the platform". He was told that his chat data goes to the Azure machine and that the run uses nearly all the credit, including the 20 EUR reserve of `AGENTS.md`. He then put his Kaggle token into the app's secrets and said "Token is in".
This ends the stop on compute of 2026-12-16 for this one job.
**What runs.** The new stage `kaggle-notebook` runs the private notebook `daniel-llm-seal-trained-writer`: a QUICK run, then seed 0, then further seeds until the limit. 4.6 hours at most, no run goes on in the last 10 minutes.
**Plan and gate.** In the private repo `daniel-llm`, `docs/redo-plan.md`, entry of 2026-12-17. The gate tests notes, not raw text.
**Privacy.** The machine gets the data straight from a private Kaggle dataset. Results and the full log go to a private Kaggle dataset every 15 minutes. The public status page shows fixed texts and the numbers that `job.json` lists. A self-check plants marker strings in the data, a traceback and the token, and finds none on the page or on stdout.
**Cost.** About 6.6 EUR per hour, so about 31 EUR of the about 35 EUR left. When the credit ends, Azure disables the subscription and charges nothing.
**Stop.** The main session stops the app at "all sessions finished" or on a failure.

## [2026-12-16] Compute stops. Write-ups come first. The branching run is dropped
**Who decided.** Daniel, after an independent step-back review that he asked for.
His words before the review: the texting model "can honestly be closed and finished as a write up, poker and terminal tasks i need to investigate".
His words after it: "first write ups".

**What the review found** (a fresh reviewer with none of the session's context; the main session checked the first three points).
- The planned one-round run of Branching Policy Optimization (arXiv 2607.14171, about 760 runs on one A100) is not a test of the paper. The paper trains for 3,000 to 5,000 gradient steps with 128 prompts per batch on 8 A100s (its section 6.1).
- The fork data of the night does not support it. 2 of 9 middle-step cells had mixed outcomes, and both come from recorded runs that passed, so their pass rate had to rise toward the end.
- 8 of the 9 agent failures of the 8B model in the smoke test were timeouts.
- Spending went on after stop signals: the learner run after the gate stop, and a lesson test known to be too small.

**Decision.**
1. No GPU run and no sandbox run until Daniel asks for one.
2. Order of work: the public post about the texting model (repo `daniel-llm`), then the poker write-up (scope questions first).
3. The terminal-task track is paused. Daniel investigates it himself before any new experiment.
4. Before any new experiment: one question, one paper, one number that decides it, written here first.

## [2026-12-16] Job `forks-2`: the fork test again with the 8B agent model, in the time that is left
**Status.**
Exploratory. Written at 05:55 UTC, after `forks-1` and `probe-2` ended and before `forks-2` starts.

**Cause.**
`forks-1` ended at 05:52:58 UTC and `probe-2` 37 seconds later. The app would wait idle until the stop.
`forks-1` gave one failed recorded run only, so its lesson test covers one task with 8 runs per arm (1 of 8 against 2 of 8).
In `smoke-1` the 8B model failed `acl-permissions-inheritance` with a wrong result, so a second failed recorded run is likely.

**Choice.**
One more fork job, same code, model `otagent-8b-rl`.
Tasks offered: `acl-permissions-inheritance`, `jsonl-aggregator`, `auth_token_race_condition`, `pandas-etl`. The stage takes the one failed and the two shortest passed tasks of `smoke-1` for this model.
Repeats 6, checkpoints 0.33 and 0.66, lesson test with 12 minutes kept in reserve.
The agent's own time limit is 6 minutes, not 12: the 8B model writes about 4 times as many tokens per second, and the job has 36 minutes.
`max_hours` 0.6 and chain deadline 06:42 UTC, so the app stops before 07:00 UTC and inside the cap of 6 A100 hours.

**Limits.**
A different model and a shorter agent time limit: its pass rates do not compare cell by cell with `forks-1`.
If the time ends first, the table shows fewer cells. No run is added after the fact.

## [2026-12-16] Job `probe-2`: the fork probe again, in another region and with our own VM snapshot
**Status.**
Exploratory. Written at 03:45 UTC while `forks-1` runs. `probe-2` is the active `job.json`; the chain starts it when `forks-1` ends.

**Cause.**
In `forks-1` the probe could not create a VM sandbox: "Snapshot daytona-vm-small is not available in region eu" (status 400).
That is a refusal of the region's catalogue. It does not say whether this tier can fork a live sandbox.
The cold copy of a container sandbox worked: snapshot of the stopped sandbox 11.9 s, a new sandbox from it 4.0 s and 1.5 s, files the same.

**Choice.**
One more probe, with no model and no task (`"probe_only": true`, about 0.5 EUR of GPU app time because the key lives only in that app).
It tries, in this order and only while no VM sandbox exists yet:
1. `daytona-vm-small` in the default region, as before.
2. `daytona-vm-small` with the client's region set to `us`.
3. A VM snapshot of our own from the image `ubuntu:22.04` (REST route `POST /snapshots` with `"sandboxClass": "linux-vm"`), then a sandbox from it.
Each step and each refusal is recorded. Everything the probe creates is deleted at the end.
Source for the snapshot names, the route and the rule "only VM sandboxes fork": Daytona's docs pages on Linux sandboxes and snapshots, read on 2026-12-16.

**Limits.**
Steps 2 and 3 have not run against the real platform. Step 2 is covered by the self-check with a stand-in; step 3 is not.
The probe sandboxes hold only a counter and two files that the probe writes.

## [2026-12-16] Settings of the fork job `forks-1`, fixed before it runs
**Status.**
Exploratory. Written at 03:40 UTC, after `smoke-1` ended and before `forks-1` started.
The active job is `job.json`. `job.forks.json` stays the template, because the self-check of `forks_stage.py` reads its defaults.

**What `smoke-1` measured (terminus-2, 20 tasks, one attempt each).**
- OpenThinkerAgent-8B-RL: 5 of 14 measured tasks passed (0.357), 9.2 minutes per task, 187 output tokens per second.
- OpenThinkerAgent-32B: 10 of 18 measured tasks passed (0.556), 14.2 minutes per task, 38.7 output tokens per second.
- Both models: 2 infrastructure errors from a fetch that the Daytona tier blocks.

**Choices.**
1. Model: `otagent-32b`.
   It has two failed tasks with a wrong result and a short run. The 8B model has one.
   A failed run that ended with a wrong result is the case the tests need: a timeout says nothing about which step decided the outcome.
   The lesson test also needs a model that can use a text lesson. The poker gate showed that a small model does not.
   Cost of this choice: the 32B model is 2 to 3 times slower per run, so each cell gets fewer runs.
2. Tasks, named by hand: `etl_checkpoint_resume_bug` and `sign-vector-game` (failed with a wrong result in `smoke-1`), `acl-permissions-inheritance` and `jsonl-aggregator` (passed, shortest).
   The automatic rule would take `container-registry-optimization` as the second failed task. That task failed on its 300 second limit, so it is left out.
   `max_agent_minutes` is 10 so that `sign-vector-game` (9.6 minutes in `smoke-1`) passes the filter.
3. Checkpoints `[0.33, 0.66]` plus step 0, and 8 repeats per cell (was 3 fractions and 4 repeats).
   The research note says 4 runs per cell show only changes near 1.0. Fewer cells with more runs is the better use of a fixed time.
   Planned: 4 tasks x 3 steps x 8 = 96 replay runs.
4. New setting `lesson_reserve_minutes` = 35 (one line in `forks_stage.py`): no replay starts in the last 35 minutes before the stop time.
   Without it a slow replay phase leaves no time for test C, and test C is the lesson gate.
   `lesson_minutes` is 15.
5. `max_hours` = 2.65, so the job ends near 06:33 UTC. The chain deadline is 06:45 UTC and the app stops by 07:00 UTC.

**Limits known before the run.**
- The replay agent is not terminus-2. Its pass rates do not compare with `smoke-1` or with model cards.
- The backbone is run again with the replay agent, and that outcome decides which tasks get a lesson. A task that failed in `smoke-1` can pass here.
- 8 runs per cell still show only large changes: 1 of 8 against 7 of 8 is clear, 3 of 8 against 5 of 8 is not.
- If the time runs out, the rounds are cut evenly and the counts say so.

## [2026-12-16] How the fork job `forks-1` is built: replay from a middle step, a platform probe, lessons
**Status.**
Exploratory. Nothing it produces is a registered result.
The plan and its caps are in the entry "Overnight plan" below (section 2, tests A to C). This entry fixes how the code does it.
Files: `forks_stage.py`, `replay_agent.py`, `fork_probe.py`, `job.forks.json`.

**1. Test B uses replay, not a platform fork.**
Harbor pins the 0.x Daytona client, and whether this account can fork a sandbox at all is the question of test A.
A replay needs only a fresh sandbox: the agent runs the first k recorded commands again, puts the first k recorded steps into the message history, and lets the model go on.
A replay can end in another state than the original run (clocks, random values, downloads).
So the agent hashes the files under the task's working directory after every step, and after each replay it compares its hash with the backbone's hash at the same step.
The share of replays that differ is reported. It says how far test B can be trusted.

**2. The agent is a thin loop of our own (`replay_agent.py`), loaded by Harbor with `-a replay_agent:ReplayAgent`.**
One command block per step, run with `environment.exec` in a new non-interactive bash. The working directory is kept between steps; shell variables are not.
Output cut to 4000 characters, at most 40 steps, at most 4096 new tokens per reply, a stop before the context of 32,768 tokens is full.
The agent also stops itself after 12 minutes, so one long run cannot hold up the job. The chosen tasks took under 8 minutes of agent time in the smoke test.
Harbor still builds the sandbox, enforces the task's time limit, runs the verifier and writes the result.
This loop is not terminus-2. Its pass rates must not be compared with the smoke test's or with a model card.

**3. Tasks.**
From the trial folders of `smoke-1` for the same model, on the container's disk: agent time under 8 minutes, shortest first, up to 2 failed and 2 passed, failed and passed in turn.
The number is also limited by the time left, at 30 minutes per task.
When `smoke-1` left no usable result: the first 2 names of the fixed list, and the summary says so.

**4. Runs per task.**
One plain run, the backbone. Then replays from step 0 and from the steps nearest 25, 50 and 75 percent of the backbone's steps, 4 each.
Step 0 is a fresh run, so it is also the fresh pass rate of this loop on the task.
The replays are ordered round by round (one per task and step, then the next round), so a time limit leaves even counts.

**5. The decisive step.**
Take the pass rates at the steps in order, then the backbone's own outcome (0 or 1) as the last point.
The decisive step is the one after which the pass rate moves most toward the backbone's outcome: the largest drop for a failed backbone, the largest rise for a passed one. Of two equal moves the earlier one counts.

**6. Test A, the platform probe (`fork_probe.py`).**
It uses the Daytona client that Harbor installed (0.x). It calls the client's fork and snapshot methods when they exist, else the REST routes `/sandbox/{id}/fork` and `/sandbox/{id}/snapshot`.
A1: a VM sandbox from the snapshot `daytona-vm-small`, a counter process and a file, 4 forks, checks in each fork. A2: a container sandbox, stop, snapshot, 2 sandboxes from the snapshot, file comparison.
Every refusal is recorded with type, status and message. The probe has 10 minutes, runs beside the model load, and ends before any task sandbox starts.
Not tried: the 2.x client and its v2 API. The key was reported to work on the v0 API only.

**7. Test C, lessons.**
Only when test B ended with at least 20 minutes left.
For each failed backbone the model writes one lesson of at most 80 words from the failed run and the test output.
Then 4 replays from the decisive step with the lesson added to the prompt. They stand beside the 4 replays without it from the same step.

**8. Limits and cleanup.**
`max_hours` 2.4, and the chain's deadline. No run starts in the last 5 minutes; runs still going at the limit are stopped. Each phase writes the summary, so a cut job still reports.
At the end the job deletes sandboxes with its label and the probe's own snapshots, and reports the counts.

**9. Data.**
The summary and STATUS hold task names, counts and times.
The steps files (model replies, commands, outputs), the lessons and all task text stay in the served archive. They never go into git.

## [2026-12-16] How the Harbor smoke test is built, and how jobs chain in one container
**Why it exists.**
Daniel wants to move the weight-learning question from poker to terminal tasks run through Harbor.
The main session asked him: "Want me to run this smoke test on the Azure app memory-arms after tonight's poker run ends, for about 6 to 12 EUR of credit (estimate), or not yet?"
He answered: "Yes, smoke test".
The code lives in this repository for now. A new repository follows if the move is confirmed.
The smoke test trains nothing and is no part of the poker registration.

**What it measures.**
Two numbers per model on 20 fixed tasks of OpenThoughts-TBLite (100 tasks, commit `f075e46`): the base pass rate and the minutes per task on our GPU.
Models, the smaller first: `open-thoughts/OpenThinkerAgent-8B-RL`, then `open-thoughts/OpenThinkerAgent-32B`. Agent: Harbor's terminus-2. Sandboxes: Daytona. Model server: vLLM on the A100, bound to 127.0.0.1.

**1. Pins.**
`harbor[daytona]==0.28.0` (tag v0.28.0, 2026-12-04), `vllm==0.35.0` (2026-12-08; it needs torch 2.14.0, the image has torch 2.14.1 with CUDA 12.6), `uv==0.13.15`, Python 3.12 from uv.
Both models are pinned by their commit hash on Hugging Face (`job.harbor-smoke.json`).

**2. Tasks come from the task set's GitHub tarball, not from `harbor run -d`.**
The container has no git, and Harbor fetches registry tasks with git.
The tarball is the commit that Harbor's registry names for `openthoughts-tblite@2.0`, so the files are the same. Each task runs with `harbor run -p <task folder>`.

**3. The fixed list.**
Rule: the sorted names of the tasks that one sandbox of the account can hold, then every fifth name, the first 20. No randomness.
The per-sandbox maximum is 4 vCPU, 8 GiB memory and 10 GiB disk. No task of the 100 asks for more, so none is left out.
The 20 names are in the job file. The stage computes the rule again from the downloaded task set and stops when the lists differ.

**4. One Harbor process per task, started when the account has room.**
The Daytona account is tier 1: 10 vCPU, 10 GiB memory and 30 GiB disk over all running sandboxes.
The stage reads each task's declared resources. A value that is not declared counts as Daytona's default (1 vCPU, 1 GiB, 3 GiB).
It starts the first waiting task that fits, at most 5 at once. No task's resources are changed.
Reason: Harbor's `-n` is a fixed number and knows no account totals. With one process per task, "no task starts after the limit" is also exact.
For the 20 tasks this gives 4 to 5 sandboxes at once in a simulation.

**5. Settings copied from OpenThoughts-Agent** (`hpc/harbor_yaml/eval/configs/dcagent_eval_config*.yaml`, `docs/EVAL_GUIDE.md`, the model cards).
Context 32,768 tokens, output limit 16,384, proactive summarization threshold 2048, terminal recording off, request timeout 1800 s.
vLLM without a tool-call parser and without a reasoning parser. Timeout multiplier 1.0. No turn limit.
No temperature in the request, so the server uses the model's own generation config: temperature 0.6, top_p 0.95, top_k 20.
Thinking: their config switches it on for base Qwen3 models. The chat template of both models has it on by default, so the stage sends nothing.
Different from the 32B card on purpose: one attempt per task (card: mean of 3), 20 tasks (card: 100), 4 to 5 sandboxes at once (their preset: 32), 2 retries after an infrastructure error (theirs: 10).
Not found: which timeout multiplier the card's numbers used (their config says 1.0, the example command in their guide says 2.0), and any evaluation setting for the 8B RL model (its card says its results are "TBD").

**6. Outcome classes.**
Passed. Agent failure: the reward counts by Harbor's own error table (wrong result, agent timeout, context overflow).
Infrastructure error: every other error, and a failed task where a blocked package fetch shows in the verifier output or in the agent's terminal output. The cause is named in the summary.
Stopped by the time limit. Not started.
Pass rate = passed / (passed + agent failures). The counts of the other classes stand beside it.

**7. Preflight before any model download.**
The key is set. Then two tasks run with the oracle agent on Daytona and go through the same summary code: Harbor's hello-world (its verifier installs packages with apt, curl and uv) and one made-up task with a pip install in the image build and one in the sandbox.
Per model, before the 20 tasks: one direct request to vLLM, then hello-world with terminus-2 and the local model.
Any failure ends the stage with FAILED and the usual last line.

**8. Limits.**
`max_hours` 3 for the stage. The first model has 55 minutes for its tasks. No task starts in the last 10 minutes of a limit, and tasks that still run at the limit are stopped.
Harbor's Daytona environment keeps a sandbox alive while a trial runs (a refresh every 60 s, v0.28.0) and creates it as ephemeral, so Daytona deletes it 15 minutes after Harbor is gone.
After each run the stage also deletes sandboxes that carry this run's label and reports the count. It reports snapshots and deletes none.

**9. The key and the benchmark data.**
The only secret is the env var `DAYTONA_API_KEY`. It is never printed. vLLM, the installs and the downloads do not get it.
Harbor's folders and all raw logs stay in a private folder. The served copies are cleaned of the key and then searched for it. If it is still found, the logs and the archive are not served.
Nothing from the benchmark goes into git. The job file holds 20 task names. A summary holds task names, counts and times.

**10. Jobs chain in one container (`chain.py`).**
A stop of the app wipes /tmp: the Python environments and the 65 GB model. So the container is not stopped between the night's jobs.
`run_on_gpu.sh` now starts `chain.py`. It runs the job of `job.json`, then reads the main branch every 2 minutes and runs a job whose `"id"` it has not run yet, with the code of that commit.
A job runs once, also when it failed. A job file without `"id"` has its stage name as id.
Each job gets its own folder under the served directory, and one STATUS file has a section per job.
The deadline is `"chain_deadline_utc"` of the newest job file, default 2026-12-16 06:45 UTC. After it nothing starts, the last line "all sessions finished" is written, and the file DONE.
Models and Python environments stay on disk between jobs. A model is removed only when another one does not fit.
Not supported: two poker jobs in one chain. The second would mix its traces with the first.

## [2026-12-16] Overnight plan: Harbor smoke test, then tests that copy a live sandbox. Caps and rules
**Who decided.**
Daniel, to the main session, on the night of 2026-12-15 to 2026-12-16.
His words on the plan: "Awesome, let's do it. Start."
His words on how it runs: "don't check in with me now until the test is done", "keep on running till 8 am in the morning or the tasks are complete", "You can spend as much of the Daytona credit as needed".
He also said the earlier models need not be used: the Qwen 4B learner and his own chat model are not part of these tests.

**1. Order.**
Stage `learn` (poker) finishes first; its results are copied and the app is stopped before anything else changes.
Then the smoke test: a preflight on Daytona without a model, then OpenThinkerAgent-8B-RL and OpenThinkerAgent-32B on 20 fixed OpenThoughts-TBLite tasks.
Then the fork tests, as far as the night allows.

**2. Fork tests.**
A fork is a copy of a live sandbox. Daytona offers it for Linux VM sandboxes with memory, and a files-only copy for container sandboxes.
A. Can a real task state be copied: number of copies, seconds per copy, whether a running process survives.
B. Replay from a middle step: at each chosen step of a real run, copy the sandbox, replay the rest M times, record the pass rate per step.
C. Gate for a lesson: from one state, M replays without a lesson and M with it in the prompt.
D and E (a LoRA trained on the decisive steps; several agents that share lessons) get a design only. They do not run this night.

**3. This idea is not ours.**
Branching Policy Optimization (arXiv 2607.14171) forks sandboxes to train agents with reinforcement learning.
HintTrees (arXiv 2612.21469) scores a hint against an unguided replay from the same state.
Two arXiv searches found no work that does this on a commercial sandbox service with Harbor tasks for learning during deployment. That is not an exhaustive search.

**4. Caps.**
Azure: at most 6 A100 hours after stage `learn`, about 27 EUR. The GPU app is stopped by 07:00 UTC on 2026-12-16, earlier when the work is done.
Daytona: tier 1 as it is. No tier upgrade and no card. No money cap from the main session.
If the preflight fails, the GPU app is stopped at once. If a test fails twice in the same way, that test ends and the failure is written down.

**5. Rules.**
No question goes to Daniel during the night. Each choice is recorded here.
Nothing from a benchmark goes into git. Nothing is published. Leftover sandboxes are deleted at the end.
The fork tests are exploratory. Nothing they produce is a registered result.

## [2026-12-15] Exploratory learner run on the 4B model with a perfect-teacher control. Outside the registration
**Status of this run.**
Daniel chose way 3 of the entry below and skipped the plan B gate (his words, relayed by the main session: "alright lets do it").
The registered result stays what it is: the gate stopped plan A.
Every number of this run is exploratory, whatever the referee prints.
Reason: the registration required the gate to pass and a dev stage to choose the config, and neither holds here.
All choices below were fixed before any session of this run existed.

**1. One `sd` config: `lr1.5e-4_m8`.**
Learning rate 1.5e-4, 2 steps per hand, 8 replayed decisions from the last 50 hands.
It is the rate of the source method (ASCENT) with the replay of the design, and it is the only config that has run on the GPU.
There is no credit for a dev stage.
What was known when it was chosen: the one timed session (seed 999, calling station, +2.0 per hand).
Seed 999 is not a reported seed, and no `sd` session on a reported seed existed.
The write-up must still say that the config was picked after one session of it was seen to do well.

**2. Seeds.**
2000 to 2011 against both opponents: the first 12 test seeds.
These are the deals that `none`, `oracle` and the fixed policies played in stage 1, so every comparison is paired.
The swap test uses seeds 3000 to 3011 with 100 frozen hands per cell, as registered.

**3. The control arm `teach`: the same learner with a perfect teacher.**
It shares everything with `sd`: the menu, the adapter (LoRA rank 16 on `down_proj`), the rate, the steps, the replay, the loss and the server code.
One thing differs: where the target comes from.
`sd` takes the target from the frozen model's hindsight pass.
`teach` takes it from a card-reading script for its opponent: 0.9 on the script's letter, the rest spread evenly over the other offered letters.
The student still acts by sampling its own policy. The script only labels the states the student reaches.
The scripts live in `lora_online/scripts.py`, and `headroom.py` plays the same functions:
- Calling station: the big bet when the sampled chance to win at the showdown is above 50%, else check or call. Simulated: +4.35 per hand.
- Fit or fold: raise the button before the flop, one small flop bet, then give up. The big bet with top pair or better. Simulated: +0.70 per hand.

A script reads the hole cards and the board from the prompt. It uses nothing that the model does not see.
What the arm answers: if `teach` comes to play like its script and `sd` does not improve, the weak part is the hindsight target.
If `teach` fails too, the update path (rate, steps, adapter, 200 hands) cannot carry even a good target.
Two fixed arms run on the CPU with 12 seeds each: `script` (the script made for the opponent) and `script_other` (the script made for the other opponent).
They give the control arm's ceiling through the menu and the ideal value of the swap test (simulated: about +1.0).
Runner check: `script` must score above +1.5 against the calling station and above +0.3 against fit or fold. If not, the teacher is wrong: `teach` is not run, `sd` still runs.

**4. What is cut, and why.**
Cap for this stage: 50 EUR (Daniel, relayed). `sd` has priority and runs first, in full.
`teach` runs on 6 seeds (2000 to 2005), not 12. It keeps both opponents and its swap test.
The numbers behind the cut: one `sd` session alone on the GPU took 1041 s against the calling station.
Against fit or fold the estimate is 660 s, because 39% of its hands end before the system decides. Two frozen sessions take about 140 s.
So `sd` in full is about 6.1 A100 hours, and each `teach` seed is about 0.48 hours.
With 6 `teach` seeds the stage is about 9.1 hours of sessions, about 42 EUR with start, copy and stop. A run 12% slower costs about 46 EUR.
With 12 `teach` seeds it would be about 12 hours and 54 EUR, over the cap.
Seeds were cut, not an opponent or the swap, because the control must be able to show opponent-specific play.
One model server runs one session at a time.
A second server would not be faster (one training session already keeps the GPU 86 to 98% busy), and time and memory are measured for one server only.
So no two training sessions share the GPU: about 29 GB of 80 GB are in use.

**5. What is computed, and by which script.**
- `python3 -I referee.py results/phase2`, unedited (SHA-256 `fd3657cf477817255b1d90fd85b7155ed84a6fdeee78ec4f20632906ec27abd7`). The pass rule can be applied as written: the folder then holds the fixed policies and `none` from stage 1 and `sd` with its swap sessions from this run, on the same deals. Its verdict and its exit code are reported with the word "exploratory".
- `python3 -I phase2_tables.py results/phase2 > results-tables/phase2-explore.md`. This is not the referee. It is a second code path that shares no code with it. For `sd` it recomputes the referee's three numbers. For `teach`, which the referee does not judge, it computes the same three numbers on 6 seeds, the difference to `script`, and the share of decisions equal to the script's letter per 50 hands. For both arms it shows the reward per block of 50 hands beside `none` on the same deals. The script was written before any data of this run existed and was exercised on stand-in data in the rehearsal.
- Any number looked at after these two is post hoc and is labelled so.

**6. Where the results go.**
`results/phase2/explore01` (git-ignored), beside `stage01`.
No arm, opponent and seed repeats: stage 1 holds no `sd` session on a seed from 2000 on.

**7. Stop rules.**
- Fail fast, as before: the first CPU session, the model server's self-test, and a model server that is gone after a failed session each stop the stage with a `FAILED:` line. The runner then packs what finished and waits.
- A session that fails twice is skipped together with its swap sessions. The stage goes on.
- A session is killed after 3600 s, three times the longest one measured.
- No new learner starts later than 10 hours after the start line (`max_hours` in `job.json`). The stage then packs and ends with `DONE`. The cut falls on the last `teach` seeds.
- Every hour the runner packs the finished traces, so a copy during the run is not empty.
- For the main session: no `DONE` and no `FAILED` file 10 hours 45 minutes after the start line means the run is stuck. Copy, then stop. At 11.1 hours the cost reaches 50 EUR.

## [2026-12-15] The gate stopped plan A. Plan B's gate fits the credit, its learner stages do not
**Gate result, plan A (Qwen3-4B, float32, 20 seeds).** `referee.py --gate` exit 1: `oracle` minus the best single non-learning policy (`betonce`), mean of both opponents, is -0.04 with a 95% interval of [-0.25, +0.18]. Not above zero: stop.
A second code path (`phase2_tables.py`, `results-tables/phase2-stage1.md`) gives the same numbers. `referee.py --controls` exit 0.
**Why being told does not help** (tables 3 to 5 of that file):
- Told about the calling station, the model does change: it raises in 11% of its decisions, where it raises in 42% untold, and the hands it bets twice or more win 62% of the time, where the untold model's win 48%. But it bets in only 14% of hands, so it gains +0.27 per hand over the untold model, with an interval of [-0.28, +0.83].
- Told about fit or fold, it does not do what the text says. It still bets big, and after a called bet it bets again in 99% of the cases (untold 98%). It scores -0.21 per hand, where "bet once" scores +0.47.
- Told the wrong profile against fit or fold (the calling-station text), it mostly checks and scores +0.12, better than with the right text.
**Plan B model.** `Qwen/Qwen3-14B` exists, is not gated, apache-2.0, 14,768,307,200 parameters. Checked by the main session on the Hugging Face API on 2026-12-15, not by the phase 2 agent.
**Cost of plan B, from the measured times** (4B, float32: 82 ms per decision with the GPU full, 4.9 s per `sd` update; scaled by 3.67 for the parameter count):
- Its gate (72 forward-only sessions and one timed `sd` session): 4.1 to 5.1 A100 hours, 18 to 23 EUR. This fits.
- Its dev and test stages (`sd` with 2 dev configs, `naive`, swap test, 12 seeds): about 47 A100 hours, about 214 EUR. The credit left above the floor after the gate would be about 95 EUR. This does not fit, and the registered cut order has no step left (12 seeds, no `pg`).
- In float32 the 14B weights take 59 GB. A training pass on a full hand probably does not fit beside them on an 80 GB GPU.
So plan B cannot give a valid learner result. Its gate alone can only add a second model to the statement about the told model.
**What is prepared.** `job.json` on main holds the plan B gate: precision probe first (`dtype` auto, one model in memory at a time), 12 seeds, disk check before the download, one server in float32. Its traces must go to their own folder, `results/phase2-planB/`, because the referee refuses two traces for the same arm, opponent and seed.
**Open, for Daniel.** Three ways on, none started:
1. End now and write up the registered result: the gate stopped the 4B model, plan B is not affordable.
2. Run the plan B gate only (18 to 23 EUR). It cannot lead to a learner test.
3. Not registered, exploratory only, and only on his word: run `sd` on the 4B model anyway. The single timed `sd` session (seed 999, calling station, not a registered seed) scored +2.0 per hand over 200 hands, where the told model scores +0.5 and the untold +0.1. One session proves nothing; its standard error is near 1. A run with 12 seeds, both opponents and the swap test costs about 6 A100 hours, about 28 EUR. Its result would be reported as exploratory, beside the registered gate stop.

## [2026-12-15] After the second failed start: own run folders, a safer referee, float32, one more dev rate
All four were decided before any model session ran. None changes the pass rule.

**1. Every session gets its own run folder (cause of the failure).**
The benchmark names a run by its start time in microseconds. In the second start two fixed-policy sessions that started together (`cc`, fit or fold, seeds 2015 and 2016) got the same name, `2026-12-15T12-49-18.333374Z`, and wrote the same trace file. The copied logs show 120 sessions and 119 run names. The referee then died on that file.
Fix: the runner passes `--run-group-id <session name>-try<n>` to the benchmark. After every session it checks that this folder holds a whole trace of the registered length. A session without one is a failed attempt, whatever its exit code.

**2. Referee change for harness safety. Pass rule unchanged.**
`load` now turns a trace it cannot read or parse into INVALID with the file's name, where it used to die with a Python error and no message.
The runner also writes the referee's error output to STATUS, and it packs the traces on any FAILED so that the copy brings the evidence home.
Referee SHA-256 before: `9f800a196dd3dbcd5fee8377212dadecfae5fd5d65797fe5ed32e722e409b563`. After: `fd3657cf477817255b1d90fd85b7155ed84a6fdeee78ec4f20632906ec27abd7`. `python3 -I referee.py --self-check` passes and now covers a broken trace file.

**3. The model runs in float32 with TF32 products.**
The probe of the second start, on the model as loaded: bf16 letter scores differ from float32 ones by up to 0.60 nats (long prompt, an unlikely letter) and by 0.15 and 0.24 on the two less likely letters of the short prompt. The limit fixed before the start was 0.05. TF32 differs from exact float32 by 0.018.
One forward pass of a 733-token prompt: bf16 49 ms, float32 with TF32 77 ms, exact float32 343 ms.
So `job.json` now says `"dtype": "float32"` and the server loads the model in float32 directly. At most 3 servers per GPU.
A fault of the probe itself, found in its own numbers: it cast the model to float32 and back to bf16 in place, which also rounded the rotary position buffers that the model keeps in float32 (the bf16 scores after the round trip differed by 1.95 nats from before). The self-test of that start therefore ran on a slightly damaged model. No model session ran, so no result is affected. The probe now loads its own float32 copy and never casts the working model back.

**4. The dev grid of `sd` gains the rate 1.5e-5.**
The self-test showed that one step at 1.5e-4 cuts the loss on a single decision from 2.04 to 0.41. The rates in the grid came from papers whose loss is a mean over thousands of tokens; ours is a mean over a few single decisions, so the same rate moves the policy much more.
Grid now: (1.5e-4, m 0), (1.5e-4, m 8), (5e-5, m 8), (1.5e-5, m 8). No learner session existed when this was decided.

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
