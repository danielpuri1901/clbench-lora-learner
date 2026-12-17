# clbench-lora-learner

A system for [Continual Learning Bench](https://github.com/pgasawa/continual-learning-bench) that stores experience in LoRA weights, not in the prompt.

The benchmark measures gain: reward with memory minus reward without memory, on the same task sequence.
Its published systems all keep memory as text (full history, notes, memory stores).
This repo tests the other option on a small open model (Qwen3-4B on one free Kaggle T4).

## How the first attempt worked

The code of the first attempt is at commit `5b5283a`. The files at the head of `main` are the second attempt.

1. Inside one instance (one poker hand) the turns stay in the prompt.
2. When the instance ends, the model server trains the LoRA adapter on that instance. The loss is on the environment's text (prompts and feedback), not on the model's own replies.
3. The prompt is emptied. The next instance sees only what the weights kept.
4. A reset puts the adapter back to its start state. The benchmark uses this for its no-memory baseline.

## Files (second attempt)

| File | What it is |
|---|---|
| `docs/design.md` | The pre-registration: hypothesis, arms, seeds, the one number and its pass rule |
| `referee.py` | The frozen script that turns traces into the verdict. `python3 -I referee.py --self-check` |
| `model_server.py` | The model with one LoRA adapter. It scores a menu of actions and runs the three update rules. HTTP calls: `/score`, `/learn`, `/reset`, `/expect` |
| `lora_online/` | The benchmark system: nine registered arms and three exploratory ones (`teach`, `script`, `script_other`). `scripts.py` holds two card-reading scripts, one for each opponent. Copy the folder to `src/systems/lora_online/` in the benchmark |
| `run_stage.py`, `job.json`, `run_on_gpu.sh` | Run one stage of the design in a GPU container and serve the results over HTTP. `python3 run_stage.py --dry-run` prints the plan |
| `chain.py` | Runs the job of `job.json`, then every job with a new id that appears on the main branch, in one container. `python3 chain.py --self-check` |
| `harbor_stage.py`, `job.harbor-smoke.json` | A smoke test for a possible move to terminal tasks: two open models on 20 fixed OpenThoughts-TBLite tasks through Harbor, with Daytona sandboxes. Not part of the poker work. `python3 harbor_stage.py --self-check` |
| `forks_stage.py`, `replay_agent.py`, `fork_probe.py`, `job.forks.json` | Exploratory: replay agent runs from a middle step to find the step that decided the outcome, and test a lesson from that state. `python3 forks_stage.py --self-check`, `python3 replay_agent.py --self-check` |
| `kaggle_notebook_stage.py`, `job.seal.json` | Runs a private Kaggle notebook on this GPU: a QUICK run, then seeds until the hour limit, with uploads to a private Kaggle dataset. The status page shows only fixed texts and numbers the job lists. Not part of the poker work. `python3 kaggle_notebook_stage.py --self-check` |
| `fetch_results.py` | Copies the served results to a local folder before the container is stopped |
| `test_system.py` | Checks of the system, the plan, the copier and the contract with the referee, against a fake model server |
| `headroom.py` | A stand-alone model of the game. It shows what simple policies win against the two opponents (`results-tables/headroom.md`) |
| `phase2_tables.py` | Tables from the second attempt's slim traces, by a code path that shares nothing with the referee (`results-tables/phase2-stage1.md`). It also holds the tables of the exploratory run |
| `review_tables.py` | Computes the tables of the process review from the first attempt's local traces |
| `build_notebook.py`, `notebooks/` | Kaggle tooling of the first attempt. Not used by the second attempt |

## Status

The results below are from the first attempt (2026-12-14 and 2026-12-15).
A review on 2026-12-15 found that several verdicts in this file do not hold. See [`docs/process-review.md`](docs/process-review.md).

- All runs replay the same 30 deals. "3 runs" is one sample, and no interval was computed.
- The no-memory loss against the calling station is card luck on those deals, not a result of raising into a caller.
- "+45 big blinds per 30 hands" is not the best possible result. It is a fixed reference for the benchmark's regret curve.
- The LoRA arm is the fixed policy "always check or call". The update had no term for better play.

A second attempt is designed in [`docs/design.md`](docs/design.md).
Its first stage ran on 2026-12-15 and its registered gate said stop: Qwen3-4B, told about its opponent, does not beat the best single fixed policy (-0.04 big blinds per hand, 95% interval -0.25 to +0.18, 20 seeds).
That gate stop is the registered result of the second attempt. See `results-tables/phase2-stage1.md`.

After the gate stop Daniel chose to run the learner on the same model anyway.
This run is exploratory. It is outside the registration, and nothing it shows is a registered result.
It has one learner arm (`sd`, one config fixed in advance, 12 seeds) and one control arm (`teach`, 6 seeds).
The control arm is the same learner, but its training target comes from a card-reading script that is known to win.
It answers one question: when the learner does not improve, is the target weak or the update?
The rules of the run are the newest entry of [`docs/DECISIONS.md`](docs/DECISIONS.md). The run is prepared and has not started. See `docs/STATE.md`.

## Results

### Three kinds of memory, one model (Azure A100, 2026-12-14)

Same model (Qwen3-4B, 4-bit), same model server, same 30 poker hands against the calling-station opponent, 3 runs per arm.
Totals are in big blinds per 30 hands.

| Memory between hands | Run totals | Mean | Spread per hand | Actions |
|---|---|---|---|---|
| none | -40.5, -83.5, -83.5 | -69 | 14 | raise 73 to 86%, check 0 to 9% |
| prompt (all earlier hands, up to 34,553 tokens) | -182.5, -145.5, -16.0 | -115 | 1 in two runs, 9 in one | raise 50 to 85%, fold 27 to 31% in two runs |
| LoRA (one update per hand, empty prompt) | 0.0, -13.0, +10.0 | -1 | 2 to 4 | check 77 to 79%, raise 3 to 5% |

The three no-memory baselines (the same procedure, one per arm) gave -45.5, -0.5 and -12.5.

What this shows:

- Each kind of memory changes how the model plays, and in the same way across runs.
- With LoRA memory the model almost stops raising. Pots stay small and the result stays near zero.
- With prompt memory the model fell into "raise, then fold" in two of three runs and lost about 6 big blinds on every hand.
- The base model loses against this opponent, because it raises into a player who always calls.

What this does not show:

- That LoRA memory learned the opponent. Passive play suits a calling station, so a collapse into passive play gives the same numbers.
  The test that separates the two is an opponent where passive play loses (the benchmark's fit-or-fold opponent). Not run yet.
- A gain by the benchmark's own metric. Gain compares each arm with its own 30-hand baseline, and that baseline alone moves by tens of big blinds
  (-45.5 against -0.5 for the same procedure). Per-arm gains were -23.7 (none, true value 0), -102.2 (prompt), -0.5 (LoRA).

### Second opponent: fit-or-fold (Azure A100, 2026-12-15)

This run tests whether LoRA memory adapts to the opponent or only changes the model in one fixed way.
Same setup, 30 hands, 3 runs per arm, opponent `fit_or_fold`.
The benchmark's best possible result against this opponent is +45 big blinds per 30 hands.

| Memory between hands | Run totals | Mean | Spread per hand | Actions |
|---|---|---|---|---|
| none | -49.5, -53.5, -57.5 | -54 | 6 to 7 | raise 68 to 73%, check 1 to 4% |
| LoRA | -3.0, +10.5, +3.5 | +4 | 1 to 2 | check 69 to 72%, raise 5 to 9% |

The two no-memory baselines gave -41.0 and -57.5.
The benchmark's gain for the LoRA arm is +61.2, and for the none arm -12.5 (true value 0).

Raises per hand in the LoRA runs:

| Run | Hands 1 to 8 (raises / actions) | Hands 9 to 30 |
|---|---|---|
| 1 | 1/2, 3/4, 0/4, 0/4, 0/4, 0/4, 0/4, 3/7 | 0 of 52 |
| 2 | 1/3, 1/2, 1/3, 2/4, 1/2, 0/4, 1/5, 1/5 | 0 of 55 |
| 3 | 1/2, 1/2, 1/4, 1/3, 0/4, 0/4, 0/4, 0/4 | 1 of 60 |

Verdict: LoRA memory does not adapt to the opponent.
It stops raising after 2 to 8 updates and never starts again, against both opponents.
The same passive play appears whoever the opponent is, so it is a collapse to one behaviour (mode collapse), not a learned answer.
The result is still better than no memory, because the base model loses about 50 big blinds per 30 hands with its raises and passive play loses almost nothing.
It stays far below the +45 that a player who learned this opponent would reach.

The large positive gain is real money saved, but it comes from "stop doing the losing thing", not from "learn the opponent".
A fair next baseline is a fixed rule that always checks or calls: if it scores the same as LoRA memory, the memory adds nothing.

### Earlier runs (Kaggle T4, 2026-12-14)

| System | Schedule | Mean gain per hand | Note |
|---|---|---|---|
| Prompt memory (`icl`), vLLM fp16, history capped at 8,000 tokens | 5 hands x 3 runs | -7.3 big blinds | Too few hands |
| LoRA memory, 4-bit | 5 hands x 3 runs | -0.6 big blinds | 20 updates, update loss 0.931 to 0.733 |
| LoRA memory, 4-bit | 30 hands x 3 runs | +0.07 big blinds | Run totals -1.0, +5.0, +7.0. 120 updates, update loss 0.484 to 0.371 |

These rows use different inference stacks and older code, so compare each only with its own baseline.
