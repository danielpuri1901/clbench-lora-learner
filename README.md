# clbench-lora-learner

A system for [Continual Learning Bench](https://github.com/pgasawa/continual-learning-bench) that stores experience in LoRA weights, not in the prompt.

The benchmark measures gain: reward with memory minus reward without memory, on the same task sequence.
Its published systems all keep memory as text (full history, notes, memory stores).
This repo tests the other option on a small open model (Qwen3-4B on one free Kaggle T4).

## How it works

1. Inside one instance (one poker hand) the turns stay in the prompt.
2. When the instance ends, the model server trains the LoRA adapter on that instance. The loss is on the environment's text (prompts and feedback), not on the model's own replies.
3. The prompt is emptied. The next instance sees only what the weights kept.
4. A reset puts the adapter back to its start state. The benchmark uses this for its no-memory baseline.

## Files

| File | What it is |
|---|---|
| `model_server.py` | The model with its adapter. HTTP calls: `/generate`, `/update`, `/reset` |
| `lora_online/` | The benchmark system. Copy it to `src/systems/lora_online/` in the benchmark |
| `test_system.py` | Test of the system against a fake model server |
| `build_notebook.py` | Writes the Kaggle notebook from the files above |
| `run_on_gpu.sh` | Runs the three memory arms (none, prompt, lora) on one GPU machine and serves the logs over HTTP |
| `notebooks/lora-online-poker.ipynb` | Kaggle run of this system on the poker quick test |
| `notebooks/icl-baseline-poker.ipynb` | Kaggle run of the benchmark's prompt-memory system with the same model through vLLM |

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

### Earlier runs (Kaggle T4, 2026-12-14)

| System | Schedule | Mean gain per hand | Note |
|---|---|---|---|
| Prompt memory (`icl`), vLLM fp16, history capped at 8,000 tokens | 5 hands x 3 runs | -7.3 big blinds | Too few hands |
| LoRA memory, 4-bit | 5 hands x 3 runs | -0.6 big blinds | 20 updates, update loss 0.931 to 0.733 |
| LoRA memory, 4-bit | 30 hands x 3 runs | +0.07 big blinds | Run totals -1.0, +5.0, +7.0. 120 updates, update loss 0.484 to 0.371 |

These rows use different inference stacks and older code, so compare each only with its own baseline.
