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

| System | Schedule | Mean gain per hand | Note |
|---|---|---|---|
| Prompt memory (`icl`), vLLM fp16 | 5 hands x 3 runs | -7.3 big blinds | 2026-12-14. Too few hands to show learning |
| LoRA memory (`lora_online`), 4-bit | 5 hands x 3 runs | -0.6 big blinds | 2026-12-14. 20 updates, 0 errors. Update loss 0.931 to 0.733 |
| LoRA memory (`lora_online`), 4-bit, Kaggle T4 | 30 hands x 3 runs | +0.07 big blinds | 2026-12-14. Gain per run: -2.5, +3.5, +5.5 (total over 30 hands). 120 updates, 0 errors. Update loss 0.484 to 0.371 |

The 30-hand gain is positive but not separable from zero: mean +2.2 per run, standard error about 2.4.
The first two rows are inside noise too: one poker hand can move a run by tens of big blinds, and each run has 5 hands.
The two rows also use different inference stacks, so compare each system with its own no-memory baseline only.
What the runs do show: both systems complete the benchmark on a free T4, and the adapter update lowers loss on the hand it trained on.
