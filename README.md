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
| `notebooks/lora-online-poker.ipynb` | Kaggle run of this system on the poker quick test |
| `notebooks/icl-baseline-poker.ipynb` | Kaggle run of the benchmark's prompt-memory system with the same model through vLLM |

## Results

| System | Schedule | Mean gain per hand | Note |
|---|---|---|---|
| Prompt memory (`icl`), vLLM fp16 | 5 hands x 3 runs | -7.3 big blinds | 2026-12-14. Too few hands to show learning |
