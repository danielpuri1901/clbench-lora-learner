# Ledger

Append-only, newest first. Entry format: `## [YYYY-MM-DD] type | title`, then What, Why, Cost, Next.

## [2026-12-15] review | Process review and failure analysis of the first attempt
What: read the first attempt's code, traces, server logs and the benchmark's opponent code. Wrote `docs/process-review.md`. `review_tables.py` writes the tables to `results-tables/first-attempt-review.md`.
Result: the update trains a predictor of the environment's text and has no reward term, so the collapse was fixed by design. The LoRA arm equals the fixed policy "always check or call". All runs replay the same 30 deals. The no-memory loss against the calling station is card luck on those deals. "84 updates" is explained: 9 deals per pass end before the system acts.
Why: Phase 1, deliverable 1.
Cost: 0 EUR. No GPU.
Next: research reports, then the design.
