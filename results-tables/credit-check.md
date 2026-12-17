# Do cheap credit signals point at the move that mattered?

Computed by `credit_check.py` from the saved hands of the learner `sd` (12 sessions per opponent). 400 deals per decision.
A gap under 0.2 big blinds counts as no difference. Intervals are 95%, from the spread between sessions.

| | Calling station | Fit or fold |
|---|---|---|
| Hands | 2400 | 1465 |
| Real result per hand, chips | -4.4 ± 5.3 | -15.9 ± 5.3 |
| Check of the truth: predicted minus real, at the first move | +5.7 ± 5.1 | +1.3 ± 5.4 |
| Check of the truth: predicted minus real, at the river | +4.5 ± 6.8 | +1.1 ± 4.0 |
| Moves that were the best option | 47% ± 2 (n=9588) | 41% ± 4 (n=4985) |
| **Good or bad move? Right direction, coin = 50%** |  |  |
| always the same answer: "good move" | 60% ± 2 (n=3063) | 49% ± 5 (n=1618) |
| outcome of the hand | 54% ± 4 (n=3063) | 52% ± 4 (n=1618) |
| progress with a perfect critic | 78% ± 1 (n=3063) | 71% ± 2 (n=1618) |
| ceiling: one half of the deals against the other | 96% ± 1 (n=3063) | 99% ± 1 (n=1618) |
| **Which of 4 moves was the worst mistake, in lost hands? Random = 25%** |  |  |
| outcome of the hand (same credit for all 4) | 25% by design | 25% by design |
| progress with a perfect critic | 36% ± 4 (n=1034) | 31% ± 6 (n=565) |
| always blame the first move | 40% ± 3 (n=1034) | 49% ± 6 (n=565) |
| always blame the second move | 16% ± 2 (n=1034) | 6% ± 1 (n=565) |
| always blame the third move | 24% ± 3 (n=1034) | 34% ± 7 (n=565) |
| always blame the last move | 20% ± 3 (n=1034) | 12% ± 2 (n=565) |
| ceiling: one half of the deals against the other | 80% ± 2 (n=1034) | 90% ± 3 (n=565) |
| **Which move does progress blame, in the same hands?** |  |  |
| the first move | 29% ± 3 (n=1034) | 27% ± 5 (n=565) |
| the second move | 10% ± 2 (n=1034) | 29% ± 6 (n=565) |
| the third move | 8% ± 2 (n=1034) | 9% ± 3 (n=565) |
| the last move | 53% ± 3 (n=1034) | 35% ± 4 (n=565) |
