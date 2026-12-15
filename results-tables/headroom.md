# Headroom: what simple policies win against the two opponents

Computed by `headroom.py`, a stand-alone model of the game with the menu of `docs/design.md`. No model and no GPU.
Big blinds per hand, mean with a 95% interval, and the standard deviation per hand.

| Policy | Kind | Calling station | SD | Fit or fold | SD | Mean of both |
|---|---|---|---|---|---|---|
| cc: always check or call | registered fixed policy | +0.00 ± 0.00 | 1.0 | +0.17 ± 0.00 | 0.8 | +0.08 |
| minraise: always the minimum raise | registered fixed policy | +0.01 ± 0.02 | 4.9 | +0.48 ± 0.01 | 2.0 | +0.24 |
| betonce: one minimum raise, then check or call | registered fixed policy | +0.00 ± 0.01 | 2.0 | +0.47 ± 0.00 | 1.1 | +0.24 |
| always the big raise | blind to cards | +0.04 ± 0.13 | 30.4 | -0.98 ± 0.05 | 11.1 | -0.47 |
| steal the blind, then give up | blind to cards | +0.00 ± 0.01 | 1.5 | +0.50 ± 0.00 | 0.9 | +0.25 |
| steal, one flop bet, then give up | blind to cards | +0.00 ± 0.01 | 2.5 | +0.58 ± 0.00 | 1.1 | +0.29 |
| steal, one flop bet, big bets with top pair or better | reads its cards | +2.55 ± 0.04 | 9.1 | +0.70 ± 0.01 | 3.4 | +1.62 |
| big bet when the chance to win is above 60% | reads its cards | +3.09 ± 0.11 | 9.9 | +0.52 ± 0.05 | 4.4 | +1.81 |
| big bet when the chance to win is above 50% | reads its cards | +4.35 ± 0.16 | 14.3 | +0.45 ± 0.06 | 5.7 | +2.40 |
