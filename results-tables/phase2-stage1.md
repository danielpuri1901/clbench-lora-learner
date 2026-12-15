# Phase 2, stage 1: the gate, cross-checked

Computed by `phase2_tables.py` from the slim traces, without `referee.py`. Seeds 2000 to 2019, 20 sessions per arm and opponent. Rewards are big blinds per hand.

## 1. Reward per arm

| arm | opponent | mean, all 200 hands | mean, hands 101 to 200 | SD per hand | worst hand | best hand |
|---|---|---|---|---|---|---|
| cc | calling_station | -0.044 | -0.014 | 0.98 | -1.0 | +1.0 |
| cc | fit_or_fold | +0.158 | +0.171 | 0.81 | -1.0 | +1.0 |
| minraise | calling_station | -0.219 | -0.070 | 4.89 | -5.0 | +5.0 |
| minraise | fit_or_fold | +0.477 | +0.454 | 1.99 | -5.0 | +5.0 |
| betonce | calling_station | -0.087 | -0.028 | 1.95 | -2.0 | +2.0 |
| betonce | fit_or_fold | +0.478 | +0.468 | 1.07 | -2.0 | +2.0 |
| none | calling_station | +0.094 | +0.304 | 13.47 | -31.0 | +31.0 |
| none | fit_or_fold | -0.168 | -0.155 | 5.28 | -31.0 | +23.0 |
| oracle | calling_station | +0.531 | +0.577 | 6.23 | -23.0 | +23.0 |
| oracle | fit_or_fold | -0.179 | -0.213 | 5.09 | -31.0 | +31.0 |
| oracle_other | calling_station | +0.048 | +0.467 | 13.57 | -31.0 | +31.0 |
| oracle_other | fit_or_fold | +0.140 | +0.124 | 2.72 | -23.0 | +23.0 |

## 2. The gate number, by a second code path

| policy | mean of both opponents, hands 101 to 200 |
|---|---|
| cc | +0.079 |
| minraise | +0.192 |
| betonce | +0.220 |
| none | +0.074 |
| oracle | +0.181 |
| oracle_other | +0.295 |

| difference | mean and 95% t interval over seeds | 95% bootstrap interval over seeds |
|---|---|---|
| oracle minus betonce (best single non-learning policy), mean of both opponents | -0.04 [-0.25, +0.18] | [-0.24, +0.16] |
| oracle minus none, calling_station | +0.27 [-0.28, +0.83] | [-0.24, +0.78] |
| oracle minus none, fit_or_fold | -0.06 [-0.22, +0.11] | [-0.21, +0.09] |
| oracle_other minus betonce (best single non-learning policy), mean of both opponents | +0.08 [-0.23, +0.38] | [-0.19, +0.36] |
| oracle_other minus none, calling_station | +0.16 [-0.16, +0.49] | [-0.14, +0.45] |
| oracle_other minus none, fit_or_fold | +0.28 [+0.10, +0.46] | [+0.12, +0.45] |
| oracle minus oracle_other, mean of both opponents | -0.11 [-0.40, +0.17] | [-0.39, +0.14] |

## 3. What each arm does: share of menu choices, all 200 hands

A fold, B check or call, C minimum raise, D minimum raise plus half the pot.

| arm | opponent | decisions | A | B | C | D | raise share: preflop / flop / turn / river |
|---|---|---|---|---|---|---|---|
| cc | calling_station | 16000 | 0.0% | 100.0% | 0.0% | 0.0% | 0% / 0% / 0% / 0% |
| cc | fit_or_fold | 9776 | 0.0% | 100.0% | 0.0% | 0.0% | 0% / 0% / 0% / 0% |
| minraise | calling_station | 16000 | 0.0% | 0.0% | 100.0% | 0.0% | 100% / 100% / 100% / 100% |
| minraise | fit_or_fold | 4410 | 0.0% | 0.0% | 100.0% | 0.0% | 100% / 100% / 100% / 100% |
| betonce | calling_station | 16000 | 0.0% | 75.0% | 25.0% | 0.0% | 100% / 0% / 0% / 0% |
| betonce | fit_or_fold | 5162 | 0.0% | 52.7% | 47.3% | 0.0% | 100% / 0% / 0% / 0% |
| none | calling_station | 16000 | 0.0% | 58.2% | 11.6% | 30.3% | 40% / 35% / 46% / 46% |
| none | fit_or_fold | 9376 | 0.0% | 85.0% | 5.1% | 9.9% | 15% / 16% / 15% / 13% |
| oracle | calling_station | 16000 | 0.0% | 88.5% | 2.0% | 9.4% | 5% / 12% / 15% / 15% |
| oracle | fit_or_fold | 9161 | 0.0% | 82.4% | 7.0% | 10.6% | 16% / 20% / 15% / 19% |
| oracle_other | calling_station | 16000 | 0.0% | 54.0% | 13.1% | 32.9% | 38% / 44% / 49% / 53% |
| oracle_other | fit_or_fold | 9683 | 0.0% | 96.2% | 0.8% | 3.0% | 2% / 5% / 4% / 4% |

## 4. Does the model bet its good hands? Calling station only

The calling station never folds, so every hand is shown down and a card-blind bettor wins half of its bets.
Hands are grouped by how many raises the system made. "Won" is the share of hands with a positive reward.

| arm | hands with | hands | won | mean reward | mean stake |
|---|---|---|---|---|---|
| none | 0 raises | 2120 | 44% | -0.07 | 0.96 |
| none | 1 raise | 73 | 40% | -0.30 | 1.92 |
| none | 2 or more raises | 1807 | 48% | +0.31 | 18.68 |
| oracle | 0 raises | 3340 | 43% | -0.10 | 0.95 |
| oracle | 1 raise | 90 | 51% | +0.10 | 1.97 |
| oracle | 2 or more raises | 570 | 62% | +4.29 | 14.52 |
| oracle_other | 0 raises | 1791 | 43% | -0.10 | 0.96 |
| oracle_other | 1 raise | 245 | 47% | -0.01 | 1.88 |
| oracle_other | 2 or more raises | 1964 | 48% | +0.19 | 18.45 |

## 5. After a bet was called: does the model bet again? Fit or fold only

Fit or fold never folds once it has called after the flop. A second bet without a strong hand loses chips.

| arm | bets after the flop that were called | followed by another bet on the next street | share |
|---|---|---|---|
| none | 514 | 503 | 98% |
| oracle | 567 | 560 | 99% |
| oracle_other | 169 | 163 | 96% |

## 6. The one timed learner session (`sd`, lr1.5e-4_m8, calling_station, seed 999, not a registered seed)

| hands | mean reward | decisions | B | C | D | invalid actions in the session |
|---|---|---|---|---|---|---|
| 1 to 50 | +0.58 | 200 | 42% | 10% | 47% | 0 |
| 51 to 100 | +2.60 | 200 | 40% | 12% | 48% | 0 |
| 101 to 150 | +1.96 | 200 | 46% | 10% | 43% | 0 |
| 151 to 200 | +2.78 | 200 | 56% | 8% | 35% | 0 |

