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

# Exploratory run after the gate stop

The registered result is the gate stop above. These arms ran afterwards, on Daniel's word, outside the registration.
`sd` is the hindsight learner with one config fixed in advance. `teach` is the same learner with a card-reading script as its teacher.

## 7. The scripts played directly, through the menu

| arm | opponent | seeds | mean reward, all 200 hands | SD per hand |
|---|---|---|---|---|
| script | calling_station | 12 | +3.75 | 14.0 |
| script | fit_or_fold | 12 | +0.69 | 3.3 |
| script_other | calling_station | 12 | +2.14 | 8.9 |
| script_other | fit_or_fold | 12 | +0.33 | 5.7 |
| script minus script_other | mean of both opponents | 12 | +0.99 [+0.82, +1.16] |  |

`script` plays the script made for its opponent, `script_other` the one made for the other opponent.
Their difference is what a perfect opponent-specific learner could show in the swap test.

## 8. `sd`: 12 seeds (2000 to 2011)

| number | mean and 95% t interval over seeds | 95% bootstrap interval over seeds |
|---|---|---|
| sd minus betonce (best single non-learning policy), mean of both opponents, hands 101 to 200 | -0.64 [-0.96, -0.33] | [-0.90, -0.37] |
| sd minus none, calling_station, hands 101 to 200 | +0.01 [-0.71, +0.74] | [-0.55, +0.68] |
| sd minus none, fit_or_fold, hands 101 to 200 | -0.76 [-1.06, -0.47] | [-1.04, -0.54] |
| sd minus script, calling_station, hands 101 to 200 | -3.91 [-4.63, -3.18] | [-4.44, -3.24] |
| sd minus script, fit_or_fold, hands 101 to 200 | -1.57 [-1.77, -1.37] | [-1.74, -1.40] |
| sd swap test: frozen adapters, own opponent minus other opponent | -0.23 [-0.58, +0.11] | [-0.54, +0.06] |

| frozen adapter trained on | played against | mean reward, 100 hands |
|---|---|---|
| calling_station | calling_station | +0.09 |
| calling_station | fit_or_fold | -0.11 |
| fit_or_fold | calling_station | +0.38 |
| fit_or_fold | fit_or_fold | -0.29 |

| opponent | hands | sd mean reward | none mean reward, same deals | A | B | C | D |
|---|---|---|---|---|---|---|---|
| calling_station | 1 to 50 | -0.96 | -0.54 | 0% | 48% | 10% | 42% |
| calling_station | 51 to 100 | -0.90 | -0.34 | 0% | 47% | 10% | 43% |
| calling_station | 101 to 150 | +0.83 | +0.53 | 0% | 50% | 11% | 40% |
| calling_station | 151 to 200 | -0.75 | -0.48 | 0% | 52% | 10% | 38% |
| fit_or_fold | 1 to 50 | -0.53 | -0.27 | 0% | 67% | 7% | 26% |
| fit_or_fold | 51 to 100 | -0.53 | -0.28 | 0% | 58% | 8% | 33% |
| fit_or_fold | 101 to 150 | -0.66 | -0.04 | 0% | 62% | 9% | 29% |
| fit_or_fold | 151 to 200 | -1.33 | -0.43 | 0% | 63% | 6% | 31% |

Invalid actions in the sd training sessions: 0. Updates per session: 161 on average.

## 9. `teach`: 6 seeds (2000 to 2005)

| number | mean and 95% t interval over seeds | 95% bootstrap interval over seeds |
|---|---|---|
| teach minus betonce (best single non-learning policy), mean of both opponents, hands 101 to 200 | +0.67 [-0.02, +1.36] | [+0.16, +1.12] |
| teach minus none, calling_station, hands 101 to 200 | +1.14 [+0.62, +1.66] | [+0.79, +1.50] |
| teach minus none, fit_or_fold, hands 101 to 200 | +0.58 [+0.09, +1.07] | [+0.24, +0.91] |
| teach minus script, calling_station, hands 101 to 200 | -2.20 [-3.59, -0.81] | [-3.14, -1.24] |
| teach minus script, fit_or_fold, hands 101 to 200 | -0.14 [-0.27, -0.01] | [-0.23, -0.04] |
| teach swap test: frozen adapters, own opponent minus other opponent | +0.82 [+0.25, +1.38] | [+0.44, +1.18] |

| frozen adapter trained on | played against | mean reward, 100 hands |
|---|---|---|
| calling_station | calling_station | +2.08 |
| calling_station | fit_or_fold | -0.18 |
| fit_or_fold | calling_station | +0.90 |
| fit_or_fold | fit_or_fold | +0.28 |

| opponent | hands | teach mean reward | none mean reward, same deals | A | B | C | D |
|---|---|---|---|---|---|---|---|
| calling_station | 1 to 50 | -1.11 | -0.88 | 1% | 49% | 5% | 45% |
| calling_station | 51 to 100 | +0.83 | -0.10 | 0% | 54% | 5% | 41% |
| calling_station | 101 to 150 | +2.12 | +0.38 | 0% | 50% | 5% | 44% |
| calling_station | 151 to 200 | +0.60 | +0.07 | 1% | 51% | 6% | 42% |
| fit_or_fold | 1 to 50 | +0.45 | -0.22 | 1% | 35% | 47% | 17% |
| fit_or_fold | 51 to 100 | +0.42 | -0.42 | 2% | 34% | 48% | 16% |
| fit_or_fold | 101 to 150 | +0.52 | +0.06 | 1% | 33% | 50% | 15% |
| fit_or_fold | 151 to 200 | +0.15 | -0.55 | 1% | 33% | 53% | 13% |

Invalid actions in the teach training sessions: 0. Updates per session: 159 on average.

Share of the student's decisions that are the script's letter. The target puts 90% on that letter.

| opponent | hands 1 to 50 | hands 51 to 100 | hands 101 to 150 | hands 151 to 200 |
|---|---|---|---|---|
| calling_station | 49% | 58% | 65% | 64% |
| fit_or_fold | 60% | 70% | 72% | 74% |

| frozen adapter trained on | played against | share equal to the script for the played opponent |
|---|---|---|
| calling_station | calling_station | 64% |
| calling_station | fit_or_fold | 34% |
| fit_or_fold | calling_station | 42% |
| fit_or_fold | fit_or_fold | 74% |

