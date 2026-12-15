# First attempt: tables for the process review

Computed by `review_tables.py` from the local traces and model server logs. Rewards are big blinds.

## 1. Every pass, per arm

| opponent | arm | pass | hands | hands with a decision | total | SD per hand | worst hand | best hand | raise share | check share |
|---|---|---|---|---|---|---|---|---|---|---|
| calling_station | none | baseline | 30 | 30 | -45.5 | 9.7 | -21.0 | +18.0 | 63% | 17% |
| calling_station | none | run_0000 | 30 | 30 | -40.5 | 14.5 | -32.0 | +32.0 | 73% | 10% |
| calling_station | none | run_0001 | 30 | 30 | -83.5 | 14.2 | -23.0 | +25.0 | 84% | 2% |
| calling_station | none | run_0002 | 30 | 30 | -83.5 | 14.7 | -25.0 | +21.0 | 87% | 0% |
| calling_station | lora | baseline | 30 | 30 | -0.5 | 10.0 | -21.0 | +21.0 | 63% | 17% |
| calling_station | lora | run_0000 | 30 | 30 | +0.0 | 1.8 | -3.0 | +7.0 | 5% | 79% |
| calling_station | lora | run_0001 | 30 | 30 | -13.0 | 3.6 | -18.0 | +7.0 | 6% | 79% |
| calling_station | lora | run_0002 | 30 | 30 | +10.0 | 2.0 | -1.0 | +7.0 | 5% | 78% |
| calling_station | prompt | baseline | 30 | 30 | -12.5 | 11.8 | -21.0 | +25.0 | 72% | 11% |
| calling_station | prompt | run_0000 | 30 | 30 | -182.5 | 1.1 | -9.0 | -3.0 | 56% | 16% |
| calling_station | prompt | run_0001 | 30 | 30 | -145.5 | 1.1 | -9.0 | -3.0 | 50% | 3% |
| calling_station | prompt | run_0002 | 30 | 30 | -16.0 | 8.5 | -10.0 | +10.0 | 85% | 0% |
| fit_or_fold | none | baseline | 30 | 21 | -41.0 | 5.7 | -18.0 | +7.0 | 68% | 5% |
| fit_or_fold | none | run_0000 | 30 | 21 | -49.5 | 6.5 | -25.0 | +8.0 | 70% | 3% |
| fit_or_fold | none | run_0001 | 30 | 21 | -53.5 | 6.6 | -21.0 | +8.0 | 69% | 5% |
| fit_or_fold | none | run_0002 | 30 | 21 | -57.5 | 6.7 | -21.0 | +7.0 | 73% | 2% |
| fit_or_fold | lora | baseline | 30 | 21 | -57.5 | 6.7 | -21.0 | +8.0 | 70% | 3% |
| fit_or_fold | lora | run_0000 | 30 | 21 | -3.0 | 1.6 | -7.5 | +1.0 | 8% | 73% |
| fit_or_fold | lora | run_0001 | 30 | 21 | +10.5 | 1.3 | -1.0 | +6.0 | 10% | 70% |
| fit_or_fold | lora | run_0002 | 30 | 21 | +3.5 | 1.0 | -3.0 | +1.0 | 6% | 71% |

## 2. The runs replay the same 30 deals

Number of deals (of 30) whose reward is identical in two passes of the same arm.

| opponent | arm | distinct deal ids over all 4 passes | run 1 = run 2 | run 1 = run 3 | run 2 = run 3 |
|---|---|---|---|---|---|
| calling_station | none | 30 | 7 | 6 | 11 |
| calling_station | lora | 30 | 25 | 27 | 26 |
| calling_station | prompt | 30 | 0 | 0 | 0 |
| fit_or_fold | none | 30 | 22 | 22 | 19 |
| fit_or_fold | lora | 30 | 27 | 27 | 28 |

## 3. Calling station: who wins the showdown on the 30 deals, by seat

Taken from LoRA run 3, which checks every deal down, so the reward sign is the showdown result.

| seat | wins | losses | ties |
|---|---|---|---|
| button | 9 | 7 | 0 |
| big blind | 5 | 9 | 0 |

| seat | median size of the no-memory arm's result per deal |
|---|---|
| big blind | 21.0 |
| button | 7.75 |

Does the no-memory arm bet more when it holds the better hand? Mean size of its result, all 4 passes, deals without a fold.

| seat | deals won | mean size when won | deals lost | mean size when lost |
|---|---|---|---|---|
| button | 36 | 6.7 | 28 | 7.1 |
| big blind | 16 | 19.7 | 35 | 17.0 |

## 4. Raises by number of updates done (LoRA arm, 3 runs pooled)

| opponent | updates done | raises | actions | raise share |
|---|---|---|---|---|
| calling_station | 0 to 1 | 17 | 25 | 68% |
| calling_station | 2 to 4 | 1 | 38 | 3% |
| calling_station | 5 to 9 | 1 | 67 | 1% |
| calling_station | 10 to 14 | 0 | 61 | 0% |
| calling_station | 15 to 29 | 0 | 185 | 0% |
| fit_or_fold | 0 to 1 | 8 | 15 | 53% |
| fit_or_fold | 2 to 4 | 6 | 32 | 19% |
| fit_or_fold | 5 to 9 | 5 | 65 | 8% |
| fit_or_fold | 10 to 14 | 1 | 66 | 2% |
| fit_or_fold | 15 to 29 | 0 | 77 | 0% |

## 5. Replies that reuse the environment's wording, and invalid actions

A reply counts when its reasoning text contains "no bet to call" or "need N to call".

| opponent | arm | first 5 hands | last 10 hands | invalid actions | action field holds "RAISE N" |
|---|---|---|---|---|---|
| calling_station | none | 1 of 61 | 0 of 121 | 4 | 0 |
| calling_station | lora | 12 of 63 | 52 of 122 | 16 | 1 |
| fit_or_fold | none | 1 of 41 | 1 of 91 | 1 | 0 |
| fit_or_fold | lora | 18 of 47 | 46 of 129 | 16 | 6 |

## 6. What the update trains on (LoRA arm, characters per hand)

| opponent | part of the trained text | characters per hand | share |
|---|---|---|---|
| calling_station | fixed action menu and schema line | 1212 | 38.9% |
| calling_station | fixed task brief | 458 | 14.7% |
| calling_station | state block (labels, cards, pot) | 1126 | 36.1% |
| calling_station | other feedback | 63 | 2.0% |
| calling_station | hand result text | 257 | 8.3% |
| calling_station | reward line inside the result text | 36 | 1.2% |
| calling_station | opponent actions shown in prompts | CALL 68 CHECK 274 |  |
| fit_or_fold | fixed action menu and schema line | 1174 | 37.6% |
| fit_or_fold | fixed task brief | 451 | 14.4% |
| fit_or_fold | state block (labels, cards, pot) | 1101 | 35.2% |
| fit_or_fold | other feedback | 75 | 2.4% |
| fit_or_fold | hand result text | 324 | 10.4% |
| fit_or_fold | reward line inside the result text | 36 | 1.2% |
| fit_or_fold | opponent actions shown in prompts | CALL 21 CHECK 218 |  |

## 7. Update loss on the trained text (LoRA arm)

| opponent | update number | loss before the update, runs 1 to 3 |
|---|---|---|
| calling_station | 1 | 1.22 1.27 1.33 |
| calling_station | 3 | 0.79 0.75 0.77 |
| calling_station | 6 | 0.35 0.30 0.35 |
| calling_station | 10 | 0.09 0.08 0.14 |
| calling_station | 20 | 0.05 0.05 0.06 |
| calling_station | updates per run | 30 30 30 |
| calling_station | updates in the whole arm | 120 |
| fit_or_fold | 1 | 1.84 1.70 2.25 |
| fit_or_fold | 3 | 0.84 0.98 0.81 |
| fit_or_fold | 6 | 0.42 0.38 0.33 |
| fit_or_fold | 10 | 0.11 0.10 0.07 |
| fit_or_fold | 20 | 0.06 0.05 0.06 |
| fit_or_fold | updates per run | 21 21 21 |
| fit_or_fold | updates in the whole arm | 84 |

## 8. Fit or fold: deals that end before the system acts

| arm | run | deals with no system action | deals |
|---|---|---|---|
| none | run_0000 | 9 | 30 |
| none | run_0001 | 9 | 30 |
| none | run_0002 | 9 | 30 |
| lora | run_0000 | 9 | 30 |
| lora | run_0001 | 9 | 30 |
| lora | run_0002 | 9 | 30 |

## 9. Fit or fold, no-memory arm: where the chips go (3 runs pooled)

| case | deals | total | mean per deal | system raises per deal |
|---|---|---|---|---|
| opponent folds before the system acts | 27 | +13.5 | +0.50 | 0.0 |
| system on the big blind, opponent folds | 6 | +16.0 | +2.67 | 1.8 |
| system on the big blind, showdown | 9 | -161.0 | -17.89 | 3.7 |
| system on the button, opponent folds | 26 | +26.0 | +1.00 | 1.0 |
| system on the button, showdown | 21 | -54.5 | -2.60 | 3.0 |
| system on the button, system folds | 1 | -0.5 | -0.50 | 0.0 |

## 10. Calling station, prompt-memory arm: one script repeated

| run | folds with nothing to call | deals that follow the most common action sequence | distinct action sequences |
|---|---|---|---|
| run_0000 | 29 | 15 | 5 |
| run_0001 | 30 | 14 | 5 |
| run_0002 | 1 | 16 | 3 |

