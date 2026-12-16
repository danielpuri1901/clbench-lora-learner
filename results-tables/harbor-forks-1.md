# Harbor fork job: replay from a middle step, model open-thoughts/OpenThinkerAgent-32B

Exploratory. The agent is the replay agent of this repository, not terminus-2: its pass rates do not compare with the smoke job.

## Test A: can a live sandbox be copied

| Test | Step | Result | Facts |
|---|---|---|---|
| a1_hot_fork | stopped | refused or failed | error DaytonaBadRequestError, status 400, message Failed to create sandbox: Snapshot daytona-vm-small is not available in region eu |
| a2_cold_copy | create a container sandbox | ok | seconds 0.2 |
| a2_cold_copy | snapshot the stopped sandbox | ok | how create_snapshot, seconds 11.9 |
| a2_cold_copy | sandbox 0 from the snapshot | ok | seconds 4.0, files_same True |
| a2_cold_copy | sandbox 1 from the snapshot | ok | seconds 1.5, files_same True |

## Test B: pass rate of replays from a step of one recorded run

| Task | Recorded run | Steps | Replays from step: passed of measured | Largest change after step |
|---|---|---|---|---|
| etl_checkpoint_resume_bug | agent failure (done) | 14 | step 0: 1/8 = 0.12 [0.02, 0.47]; step 5: 0/8 = 0.00 [0.00, 0.32]; step 9: 0/8 = 0.00 [0.00, 0.32] | 0 (-0.12) |
| jsonl-aggregator | passed (done) | 5 | step 0: 8/8 = 1.00 [0.68, 1.00]; step 2: 8/8 = 1.00 [0.68, 1.00]; step 3: 8/8 = 1.00 [0.68, 1.00] | None (None) |
| sign-vector-game | passed (done) | 16 | step 0: 2/8 = 0.25 [0.07, 0.59]; step 5: 3/8 = 0.38 [0.14, 0.69]; step 11: 7/7 = 1.00 [0.65, 1.00] | 5 (0.62) |
| acl-permissions-inheritance | passed (done) | 2 | step 0: 8/8 = 1.00 [0.68, 1.00]; step 1: 8/8 = 1.00 [0.68, 1.00] | None (None) |

Replayed state against the recorded hash at the same step: same 56, different 0, not compared 0, different rate 0.0.

## Test C: the same step with and without a lesson

| Task | Step | Without lesson | With lesson | Fisher p |
|---|---|---|---|---|
| etl_checkpoint_resume_bug | 0 | 1/8 = 0.12 [0.02, 0.47] | 2/8 = 0.25 [0.07, 0.59] | 1.000 |

Runs measured 99, infrastructure errors 1, cut by the time limit 0, not started 0, wall minutes 132.1.
