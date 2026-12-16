# Harbor fork job: replay from a middle step, model open-thoughts/OpenThinkerAgent-8B-RL

Exploratory. The agent is the replay agent of this repository, not terminus-2: its pass rates do not compare with the smoke job.

## Test A: can a live sandbox be copied

| Test | Step | Result | Facts |
|---|---|---|---|
| a1_hot_fork | stopped | refused or failed | error DaytonaBadRequestError, status 400, message Failed to create sandbox: Snapshot daytona-vm-small is not available in region eu |
| a2_cold_copy | create a container sandbox | ok | seconds 0.2 |
| a2_cold_copy | snapshot the stopped sandbox | ok | how create_snapshot, seconds 11.8 |
| a2_cold_copy | sandbox 0 from the snapshot | ok | seconds 3.9, files_same True |
| a2_cold_copy | sandbox 1 from the snapshot | ok | seconds 1.9, files_same True |

## Test B: pass rate of replays from a step of one recorded run

| Task | Recorded run | Steps | Replays from step: passed of measured | Largest change after step |
|---|---|---|---|---|
| acl-permissions-inheritance | passed (done) | 15 | step 0: 3/6 = 0.50 [0.19, 0.81]; step 5: 5/6 = 0.83 [0.44, 0.97]; step 10: 6/6 = 1.00 [0.61, 1.00] | 0 (0.33) |

Replayed state against the recorded hash at the same step: same 12, different 0, not compared 0, different rate 0.0.

## Test C: the same step with and without a lesson

| Task | Step | Without lesson | With lesson | Fisher p |
|---|---|---|---|---|

Runs measured 19, infrastructure errors 0, cut by the time limit 0, not started 0, wall minutes 14.5.
