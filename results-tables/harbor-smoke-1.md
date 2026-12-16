# Harbor smoke job: two agent models on 20 fixed OpenThoughts-TBLite tasks

Exploratory. Agent terminus-2, one attempt per task, sandboxes on Daytona tier 1.

| Model | Passed of measured | Agent failures | Infrastructure errors | Cut or not started | Minutes per task | Tokens out per second | 100 tasks: hours, EUR |
|---|---|---|---|---|---|---|---|
| otagent-32b | 10/18 = 0.56 [0.34, 0.75] | 8 {'AgentTimeoutError': 6, 'wrong result': 2} | 2 | 0 | 14.19 | 38.7 | 7.0, 32 |
| otagent-8b-rl | 5/14 = 0.36 [0.16, 0.61] | 9 {'AgentTimeoutError': 8, 'wrong result': 1} | 2 | 4 | 9.21 | 187.5 | 5.7, 26 |

| Task | otagent-32b | otagent-8b-rl |
|---|---|---|
| acl-permissions-inheritance | passed | agent failure (wrong result) |
| auth_token_race_condition | passed | passed |
| bloom-filter-cache-penetration-prevention | passed | agent failure (AgentTimeoutError) |
| build-merkle-tree-cli-sha512 | agent failure (AgentTimeoutError) | agent failure (AgentTimeoutError) |
| container-registry-optimization | agent failure (AgentTimeoutError) | agent failure (AgentTimeoutError) |
| cryptographic-protocol-verifier | passed | agent failure (AgentTimeoutError) |
| etl_checkpoint_resume_bug | agent failure (wrong result) | passed |
| git-repo-forensics | infrastructure error (blocked fetch in agent steps) | infrastructure error (blocked fetch in agent steps) |
| image-tile-identification | passed | infrastructure error (blocked fetch in agent steps) |
| jsonl-aggregator | passed | passed |
| mech-system | agent failure (AgentTimeoutError) | agent failure (AgentTimeoutError) |
| multi-server-configuration | passed | passed |
| pandas-etl | passed | passed |
| pgn-chess-repair-puzzles | agent failure (AgentTimeoutError) | stopped by the time limit |
| publisher-market-analysis-v2 | passed | stopped by the time limit |
| reverse-engineer-stack-vm | infrastructure error (blocked fetch in agent steps) | agent failure (AgentTimeoutError) |
| schedule-vacation | agent failure (AgentTimeoutError) | agent failure (AgentTimeoutError) |
| sign-vector-game | agent failure (wrong result) | not started |
| supply-chain-fulfillment | passed | not started |
| todos-api | agent failure (AgentTimeoutError) | agent failure (AgentTimeoutError) |
