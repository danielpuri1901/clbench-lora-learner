# Held actions

Actions that wait for Daniel. Nothing here is sent or posted without his word.

## Draft: note to the benchmark authors about the gain interval (not sent)
Found 2026-12-15 during the research gate. Daniel decides whether to send it, and where.
- The stateless baseline runs once per task and system (paper, appendix B.1).
- The five rollouts permute the same deals. They are not independent samples of the cards.
- In the poker table the error of the gain equals the error of the reward, so baseline noise is not in it.
- With a sampled policy at temperature 0.7 our no-memory arm moved between -0.5 and -57.5 big blinds per 30 hands over five baseline passes.
Suggested fix to propose: several baseline passes, independent seeds per rollout, and a paired interval over deals.
