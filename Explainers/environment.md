# Environment

`BanditEnv` (`src/router_bandit/envs/bandit_env.py`) replays a stream and is where the feedback restriction is enforced.

A policy sees `context(t)` and `available_actions(t)`. It then calls `step(t, action)`. `step` returns a `StepResult` with three scalars for the arm that was pulled: reward, quality, and cost. The reward is `quality - lambda * cost_norm` after that round's shift has been applied. The other arms' outcomes are not in the return value.

`env.truth` is a different object, `EnvTruth`. It exposes the reward of every arm at round `t`, the full reward matrix, and the oracle action and oracle reward. Unavailable arms are scored as `-inf`, so they cannot win the argmax. `src/router_bandit/evaluation/runner.py` reads `truth` only after `select` has returned. The oracle baseline is constructed from `truth`. The runner calls `step` and passes that scalar into `update`. The policy is never handed `truth`.

`run_policy` is the replay loop. `update=True` feeds `step`'s reward back into the policy. The held-out pass calls the same loop with `reset=False` and `update=False`: the policy keeps what it learned on the stream and does not learn from held-out queries.

## S1–S4

RQ2 places one change at `t0`, halfway through the stream, and includes a stationary control, `S0-stationary`. The scenarios live in `src/router_bandit/envs/shifts.py`. Schedules are assembled in `src/router_bandit/evaluation/shift_calibration.py`.

S2 and S4 use the strengths frozen in `configs/rq2.yaml`. Those were chosen on the fixture. The shocked arm is the one the supervised router selects most often on the seed-0 stationary stream: arm 4, `zero-one-ai/Yi-34B-Chat`. RQ2 recomputes how often that shock flips the router on the source it is actually replaying. S1 and S3 are fixed in code.

**S1. A new model joins.** The arm the per-query oracle uses most often at lambda 10 stays out of `available_actions` until `t0`, then enters the pool. The policy never sees an arm the registry has not released.

**S2. A model's price changes.** From `t0`, the shocked arm's cost is multiplied by 5. Changes stack if more than one is scheduled. The multiplier is the smallest point on the fixture grid that moved the supervised router off that arm on at least 25% of the post-shift queries.

**S3. The query mix shifts.** This is an ordering of the stream split, built before replay. Rounds before `t0` follow the empirical family frequencies. Rounds from `t0` on are drawn without replacement using weights mbpp 3, gsm8k 3, and arc 1. A family left out of that map has weight 0 after the shift. The underlying quality and cost matrices are unchanged.

**S4. A model degrades silently.** RouterBench stores a fixed quality for each query and model, so this failure is synthesised. From `t0`, a mask sets the shocked arm's quality to 0 on a fraction `severity` of rounds. The frozen severity is 1, which forces a failure on every post-shift round for that arm. The mask is drawn once, before any pull, so a different sequence of actions does not change which rounds fail. That mask is a modelling choice: the logged benchmark does not contain a silent degradation.
