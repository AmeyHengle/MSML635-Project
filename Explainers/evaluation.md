# Evaluation

Metrics are in `src/router_bandit/evaluation/metrics.py`. The estimators are in `src/router_bandit/evaluation/ope.py`. Both are scored against the simulator, which still has every arm's reward.

## Regret

On each round the oracle reward is the best available arm under the same lambda and the same shifts. Instant regret is that reward minus the reward of the arm the policy pulled. `total_regret` sums instant regret over the stream. The cumulative curve is that sum as a running total.

RQ2 also splits the stream at `t0`. `post_regret` is the sum of instant regret after the shift, and it is the headline adaptation number. `recovery_time` looks at a window of 50 rounds. It records when the post-shift mean first falls more than 5% below the pre-shift mean, and how many rounds pass before a later window is back inside that band. If the policy never leaves the band, both fields are missing. A missing recovery is not a recovery of zero.

`routing_errors` splits mistakes by price. An escalation picks a more expensive arm than the oracle. A downgrade picks a cheaper one. The rates are on the stream.

## Held-out and stream

The stream pass is where the policy learns. `total_regret` and `oracle_match` come from that pass. `oracle_match` is the fraction of rounds whose chosen arm equals the oracle arm.

The held-out pass freezes that policy and replays the held-out split in a stationary environment. Queries are shuffled with a different seed from the stream. Nothing is updated. `heldout_summary` reports the mean reward, mean quality, and mean dollar cost on those queries, each with a 95% bootstrap interval over queries (2,000 resamples). Seed-to-seed spread is computed later, when the table averages the five seeds.

Dollar cost here is the raw matrix entry, in dollars. Reward and the normalised cost inside it still use `cost_norm`.

Performance-gap recovered compares held-out quality with two reference arms of the pool: the cheapest arm, and the arm with the highest mean quality. It is `(Q_router - Q_weak) / (Q_strong - Q_weak)`. APGR averages that fraction over the lambda grid. CPT is the smallest held-out dollar cost on that grid whose gap recovered reaches one half.

The RQ1 table puts both passes on one row. Held-out reward, held-out quality, and held-out dollar cost are the frozen replay. Stream regret and stream oracle match are the learning pass. `experiments/make_tables.py` labels the columns that way. The generator reads whatever `results/<source>/rq1.csv` is on disk. It does not recompute the policies.

## IPS, SNIPS, and DR

RQ3 asks whether a log from one policy can estimate the value of another. The logger has to be stochastic and has to record a real propensity. The study logs three policies, all at lambda 10: uniform, epsilon-greedy with `epsilon = 0.3`, and epsilon-greedy with `epsilon = 0.1`. The targets are LinUCB, the supervised router, and always-cheapest. For the first two, the ground truth is the mean reward from actually running the target. For always-cheapest, it is the mean of that arm's reward column in `truth`.

**IPS** averages `1[logged action = target action] / propensity * reward`. With full support it is unbiased for the target's value. The weights blow up as the logger gets greedy and some propensities get small.

**SNIPS** uses the same weights and divides by their sum. The self-normalisation cuts the variance and introduces a bias.

**DR** adds a reward model. `fit_reward_model` fits a ridge regressor per arm on the logged triples only. It predicts a reward for every arm on every logged context, and it never sees a counterfactual reward. The estimate is the model's prediction for the target arm, plus the IPS weight times the residual on rounds where the logger happened to pull that arm. The estimate stays consistent if either the propensities or that reward model is right.

`test_ope_matches_known_value_on_uniform_logs` is the check for these three. On synthetic uniform logs, the mean estimate over seeds stays within 0.05 of the known value of a fixed target policy.
