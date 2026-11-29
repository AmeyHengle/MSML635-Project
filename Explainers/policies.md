# Policies

Every router implements `select` and `update` (`src/router_bandit/policies/base.py`). `select(t, context, available)` returns the chosen arm and the probability the policy assigned to that arm. `update` receives the single reward from `step`. `run_policy` is what calls both, so the experiment loop does not special-case a bandit, a classifier, or a fixed arm.

`loggable` means the propensity has a closed form, which inverse propensity scoring needs. LinUCB is a deterministic argmax, so its propensity is 1 and it cannot be a logging policy. That is why RQ3 runs its own loggers.

The study set is built in `experiments/common.py`. Context dimension is 33: 32 TF-IDF components plus an intercept. Ridge defaults to 1.

## What each policy does

**Oracle** reads `env.truth` and pulls the best available arm. It is the regret baseline. It sees rewards the other policies do not.

**Supervised (ridge)** fits one ridge regressor per arm on the calibration split, using every arm's reward on every calibration query. The hypothesis matches LinUCB, so the comparison is about feedback. The study uses the ridge variant. A gradient-boosting option exists and is not in the reported set.

**Zero Router** ignores the query. On the calibration means it keeps the arms on the non-decreasing convex hull of cost against quality, and mixes two hull arms to hit a target cost. The comparison row targets the oracle's mean normalised spend at the current lambda. RQ1 also sweeps that hull. The hull curve is marked `frontier` and is kept out of the comparison tables.

**Always cheapest** and **always premium** pull the lowest and highest mean-dollar arms. **Random** is uniform over the arms available that round.

**Epsilon-greedy** (`epsilon = 0.1`) keeps a per-arm linear model. With probability `epsilon` it draws uniformly. Otherwise it takes the greedy arm. The propensity is exact: `epsilon / |A|` plus `1 - epsilon` when the chosen arm is the greedy one.

**LinUCB** (`alpha = 0.3`) is disjoint LinUCB. Each arm has a ridge regression of reward on context. The score is `theta · x + alpha * sqrt(x' A^{-1} x)`. The inverse is maintained with the Sherman-Morrison update, which touches only the pulled arm.

**LinTS** (`v = 0.2`) draws a coefficient vector from each arm's posterior and acts greedily on the draw. The study does not turn on the Monte Carlo propensity estimate, so LinTS is not used as a logger.

**PILOT-style** is LinUCB with two additions from PILOT. The posterior starts at a ridge fit of the calibration rewards, held with one pseudo-count of strength across the whole calibration split. `select` then refuses an arm whose mean cost would push cumulative spend above `pace * (t + 1)`, where `pace` is the oracle's mean spend at this lambda. If every arm would break the pace, it takes the cheapest available arm. It prices arms with the calibration mean costs, not with the query's cost vector.

**Cascade** is separate from `run_policy`. It tries models from cheap to expensive and stops when a judge accepts the answer, so one query can cost several pulls. Judge error rates are 0, 0.1, and 0.2. It is scored on the full quality and cost matrices.

## Per-round discount

`DiscountedLinUCB` (`alpha = 0.3`, `gamma = 0.9995`) is the non-stationary LinUCB used in RQ1 and RQ2. The update follows the Russac recursion and leaves the ridge in place.

Each `update` ages every arm that already has an observation by the rounds since the previous update, `elapsed = t - last_t`, and then adds the new observation on the chosen arm only. The first update does not age. `reset` clears `last_t`.

For an arm that already has data, aging is

```
V <- gamma**elapsed * V + (1 - gamma**elapsed) * ridge * I
b <- gamma**elapsed * b
```

The chosen arm then adds `x x'` to `V` and `reward * x` to `b`. An arm with no observations is still `ridge * I`. Aging that prior does nothing, so those arms are left alone. After the Gram changes, each touched arm's inverse is recomputed. At 33 dimensions that is one inverse per touched arm per round.

`gamma = 1` skips this path and calls the LinUCB Sherman-Morrison update, so the two policies match action for action.

Idle arms fade on the round clock, including rounds when they were not pulled. On the full stream the shift is at round 12,745. At `gamma = 0.9995`, `gamma**12745` is about 0.0017, so a pre-shift observation keeps almost none of its weight. The committed D-LinUCB rows discounted only the pulled arm, once per pull, and left an arm the policy had stopped pulling on its pre-shift fit.
