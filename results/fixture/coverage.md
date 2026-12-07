# Coverage check: fixture

| Check | Status | Detail |
|---|---|---|
| meta.json | PASS | current |
| rq1: stationary | PASS | 14 policies x 9 lambdas x 5 seeds = 630 rows, plus the hull sweep |
| rq2: shifts | PASS | 6 policies x 5 scenarios x 5 seeds |
| rq3: off-policy evaluation | PASS | 3 loggers x 6 targets x 3 estimators x 5 seeds |
| report tables | PASS | 8 in results/fixture/tables |
| figures | PASS | 6 in results/fixture/figures |
| onboarding: onboarding | PASS | 1155 runs |
| onboarding: onboarding_policies | PASS | 1760 runs |
| feature ablation | PASS | winner tfidf d=32; frozen tfidf d=32 |
