# Data

RouterBench is one row per query. Each of the eleven models contributes a quality in `[0, 1]`, a dollar cost, and a response. `src/router_bandit/data/loaders.py` reads the 0-shot pickle or the parquet fixture, drops the response text, and coerces quality and cost to floats. `eval_name` is folded into a benchmark family. MT-Bench is removed because it is too small to split. Evals the RouterBench paper does not name are kept and flagged with `is_documented`.

`build` stores dense matrices. Columns follow `src/router_bandit/data/registry.py`, ordered from cheapest mean cost to most expensive: Mistral-7B through GPT-4. `cost_scale` is the maximum dollar cost in the matrix. `cost_norm` divides every cost by that scale, so one lambda means the same thing on every query:

```
reward = quality - lambda * cost_norm
```

The stream hands out `cost_norm`. The environment multiplies by lambda when it scores the pulled arm. Dollar cost stays on the matrix for the tables. The study's reference lambda is 10. RQ1 also sweeps `0, 1, 2, 5, 10, 15, 20, 30, 50` (`configs/rq1.yaml`). The whole corpus is loaded once, so calibration, stream, and held-out share one `cost_scale`.

## Three splits

`src/router_bandit/data/splits.py` cuts indices by family. The default fractions are 15% calibration, 70% stream, and 15% held-out. The three sets are disjoint and cover every remaining row. The study builds the split once, with seed 0.

Calibration is the only split the feature reducer and the full-information supervised router may see. The stream is what the bandit replays. Held-out is frozen for the final score and is never used to fit or update a policy.

Families are uneven (MMLU is a large share of the rows, MBPP a small one), so the cut is stratified. A family with fewer than three rows goes entirely into the stream.

## TF-IDF and MiniLM

Both backends implement the same rule. Fit on the calibration texts, then transform every row. Fitting on the stream would put the post-shift query mix into the features.

TF-IDF (`TfidfSvdBackend` in `src/router_bandit/data/features.py`) builds character n-grams of length 2–4 and reduces them with truncated SVD. Character n-grams keep the Chinese-language tail of `eval_name` from collapsing under word tokenisation. There is no PyTorch step. The frozen configs (`configs/rq1.yaml`, `rq2.yaml`, `rq3.yaml`) select this backend at 32 components, after the fixture ablation. The stream appends a constant 1, so a linear policy sees 33 dimensions.

MiniLM (`SentenceTransformerBackend`) encodes prompts with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, caches that matrix under `data/cache/`, and fits PCA on the calibration rows only. Encoding needs `uv sync --extra embed`. The cache key is the model, the clipping length, and a digest of the texts. PCA is applied afterwards, so several widths can share one encoding. The study does not use this backend for the reported run.
