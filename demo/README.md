# Live router demo

A one-page browser demo, published at
[ameyhengle.github.io/MSML635-Project](https://ameyhengle.github.io/MSML635-Project/). It replays
1,200 real RouterBench queries through three routers: the frozen supervised router, LinUCB and
discounted LinUCB. Pick a scenario and press play:

| Scenario | What changes halfway |
|---|---|
| No shift | nothing; watch the bandits learn from one reward per query |
| A model fails | the frozen router's favourite model (Yi 34B) silently starts answering wrong |
| A new model joins | Yi 34B is unavailable until halfway |

Two charts show cumulative regret and the share of traffic each router sends to Yi 34B. Every
number is computed in the browser from RouterBench rows (`sim.js`), with the paper's reward,
quality − 10 × cost ÷ the largest per-query cost, and the paper's features and routers. To fit a
short replay, the failure is sharper than in the paper (80% of right answers fail) and discounted
LinUCB forgets faster (γ = 0.997).

## Build

From the repository root:

```bash
uv run python demo/build_demo.py --reuse-page   # new template or sim.js; no download needed
uv run python demo/build_demo.py                # from scratch; needs data/raw/routerbench_0shot.pkl
```

Both write **`docs/index.html`**, one self-contained file (about 1 MB) that also works offline.
`--reuse-page` takes the data already embedded in that file. A build from scratch exports the
replay rows from the RouterBench pickle into `demo/.cache/` (git-ignored); rebuilding is
deterministic. Options: `--rows 1200`, `--gamma 0.997`, `--flip 0.8`, `--target auto`,
`--newcomer "Yi 34B"`, `--order 12`, `--pkl PATH`, `--refresh`.

Optional checks (need Node), after a build: `node demo/check_scenes.js` prints each scenario's
regret and traffic shares; `node demo/pick_order.js` re-runs the choice of replay order.

GitHub Pages serves `docs/` from `main` (**Settings → Pages → Deploy from a branch → main,
/docs**).

## Files

| File | Role |
|---|---|
| `build_demo.py` | export → payload → `docs/index.html` |
| `export_demo_data.py` | RouterBench pickle → features, splits, calibration and replay rows |
| `sim.js` | the routers, the shifts and the bookkeeping; runs in the page and in Node |
| `template.html` | the page: scenario buttons, playback, two charts |
| `check_scenes.js`, `pick_order.js` | optional checks |
