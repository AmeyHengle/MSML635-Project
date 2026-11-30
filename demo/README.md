# The Live Router: demo

A browser demo that replays real RouterBench queries one at a time through three routers and
shows, live, what each one picks, the reward it sees, its cumulative regret and where it sends
traffic. It has three scenes:

| Scene | What happens | Routers |
|---|---|---|
| I. Learning | no shift | frozen supervised router, LinUCB, discounted LinUCB |
| II. A model breaks (S4) | from mid-stream, the frozen router's favourite model fails four in five of the questions it used to get right | same three |
| III. A model joins (S1) | Yi 34B is held back until mid-stream | LinUCB with a zero prior (today) vs the average-model prior |

**Every number on screen is computed in the browser from RouterBench rows**: each replayed
query's quality and dollar cost for all eleven models, and its features. Nothing is canned.

- Reward: `quality − 10 × cost ÷ cost_scale`, where `cost_scale` is the largest per-query cost
  (as in the study).
- Features: char_wb TF-IDF (2–4-grams) → TruncatedSVD (32) + bias, fit on calibration rows only.
- Frozen router: scikit-learn ridge on every calibration reward, never updated.
- LinUCB: α = 0.3, ridge 1, as in the study.
- Discounted LinUCB uses the study's forgetting rule: after every query, each model's evidence
  is down-weighted by γ, which keeps its estimate but widens its uncertainty, so models the
  router stopped trying get tried again. γ = 0.997 per query (memory ≈ 330 queries; the study
  used 0.9995 over its far longer stream).
- S4 failures are decided per query by a hash of its id, so every router faces the same ones.
  The 80% failure rate costs the frozen router about as much per query as S4 did in the study.
- The average-model prior starts the newcomer at the bandit's own average model (weighted by how
  often each model was tried), minus the newcomer's known price, with 20 pseudo-observations.
- Replay order: the 1,200 queries play in order 12, the most typical of 41 orders (the export's
  own and 40 shuffles): the one closest to the median on every scene's key numbers. The story
  holds in most orders. In 34 of 41, discounted LinUCB relies on the model that breaks and then
  moves off it; in 28 of 41, the zero prior ignores Yi 34B while the average-model prior uses it.
- Each query is shown as the routers saw it, trimmed for the screen: instruction boilerplate
  removed, HellaSwag's WikiHow tags turned into prose, and for GSM8K's few-shot prompts the
  final question rather than the worked examples. Only English prompts are replayed, with a
  word filter for the classroom.

## Build

From the repo root:

```bash
uv run python demo/build_demo.py
```

This reads `data/raw/routerbench_0shot.pkl`, caches an export in `demo/.cache/` (git-ignored)
and writes **`docs/index.html`**: one self-contained file (about 1 MB) that works offline.
Open it in a browser to check it. It also prints two sample queries per task family. The export
is redone automatically when `export_demo_data.py` has changed; rebuilding is deterministic.

Options: `--refresh` (redo the export), `--rows 1200`, `--gamma 0.997`, `--strength 20`,
`--flip 0.8`, `--target auto` (or a model name), `--newcomer "Yi 34B"`, `--order 12`,
`--pkl PATH`.

Checks (need Node), run after a build:

- `node demo/check_scenes.js` prints each scene's regret and the traffic share of the model
  that breaks or joins.
- `node demo/pick_order.js` re-runs the choice of replay order and prints the rebuild command.

## Publish on GitHub Pages

1. Commit `demo/` and `docs/` and push (the repo must be public for free Pages).
2. On GitHub: **Settings → Pages → Build and deployment → Deploy from a branch**, pick the
   branch you pushed, folder `/docs`, **Save**.
3. After a minute or two it is live at `https://<owner>.github.io/<repo>/`.

## Controls

`Space` play/pause · `← →` step (`Shift` for 10) · `T` jump to the shift · `R` show the rewards
the routers never see · `1 2 3` scenes · `+ −` speed · `P` toggle the pause at the shift ·
`F` full screen. The timeline at the top can be clicked or dragged.

## Files

| File | Role |
|---|---|
| `build_demo.py` | one command: export → payload → `docs/index.html` |
| `export_demo_data.py` | RouterBench pickle → features, splits, calibration and stream rows |
| `sim.js` | the routers, the shifts and the bookkeeping; runs in the page and in Node |
| `template.html` | the page: layout, chart, table, captions, controls |
| `check_scenes.js` | optional: prints each scene's effect from the built payload |
| `pick_order.js` | optional: finds the most typical replay order |
