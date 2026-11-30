# The Live Router: demo

A browser demo that replays real RouterBench queries one at a time through three routers and
shows, live, what each one picks, the reward it sees, its cumulative regret and where it sends
traffic. It has three scenes:

| Scene | What happens | Routers |
|---|---|---|
| I. Learning | no shift | frozen supervised router, LinUCB, discounted LinUCB |
| II. A model breaks (S4) | mid-stream, the frozen router's favourite model fails half of the questions it used to get right | same three |
| III. A model joins (S1) | Yi 34B is held back until mid-stream | LinUCB with a zero prior (today) vs the average-model prior |

**Every number on screen is computed in the browser from RouterBench rows**: each replayed
query's quality and dollar cost for all eleven models, and its features. Nothing is canned.

- Reward: `quality − 10 × cost ÷ cost_scale`, where `cost_scale` is the largest per-query cost
  (as in the study).
- Features: char_wb TF-IDF (2–4-grams) → TruncatedSVD (32) + bias, fit on calibration rows only.
- Frozen router: scikit-learn ridge on every calibration reward, never updated.
- LinUCB: α = 0.3, ridge 1, as in the study. Discounted LinUCB forgets old evidence with
  γ = 0.995 per query (memory ≈ 200 queries; the study used 0.9995 over far longer streams).
- S4 failures are decided per query by a hash of its id, so every router faces the same ones.
- The average-model prior starts the newcomer at the bandit's own average model (weighted by how
  often each model was tried), minus the newcomer's known price, with 20 pseudo-observations.
- Only English prompts are replayed, with instruction boilerplate trimmed and a word filter for
  the classroom.

## Build

From the repo root:

```bash
uv run python demo/build_demo.py
```

This reads `data/raw/routerbench_0shot.pkl`, caches an export in `demo/.cache/` (git-ignored)
and writes **`docs/index.html`**: one self-contained file (about 1 MB) that works offline.
Open it in a browser to check it. Rebuilding is deterministic.

Options: `--refresh` (redo the export), `--rows 1200`, `--gamma 0.995`, `--strength 20`,
`--flip 0.5`, `--target auto` (or a model name), `--newcomer "Yi 34B"`, `--pkl PATH`.

To print each scene's effect on your data (needs Node): `node demo/check_scenes.js`.

## Publish on GitHub Pages

1. Commit `demo/` and `docs/` and push (the repo must be public for free Pages).
2. On GitHub: **Settings → Pages → Build and deployment → Deploy from a branch**, branch
   `main`, folder `/docs`, **Save**.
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
