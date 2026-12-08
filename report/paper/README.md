# Paper source

The submitted paper, `MSML635_Final_Paper.pdf`, in the ACL format. `main.tex` compiles with pdfLaTeX and BibTeX, locally or after uploading this folder to Overleaf.

- `sections/`: one file per section; `main.tex` inputs them in order.
- `tables/` and the `fig_*.pdf` figures are generated from `results/full` by `scripts/build_assets.py`. The other figures are copied from `results/full/figures`.
- `figures/architecture.tex`: the TikZ pipeline diagram (Figure 2).

Rebuild the tables and figures from the repository root, then compile:

```bash
uv run python report/paper/scripts/build_assets.py --results results/full --out report/paper
cd report/paper && latexmk -pdf main.tex
```
