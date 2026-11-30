"""Export a slice of RouterBench for the live-router demo.

Usually run through ``demo/build_demo.py``. On its own, from the repo root:

    uv run python demo/export_demo_data.py --out demo/.cache/demo_export.json

The JSON holds the eleven models, every calibration row (features, quality, cost) and a
random slice of stream rows (task family, features, quality, cost, and the prompt's
first and last 700 characters, so the page can show the query of a few-shot prompt).
It follows the study's pipeline:

* MT-Bench is dropped, and so is any row with a missing score or cost;
* prompts stored as a list of turns are joined with newlines;
* calibration 15% / stream 70% / held-out 15%, stratified by task family;
* features: char_wb TF-IDF (2-4-grams, max 100k features, min_df 2,
  sublinear tf), reduced by TruncatedSVD to 32 components (seed 0), fit on
  calibration rows only;
* the cost scale is the largest per-query cost, so the demo's reward is
  quality - lambda * cost / scale.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "demo-export-v3"
ROOT = Path(__file__).resolve().parent.parent

MODELS = [
    "WizardLM/WizardLM-13B-V1.2",
    "claude-instant-v1",
    "claude-v1",
    "claude-v2",
    "gpt-3.5-turbo-1106",
    "gpt-4-1106-preview",
    "meta/code-llama-instruct-34b-chat",
    "meta/llama-2-70b-chat",
    "mistralai/mistral-7b-chat",
    "mistralai/mixtral-8x7b-chat",
    "zero-one-ai/Yi-34B-Chat",
]
COST_SUFFIX = "|total_cost"
SPLIT = (0.15, 0.70, 0.15)  # calibration, stream, held-out
TFIDF = {
    "analyzer": "char_wb",
    "ngram_range": (2, 4),
    "max_features": 100_000,
    "min_df": 2,
    "sublinear_tf": True,
    "strip_accents": None,
    "lowercase": True,
}
SVD_DIM = 32
TEXT_CHARS = 700


def parse_prompt(value: object) -> str:
    """RouterBench stores prompts as a list of turns, or as the repr of one."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(str(v) for v in value)
    text = str(value)
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
        if isinstance(parsed, (list, tuple)):
            return "\n".join(str(v) for v in parsed)
        return str(parsed)
    return text


def family_of(eval_name: object) -> str:
    e = str(eval_name).lower()
    words = re.sub(r"[^a-z0-9]+", " ", e)
    if "mmlu" in e:
        return "MMLU"
    if "hellaswag" in e:
        return "HellaSwag"
    if "winogrande" in e:
        return "Winogrande"
    if re.search(r"\barc\b", words):
        return "ARC"
    if "gsm8k" in e or "grade school math" in words:
        return "GSM8K"
    if "mbpp" in e:
        return "MBPP"
    if "mt bench" in words or "mtbench" in e:
        return "MT-Bench"
    return "Other"


def _sig(v: float, digits: int = 4) -> float:
    return float(f"{float(v):.{digits}g}")


def stratified_split(families: np.ndarray, seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    cal, stream, held = [], [], []
    for fam in sorted(set(families)):
        idx = np.flatnonzero(families == fam)
        rng.shuffle(idx)
        n_cal = round(SPLIT[0] * len(idx))
        n_held = round(SPLIT[2] * len(idx))
        cal.append(idx[:n_cal])
        held.append(idx[n_cal : n_cal + n_held])
        stream.append(idx[n_cal + n_held :])
    return tuple(np.sort(np.concatenate(p)) for p in (cal, stream, held))


def run_export(pkl: Path, out: Path, stream_rows: int = 3000, seed: int = 0) -> dict:
    """Read the RouterBench pickle and write the demo export. Returns its metadata."""
    from sklearn import __version__ as sk_version
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    t_start = time.time()
    pkl = Path(pkl)
    if not pkl.exists():
        raise SystemExit(
            f"Cannot find {pkl}. Pass --pkl with the path to routerbench_0shot.pkl."
        )
    df = pd.read_pickle(pkl)
    print(f"loaded {pkl}: {len(df):,} rows, {df.shape[1]} columns")

    missing = [
        m for m in MODELS if m not in df.columns or m + COST_SUFFIX not in df.columns
    ]
    if missing:
        raise SystemExit(f"Model columns missing from the pickle: {missing}")
    for col in ("prompt", "eval_name"):
        if col not in df.columns:
            raise SystemExit(f"Column '{col}' is missing from the pickle.")

    cost_cols = [m + COST_SUFFIX for m in MODELS]
    quality = (
        df[MODELS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    )
    cost = (
        df[cost_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    )
    family = np.array([family_of(e) for e in df["eval_name"]], dtype=object)
    finite = np.isfinite(quality).all(axis=1) & np.isfinite(cost).all(axis=1)
    keep = (family != "MT-Bench") & finite
    dropped = int((~keep).sum())
    print(f"kept {int(keep.sum()):,} rows (dropped {dropped:,}: MT-Bench or missing)")

    quality = np.clip(quality[keep], 0.0, 1.0)
    cost = np.clip(cost[keep], 0.0, None)
    family = family[keep]
    sub = df.loc[keep]
    prompts = [parse_prompt(p) for p in sub["prompt"]]
    eval_names = [str(e) for e in sub["eval_name"]]
    if "sample_id" in sub.columns:
        ids = [str(s) for s in sub["sample_id"]]
    else:
        ids = [str(i) for i in sub.index]
    cost_scale = float(cost.max())

    cal, stream, held = stratified_split(family, seed)
    sizes = (
        f"calibration {len(cal):,} | stream {len(stream):,} | held-out {len(held):,}"
    )
    print(f"splits: {sizes}")

    vec = TfidfVectorizer(**TFIDF)
    svd = TruncatedSVD(n_components=SVD_DIM, random_state=0)
    svd.fit(vec.fit_transform([prompts[i] for i in cal]))
    explained = float(svd.explained_variance_ratio_.sum())
    vocab = len(vec.vocabulary_)
    print(f"features: vocabulary {vocab:,}, explained variance {explained:.3f}")

    rng = np.random.default_rng(seed + 1)
    pick = rng.permutation(stream)[: min(stream_rows, len(stream))]
    x_cal = svd.transform(vec.transform([prompts[i] for i in cal]))
    x_str = svd.transform(vec.transform([prompts[i] for i in pick]))

    def fam_counts(index: np.ndarray) -> dict:
        names, counts = np.unique(family[index], return_counts=True)
        return {str(n): int(c) for n, c in zip(names, counts, strict=True)}

    tfidf_meta = {k: (list(v) if isinstance(v, tuple) else v) for k, v in TFIDF.items()}
    meta = {
        "version": VERSION,
        "source": pkl.name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "rows_total": int(keep.sum()),
        "rows": {"calibration": len(cal), "stream": len(stream), "heldout": len(held)},
        "families_all": fam_counts(np.arange(len(family))),
        "families_stream_export": fam_counts(pick),
        "cost_scale": cost_scale,
        "features": {
            "tfidf": tfidf_meta,
            "svd_dim": SVD_DIM,
            "explained_variance": round(explained, 4),
        },
        "versions": {
            "sklearn": sk_version,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }

    def stream_row(k: int, i: int) -> dict:
        row = {
            "id": ids[i],
            "eval": eval_names[i],
            "family": str(family[i]),
            "text": prompts[i][:TEXT_CHARS],
            "x": [round(float(v), 4) for v in x_str[k]],
            "q": [round(float(v), 4) for v in quality[i]],
            "c": [_sig(v) for v in cost[i]],
        }
        if len(prompts[i]) > TEXT_CHARS:
            # few-shot prompts (GSM8K) put the query last, after worked examples
            row["tail"] = prompts[i][-TEXT_CHARS:]
        return row

    export = {
        "meta": meta,
        "models": MODELS,
        "calibration": {
            "x": [[round(float(v), 4) for v in row] for row in x_cal],
            "q": [[round(float(v), 4) for v in row] for row in quality[cal]],
            "c": [[_sig(v) for v in row] for row in cost[cal]],
        },
        "stream": [stream_row(k, i) for k, i in enumerate(pick)],
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(export, fh, ensure_ascii=False, separators=(",", ":"))
    size_mb = out.stat().st_size / 1e6
    took = time.time() - t_start
    print(
        f"cost scale ${cost_scale:.5f} | wrote {out} ({size_mb:.1f} MB) in {took:.0f}s"
    )
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Export a slice of RouterBench for the demo."
    )
    ap.add_argument(
        "--pkl", default=str(ROOT / "data" / "raw" / "routerbench_0shot.pkl")
    )
    ap.add_argument("--out", default=str(ROOT / "demo" / ".cache" / "demo_export.json"))
    ap.add_argument("--stream-rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_export(Path(args.pkl), Path(args.out), args.stream_rows, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
