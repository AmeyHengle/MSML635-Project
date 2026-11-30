"""Build the live-router demo page from RouterBench.

From the repo root:

    uv run python demo/build_demo.py            # export, payload, docs/index.html
    uv run python demo/build_demo.py --refresh  # redo the export from the pickle

Steps:

1. export   demo/export_demo_data.py turns the RouterBench pickle into
            demo/.cache/demo_export.json (skipped when it exists, unless --refresh).
2. payload  fit the frozen supervised router (scikit-learn ridge on every
            calibration reward), the calibration second moments used by the
            average-model prior, and each model's mean price; pick the replayed
            stream rows (English prompts only).
3. page     embed the payload and demo/sim.js into demo/template.html, giving
            docs/index.html: one self-contained file, offline or on GitHub Pages.

The page computes every pick, reward and regret in the browser from those rows.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

LAMBDA = 10.0
PRETTY = {
    "WizardLM/WizardLM-13B-V1.2": "WizardLM 13B",
    "claude-instant-v1": "Claude Instant",
    "claude-v1": "Claude 1",
    "claude-v2": "Claude 2",
    "gpt-3.5-turbo-1106": "GPT-3.5 Turbo",
    "gpt-4-1106-preview": "GPT-4 Turbo",
    "meta/code-llama-instruct-34b-chat": "Code Llama 34B",
    "meta/llama-2-70b-chat": "Llama 2 70B",
    "mistralai/mistral-7b-chat": "Mistral 7B",
    "mistralai/mixtral-8x7b-chat": "Mixtral 8x7B",
    "zero-one-ai/Yi-34B-Chat": "Yi 34B",
}
FAMILY_LABEL = {
    "MMLU": "MMLU · knowledge",
    "HellaSwag": "HellaSwag · commonsense",
    "GSM8K": "GSM8K · math",
    "MBPP": "MBPP · code",
    "Winogrande": "Winogrande · commonsense",
    "ARC": "ARC · science",
    "Other": "Other",
}
BOILERPLATE = [
    (
        r"^the following (are|is) (a )?multiple choice questions?"
        r"(\s*\(with answers\))?( about [^.\n]*)?\.?"
    ),
    r"^please answer with the letter of the correct answer\.?",
    r"^instructions:.*?(\n|$)",
    r"^answer the following (multiple choice )?question[^.\n]*[.:]",
]
# A classroom demo: skip prompts with words an audience shouldn't meet on a projector.
BLOCK = re.compile(
    r"\b(sex|sexual|porn|rape|nude|naked|fuck|shit|bitch|nigg|faggot|cunt|whore|slut"
    r"|kill yourself|suicide)\w*",
    re.IGNORECASE,
)


def _load_export_module():
    spec = importlib.util.spec_from_file_location(
        "export_demo_data", HERE / "export_demo_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def latin_share(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if "LATIN" in unicodedata.name(ch, "")) / len(
        letters
    )


def display_text(raw: str, limit: int = 300) -> str:
    """The question itself: drop boilerplate, keep the options on one line."""
    text = raw.replace("\r", "").strip()
    for pat in BOILERPLATE:
        text = re.sub(pat, "", text.strip(), flags=re.IGNORECASE | re.DOTALL)
    text = text.strip()
    text = re.sub(
        r"print only a single choice.*$", "", text, flags=re.IGNORECASE | re.DOTALL
    )
    text = re.sub(r"\s*\n\s*(?=[A-D][.)]\s)", "   ", text)
    text = re.sub(r"\s*\n+\s*", " ", text)
    text = re.sub(r"\s{2,}", lambda m: "   " if len(m.group()) >= 3 else " ", text)
    text = re.sub(r"\s*Answer:\s*$", "", text).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + " …"
    return text


def build_payload(export: dict, rows: int, config: dict) -> dict:
    from sklearn.linear_model import Ridge

    models = export["models"]
    scale = float(export["meta"]["cost_scale"])
    xc = np.asarray(export["calibration"]["x"], dtype=np.float64)
    qc = np.asarray(export["calibration"]["q"], dtype=np.float64)
    cc = np.asarray(export["calibration"]["c"], dtype=np.float64)
    rc = qc - LAMBDA * cc / scale
    xb = np.hstack([xc, np.ones((len(xc), 1))])

    supervised = []
    for a in range(len(models)):
        reg = Ridge(alpha=1.0).fit(xc, rc[:, a])
        weights = [round(float(v), 6) for v in reg.coef_]
        supervised.append([*weights, round(float(reg.intercept_), 6)])
    exx = (xb.T @ xb) / len(xb)

    picked = []
    for r in export["stream"]:
        if latin_share(r["text"]) < 0.9 or BLOCK.search(r["text"]):
            continue
        text = display_text(r["text"])
        if len(text) < 12:
            continue
        picked.append(
            {
                "id": r["id"],
                "fam": r["family"],
                "famLabel": FAMILY_LABEL.get(r["family"], r["family"]),
                "text": text,
                "x": [*r["x"], 1.0],
                "q": r["q"],
                "c": r["c"],
            }
        )
        if len(picked) >= rows:
            break

    keys = ("version", "created", "rows_total", "rows", "cost_scale", "features")
    return {
        "meta": {**{k: export["meta"][k] for k in keys}, "replayed": len(picked)},
        "models": [
            {
                "id": m,
                "name": PRETTY.get(m, m),
                "cost": float(cc[:, a].mean()),
                "quality": float(qc[:, a].mean()),
            }
            for a, m in enumerate(models)
        ],
        "lambda": LAMBDA,
        "supervised": supervised,
        "exx": [[round(float(v), 6) for v in row] for row in exx],
        "config": config,
        "rows": picked,
    }


def write_page(payload: dict, out: Path) -> None:
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    html = (HERE / "template.html").read_text(encoding="utf-8")
    sim = (HERE / "sim.js").read_text(encoding="utf-8")
    html = html.replace("/*__PAYLOAD__*/", blob).replace("/*__SIM__*/", sim)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build docs/index.html, the live-router demo."
    )
    ap.add_argument(
        "--pkl", default=str(ROOT / "data" / "raw" / "routerbench_0shot.pkl")
    )
    ap.add_argument("--export", default=str(HERE / ".cache" / "demo_export.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "index.html"))
    ap.add_argument(
        "--refresh", action="store_true", help="redo the export from the pickle"
    )
    ap.add_argument("--rows", type=int, default=1200, help="queries to replay")
    ap.add_argument(
        "--gamma", type=float, default=0.995, help="discounted LinUCB's forgetting"
    )
    ap.add_argument(
        "--strength", type=float, default=20.0, help="average-model prior strength"
    )
    ap.add_argument(
        "--flip", type=float, default=0.5, help="S4: share of answers that fail"
    )
    ap.add_argument(
        "--target", default="auto", help="S4 model (auto: frozen router's favourite)"
    )
    ap.add_argument(
        "--newcomer", default="Yi 34B", help="S1 model that joins mid-stream"
    )
    args = ap.parse_args()

    export_path = Path(args.export)
    if args.refresh or not export_path.exists():
        _load_export_module().run_export(Path(args.pkl), export_path)
    export = json.loads(export_path.read_text(encoding="utf-8"))

    names = [PRETTY.get(m, m) for m in export["models"]]

    def index_of(name: str) -> int:
        if name not in names:
            raise SystemExit(f"Unknown model '{name}'. Choose from: {', '.join(names)}")
        return names.index(name)

    config = {
        "alpha": 0.3,
        "ridge": 1.0,
        "gamma": args.gamma,
        "strength": args.strength,
        "flip": args.flip,
        "target": "auto" if args.target == "auto" else index_of(args.target),
        "newcomer": index_of(args.newcomer),
    }
    payload = build_payload(export, args.rows, config)
    out = Path(args.out)
    write_page(payload, out)
    (HERE / ".cache").mkdir(exist_ok=True)
    (HERE / ".cache" / "payload.json").write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    fam: dict[str, int] = {}
    for r in payload["rows"]:
        fam[r["fam"]] = fam.get(r["fam"], 0) + 1
    print(f"replaying {len(payload['rows'])} queries {fam}")
    size = out.stat().st_size / 1e6
    print(f"wrote {out} ({size:.2f} MB). Open it in a browser to check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
