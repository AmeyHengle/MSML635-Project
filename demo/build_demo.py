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
            stream rows (English prompts only) and the text shown for each: the
            question itself, without boilerplate or worked examples.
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
from collections import Counter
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
    "Other": "Other · mixed tasks",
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


WIKI_TAG = re.compile(r"\s*\[(header|title|step|substeps|sub-steps)\]\s*")


def strip_wikihow(text: str) -> str:
    """HellaSwag's WikiHow prompts, "[header] How to X [title] Do Y. [step] ...",
    as prose: "How to X: Do Y. ..."."""
    bits = WIKI_TAG.split(text)
    if len(bits) == 1:
        return text
    out, last = bits[0].strip(), None
    for tag, seg in zip(bits[1::2], bits[2::2], strict=True):
        seg = seg.strip()
        if not seg:
            continue
        if not out:
            out = seg
        elif (
            last == "header"
            and tag == "title"
            and not out.endswith((".", "!", "?", ":"))
        ):
            out = f"{out}: {seg}"
        else:
            out = f"{out} {seg}"
        last = tag
    return re.sub(r"\s+([:;,.!?])", r"\1", out)


# GSM8K prompts open with an instruction and worked examples ("Question: ...
# Answer: ... The answer is 6."); the query itself comes last.
ANSWER_END = re.compile(r"[Tt]he answer is [^\n.]*\.|####\s*[-$\d.,]+")
ANSWER_CUE = re.compile(r"\s*Answer:\s*(Let's think step by step\.?)?\s*$", re.IGNORECASE)


def is_few_shot(head: str) -> bool:
    """A worked example ("Question: ... Answer: ...") in the prompt's opening."""
    q = head.find("Question:")
    return q >= 0 and head.find("Answer:", q) > 0


def final_query(prompt: str) -> str | None:
    """The question at the end of a few-shot prompt, or None if none is found."""
    text = ANSWER_CUE.sub("", prompt.strip())
    cut = text.rfind("Question:")
    if cut < 0:
        return None
    query = text[cut + len("Question:") :]
    if "Answer:" in query:
        # the last "Question:" was a worked example: the query follows its answer
        worked = query[query.rfind("Answer:") :]
        ends = list(ANSWER_END.finditer(worked))
        if not ends:
            return None
        query = worked[ends[-1].end() :]
    query = re.sub(r"^(Question|Problem|Q)\s*:\s*", "", query.strip())
    return query if len(query) >= 20 else None


def shown_sources(stream: list[dict]) -> list[str]:
    """Per stream row, the text to show before cleaning: the prompt's opening, or
    the query at the end of a few-shot prompt."""
    queries = [
        final_query(r.get("tail") or r["text"]) if is_few_shot(r["text"]) else None
        for r in stream
    ]
    # a "query" that several rows share is a worked example: show the opening
    repeats = Counter(q for q in queries if q)
    sources, missed = [], 0
    for r, q in zip(stream, queries, strict=True):
        if q and repeats[q] < 5:
            sources.append(q)
            continue
        sources.append(r["text"])
        if is_few_shot(r["text"]):
            missed += 1
    if missed:
        print(f"note: {missed} few-shot prompts show their opening (no query found)")
    return sources


def latin_share(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if "LATIN" in unicodedata.name(ch, "")) / len(
        letters
    )


def display_text(raw: str, limit: int = 300) -> str:
    """The question itself: drop boilerplate, keep the options on one line."""
    text = strip_wikihow(raw.replace("\r", "").strip())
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
    sources = shown_sources(export["stream"])
    for r, source in zip(export["stream"], sources, strict=True):
        if any(latin_share(t) < 0.9 or BLOCK.search(t) for t in (r["text"], source)):
            continue
        text = display_text(source)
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
        "--gamma", type=float, default=0.997, help="discounted LinUCB's forgetting"
    )
    ap.add_argument(
        "--strength", type=float, default=20.0, help="average-model prior strength"
    )
    ap.add_argument(
        "--flip", type=float, default=0.8, help="S4: share of right answers that fail"
    )
    ap.add_argument(
        "--target", default="auto", help="S4 model (auto: frozen router's favourite)"
    )
    ap.add_argument(
        "--newcomer", default="Yi 34B", help="S1 model that joins mid-stream"
    )
    ap.add_argument(
        "--order",
        type=int,
        default=12,
        help="replay order seed (0: the export's order; 12: the most typical of 41 "
        "orders on the study's data, see demo/pick_order.js)",
    )
    ap.add_argument(
        "--reuse-page",
        action="store_true",
        help="rebuild the page from the payload already embedded in --out "
        "(new template or sim.js; no RouterBench download needed)",
    )
    args = ap.parse_args()

    if args.reuse_page:
        out = Path(args.out)
        html = out.read_text(encoding="utf-8")
        start = html.index('<script id="payload" type="application/json">')
        start = html.index(">", start) + 1
        blob = html[start : html.index("</script>", start)].replace("<\\/", "</")
        write_page(json.loads(blob), out)
        print(f"rebuilt {out} from its embedded payload")
        return 0

    export_path = Path(args.export)
    exporter = _load_export_module()
    export = None
    if export_path.exists() and not args.refresh:
        export = json.loads(export_path.read_text(encoding="utf-8"))
        if export["meta"].get("version") != exporter.VERSION:
            print("the cached export is from an older export script; redoing it")
            export = None
    if export is None:
        exporter.run_export(Path(args.pkl), export_path)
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
        "order": args.order,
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
    shown: dict[str, int] = {}
    for r in payload["rows"]:
        if shown.get(r["fam"], 0) < 2:
            shown[r["fam"]] = shown.get(r["fam"], 0) + 1
            print(f"  {r['fam']:<10} {r['text'][:96]}")
    size = out.stat().st_size / 1e6
    print(f"wrote {out} ({size:.2f} MB). Open it in a browser to check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
