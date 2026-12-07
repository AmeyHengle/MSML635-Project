"""Run the whole study in order, log it, and stop at the first failure.

    uv run python experiments/run_final.py --source fixture           # 5k sample, minutes
    uv run python experiments/run_final.py --source full --jobs 2     # full release, hours
    uv run python experiments/run_final.py --list                     # show the steps

Steps, in order:

  tests              pytest, so a broken environment fails in seconds, not hours
  features           refresh the fixture feature ablation without re-freezing configs
  rq                 RQ1-RQ3 (run_all.py), resuming from every cell still valid
  tables, figures    report tables and figures for RQ1-RQ3
  onboarding         the onboarding study (configs/onboarding.yaml)
  onboarding-report  its tables and figures
  ablation           with --ablations: onboarding across inner policies
  ablation-report    with --ablations: its tables and figures
  check              check_results.py: every experiment complete and current

Long runs resume. Without ``--force``, RQ1-RQ3 drop only the cells computed
under older code or settings and reuse the rest, and the onboarding runs are
cached under a hash of their settings. If the machine sleeps or a step fails,
run the same command again and it picks up where it stopped.

Options:
  --source fixture|full   data to run on (default: fixture)
  --jobs N                worker processes for the onboarding studies (default 2)
  --force                 recompute everything instead of resuming
  --ablations             also run the onboarding inner-policy ablation
  --only a,b              run only these steps
  --skip a,b              skip these steps

The log goes to ``results/<source>/final_run.log``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments"
ABLATION_CONFIG = REPO / "configs" / "onboarding_policies.yaml"
KEEP_CONFIG_MISMATCH = 3  # ablate_features.py --keep-config: winner changed


def steps(args: argparse.Namespace) -> list[tuple[str, list[str], str | None]]:
    """``(name, command, RB_SOURCE override)``; None keeps the chosen source."""
    py = [sys.executable]
    force = ["--force"] if args.force else []
    jobs = ["--jobs", str(args.jobs)]
    plan = [
        ("tests", [*py, "-m", "pytest", "-q"], None),
        # The ablation is fixture-only by design and refreshes its own cells.
        ("features", [*py, str(EXP / "ablate_features.py"), "--force", "--keep-config"],
         "fixture"),
        ("rq", [*py, str(EXP / "run_all.py"), *(force or ["--prune-stale"])], None),
        ("tables", [*py, str(EXP / "make_tables.py")], None),
        ("figures", [*py, str(EXP / "make_figures.py")], None),
        ("onboarding", [*py, str(EXP / "run_onboarding.py"), *jobs, *force], None),
        ("onboarding-report", [*py, str(EXP / "onboarding_report.py")], None),
    ]
    if args.ablations:
        cfg = ["--config", str(ABLATION_CONFIG)]
        plan += [
            ("ablation", [*py, str(EXP / "run_onboarding.py"), *cfg, *jobs, *force], None),
            ("ablation-report", [*py, str(EXP / "onboarding_report.py"), *cfg], None),
        ]
    plan.append(("check", [*py, str(EXP / "check_results.py")], None))
    return plan


def _names(value: str | None) -> set[str]:
    return {v.strip() for v in value.split(",") if v.strip()} if value else set()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the whole study in order")
    ap.add_argument("--source", choices=["fixture", "full"], default="fixture")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--skip")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    # Child output is decoded as UTF-8; never let a console codepage crash the run.
    sys.stdout.reconfigure(errors="replace")
    plan = steps(args)
    known = {name for name, _, _ in plan}
    only, skip = _names(args.only), _names(args.skip)
    unknown = (only | skip) - known
    if unknown:
        raise SystemExit(f"unknown step(s) {sorted(unknown)}; steps are {[n for n, _, _ in plan]}")
    plan = [s for s in plan if (not only or s[0] in only) and s[0] not in skip]

    if args.list:
        for name, cmd, src in plan:
            shown = " ".join(Path(c).name if c.endswith(".py") else c for c in cmd[1:])
            print(f"{name:18s} [{src or args.source}] {shown}")
        return

    log_path = REPO / "results" / args.source / "final_run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        def say(text: str) -> None:
            line = f"[{datetime.now():%H:%M:%S}] {text}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        say(f"=== run_final: source={args.source} jobs={args.jobs} force={args.force} "
            f"ablations={args.ablations} steps={[n for n, _, _ in plan]}")
        for i, (name, cmd, src) in enumerate(plan, 1):
            env = dict(os.environ, RB_SOURCE=src or args.source, PYTHONUNBUFFERED="1",
                       PYTHONIOENCODING="utf-8")
            say(f"--- [{i}/{len(plan)}] {name}")
            t0 = time.time()
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace")
            assert proc.stdout is not None
            tail: list[str] = []
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
                tail = (tail + [line.rstrip()])[-15:]
            code = proc.wait()
            log.flush()
            took = time.time() - t0
            if code == KEEP_CONFIG_MISMATCH and name == "features":
                say(f"STOP: {name} found that the frozen features no longer win "
                    f"({took:.0f}s). See the warning above; decide before running RQ1-RQ3.")
                sys.exit(code)
            if code != 0:
                say(f"FAILED: {name} exited with {code} after {took:.0f}s. Last lines:")
                for line in tail:
                    say(f"    {line}")
                say(f"Fix it and rerun the same command; finished work is reused. Log: {log_path}")
                sys.exit(code)
            say(f"ok: {name} in {took / 60:.1f} min")
        say(f"=== done in {(time.time() - started) / 60:.1f} min. Coverage: "
            f"results/{args.source}/coverage.md")


if __name__ == "__main__":
    main()
