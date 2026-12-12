"""Regenerate the benchmark tables and figures from the distributed inputs."""

import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parent
STEPS = ("rev_load.py", "rev_local.py", "rev_res2.py", "make_figs2.py")


def main():
    """Run the analysis scripts in order without modifying the input tables."""
    output = ROOT / "output" / "reproduction"
    for folder in ("analysis", "remote_outputs"):
        shutil.copytree(ROOT / folder, output / folder, dirs_exist_ok=True)

    # Figure 5 uses one precomputed table. All other analysis2 tables must be
    # produced by this run, not copied from the reference results.
    for relative in (
        "stage/games.npz",
        "stage/meta.csv",
        "analysis2/carry_forward_signed.csv",
        "rev_load.py",
    ):
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)

    os.environ.setdefault("MPLBACKEND", "Agg")
    initial_dir = Path.cwd()
    timings = {}
    # Later steps reuse the data frames and model labels loaded by earlier steps.
    scope = {"__name__": "__main__"}
    try:
        os.chdir(output)
        for name in STEPS:
            print("Running", name, flush=True)
            start = time.monotonic()
            path = ROOT / name
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
            timings[name] = time.monotonic() - start
            print("Completed", name, round(timings[name], 2), "seconds", flush=True)
    finally:
        os.chdir(initial_dir)

    (output / "run_timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print("Figures:", output / "figs2", flush=True)


if __name__ == "__main__":
    main()
