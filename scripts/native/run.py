"""Offline checks from the public checkout. Never trains a model."""
import argparse
import os
import json
from replay_inputs import check
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "statistics", "figures", "reproduce", "prepare"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "src")))
    plan = check(args.action)

    if args.action == "verify":
        return
    if args.out:
        output = args.out.resolve()
        if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "outputs"):
            parser.error("Choose a new folder outside the checkout or under outputs")
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = Path(tempfile.mkdtemp(prefix="analysis-"))
    print(output, flush=True)
    if args.action == "prepare":
        (output / "replay.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
        return

    def report(script):
        result = subprocess.check_output([sys.executable, "-B", script], cwd=ROOT)
        print(result.decode("utf8"))
        (output / "statistics.json").write_bytes(result)

    if args.action in ("statistics", "reproduce"):
        report("scripts/contrasts.py")
    if args.action in ("figures", "reproduce"):
        run("examples/plot_body.py", output / "body.svg")
        run("-m", "examples.plot_contrasts", output / "edits.svg")


if __name__ == "__main__":
    main()
