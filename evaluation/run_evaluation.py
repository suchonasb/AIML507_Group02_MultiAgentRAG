"""Unified evaluation entrypoint delegating to eval.run_experiments, eval.metrics, and eval.make_table."""
from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full RAG evaluation, compute metrics, and print summary tables.")
    parser.add_argument("--split", choices=["tune", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    run_cmd = [sys.executable, "-m", "eval.run_experiments", "--split", args.split]
    if args.limit is not None:
        run_cmd.extend(["--limit", str(args.limit)])
    if args.ablations:
        run_cmd.append("--ablations")
    if args.skip_existing:
        run_cmd.append("--skip-existing")

    subprocess.run(run_cmd, check=True)
    subprocess.run([sys.executable, "-m", "eval.metrics", "--split", args.split], check=True)
    subprocess.run([sys.executable, "-m", "eval.make_table"], check=True)


if __name__ == "__main__":
    main()
