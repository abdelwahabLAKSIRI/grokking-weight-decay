"""Reproduce every number and figure in the README, from scratch.

    python reproduce.py                 # tests -> all training runs -> analysis + figures
    python reproduce.py --workers 2     # fewer parallel runs (less CPU, slower)
    python reproduce.py --skip-train    # only re-run the analysis on existing results/

Training skips runs whose CSV already exists, so this can be interrupted and restarted.
Delete results/runs/ (or pass --force) to retrain from zero.
"""
import argparse
import subprocess
import sys
import time


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.json")
    ap.add_argument("--workers", default="4")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--force", action="store_true", help="retrain runs that already have results")
    args = ap.parse_args()
    py = sys.executable
    t0 = time.time()

    run([py, "-m", "pytest", "-q", "tests"])
    if not args.skip_train:
        cmd = [py, "-m", "src.train", "--config", args.config, "--workers", args.workers,
               "--device", args.device]
        run(cmd + (["--force"] if args.force else []))
    run([py, "-m", "src.analysis", "--config", args.config])
    print(f"\nreproduce.py finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
