"""Full-batch AdamW training of the group-composition MLP, one run per (group, gamma, seed).

Usage (from the repo root):
    python -m src.train --config configs/main.json              # every run in the config
    python -m src.train --config configs/main.json --groups D49 --workers 2

Each run writes
    results/runs/<group>/wd<gamma>_seed<s>.csv    one row per evaluation (every `eval_every` steps)
    results/runs/<group>/wd<gamma>_seed<s>.json   config, wall time, machine info
Runs whose CSV already exists are skipped, so an interrupted sweep can be resumed
(use --force to re-run). Independent runs are spread over `--workers` processes,
each using one CPU thread: on a small model this is much faster than one process
using all cores.
"""
import os
import sys

# CPU is the default. Unless "--device cuda" is passed we hide the GPU from torch
# BEFORE importing it: otherwise torch.optim probes CUDA at every step, which
# crashes on machines with a GPU but a broken/too-old CUDA driver.
_argv = " ".join(sys.argv)
if "--device cuda" not in _argv and "--device=cuda" not in _argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # not "": Windows deletes empty env vars

import argparse
import csv
import json
import platform
import time
from multiprocessing import Pool
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import make_table, pairs_to_examples, train_test_split
from .model import GroupMLP

COLUMNS = ["step", "train_loss", "train_acc", "test_loss", "test_acc", "weight_norm"]


def loss_and_acc(logits: torch.Tensor, y: torch.Tensor):
    """Cross-entropy computed in float64 (as in Nanda et al. and Chughtai et al.'s code:
    at the tiny losses reached late in training, float32 rounding distorts the gradient)."""
    loss = F.cross_entropy(logits.double(), y)
    acc = (logits.argmax(dim=-1) == y).double().mean()
    return loss, acc


def run_name(gamma: float, seed: int) -> str:
    return f"wd{gamma:.4g}_seed{seed}"


def train_run(group: str, gamma: float, seed: int, cfg: dict, device: str = "cpu",
              verbose: bool = False) -> dict:
    """Train one model. Returns the logged curves (dict of lists) and run info."""
    torch.manual_seed(seed)                   # not strictly needed (all randomness below is seeded)
    table = make_table(group)
    order = table.shape[0]

    # The seed fixes BOTH the train/test split and the initialisation, so for a given
    # seed every weight decay sees exactly the same data and starting point.
    train_q, test_q = train_test_split(order, cfg["train_frac"], seed)
    a_tr, b_tr, y_tr = (t.to(device) for t in pairs_to_examples(train_q, table))
    a_te, b_te, y_te = (t.to(device) for t in pairs_to_examples(test_q, table))
    model = GroupMLP(order, seed, cfg["embed_dim"], cfg["hidden_dim"]).to(device)

    # AdamW (decoupled weight decay): every step, w <- w * (1 - lr * gamma), then the Adam update.
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                            eps=cfg["eps"], weight_decay=gamma)

    max_steps, eval_every = cfg["max_steps"], cfg["eval_every"]
    stop_acc, stop_margin = cfg["stop_test_acc"], cfg["stop_margin"]
    logs = {c: [] for c in COLUMNS}
    first_stop_hit = None
    t0 = time.time()

    for step in range(max_steps + 1):
        # Full batch: the whole training set every step (no minibatch noise).
        loss, train_acc = loss_and_acc(model(a_tr, b_tr), y_tr)

        if step % eval_every == 0:
            # Row "step = t" describes the model after t parameter updates.
            with torch.no_grad():
                test_loss, test_acc = loss_and_acc(model(a_te, b_te), y_te)
            for c, v in zip(COLUMNS, [step, loss.item(), train_acc.item(), test_loss.item(),
                                      test_acc.item(), model.weight_norm()]):
                logs[c].append(v)
            if first_stop_hit is None and test_acc.item() >= stop_acc:
                first_stop_hit = step
            if verbose and step % (eval_every * 200) == 0:
                print(f"  {group} {run_name(gamma, seed)} step {step:>7d} train_acc {train_acc:.3f} "
                      f"test_acc {test_acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
            # Early stop once test accuracy has reached stop_acc, after running stop_margin
            # times as long, so the curves also show the plateau after grokking.
            if first_stop_hit is not None and step >= stop_margin * first_stop_hit:
                break

        if step == max_steps:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return dict(logs=logs, steps_run=step, wall_time_s=time.time() - t0, order=order,
                n_train=int(y_tr.numel()), n_test=int(y_te.numel()), device=device)


def save_run(out_dir: Path, group: str, gamma: float, seed: int, cfg: dict, res: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    name = run_name(gamma, seed)
    logs = res["logs"]
    with open(out_dir / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(len(logs["step"])):
            w.writerow([logs["step"][i]] + [f"{logs[c][i]:.6g}" for c in COLUMNS[1:]])
    meta = {k: v for k, v in res.items() if k != "logs"}
    meta.update(group=group, weight_decay=gamma, seed=seed, config=cfg,
                torch_version=torch.__version__, python_version=platform.python_version(),
                processor=platform.processor())
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump(meta, f, indent=2)


def _worker_init():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _job(args):
    group, gamma, seed, cfg, device, out_dir = args
    res = train_run(group, gamma, seed, cfg, device)
    save_run(Path(out_dir), group, gamma, seed, cfg, res)
    acc = res["logs"]["test_acc"][-1]
    return (f"{group} {run_name(gamma, seed)}: {res['steps_run']} steps, "
            f"{res['wall_time_s']:.0f}s, final test_acc {acc:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.json")
    ap.add_argument("--groups", nargs="*", help="subset of the config's groups")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--workers", type=int, default=4, help="parallel runs (use 1 with cuda)")
    ap.add_argument("--force", action="store_true", help="re-run runs that already have results")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    results_dir = Path(cfg["results_dir"])
    jobs = []
    for group in args.groups or cfg["groups"]:
        # Slowest runs (smallest weight decay) first, so the pool finishes as early as possible.
        for gamma in sorted(cfg["weight_decays"]):
            for seed in cfg["seeds"]:
                out_dir = results_dir / group
                if (out_dir / f"{run_name(gamma, seed)}.csv").exists() and not args.force:
                    print(f"skip {group} {run_name(gamma, seed)} (results exist)")
                    continue
                jobs.append((group, gamma, seed, cfg, args.device, str(out_dir)))
    jobs.sort(key=lambda j: j[1])
    print(f"{len(jobs)} runs, {args.workers} workers, device={args.device}, torch={torch.__version__}",
          flush=True)

    t0 = time.time()
    if args.workers == 1:
        _worker_init()
        for j in jobs:
            print(_job(j), flush=True)
    else:
        with Pool(args.workers, initializer=_worker_init) as pool:
            for msg in pool.imap_unordered(_job, jobs):
                print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)
    print(f"all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
