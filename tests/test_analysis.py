"""Checks that the grokking-time definition and the log-log fit do what the README says.

Run with `python -m pytest tests` or simply `python tests/test_analysis.py`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.analysis import compare_groups, fit_group, grokking_times

GAMMAS = [0.3162, 0.4642, 0.6813, 1.0, 1.468, 2.154, 3.162]


def fake_table(C, alpha, seeds=(1, 2, 3), noise=0.0, censor=None):
    rng = np.random.default_rng(0)
    rows = []
    for s in seeds:
        for g in GAMMAS:
            t = C * g ** alpha * 10 ** (noise * rng.standard_normal())
            status = "censored" if censor and (g, s) in censor else "grokked"
            rows.append(dict(gamma=g, seed=s, t_grok95=None if status == "censored" else t, status95=status))
    return pd.DataFrame(rows)


def test_grokking_time_definition():
    # train acc hits 0.99 at step 100; test acc touches 0.95 at step 50 (before t_train: must be
    # ignored), then reaches it again at step 300.
    df = pd.DataFrame(dict(step=[0, 50, 100, 150, 200, 250, 300, 350],
                           train_acc=[0.0, 0.5, 0.99, 1, 1, 1, 1, 1],
                           test_acc=[0.0, 0.96, 0.01, 0.02, 0.5, 0.9, 0.95, 1.0],
                           weight_norm=[1.0] * 8))
    t = grokking_times(df, max_steps=1000)
    assert t["t_train"] == 100 and t["t_grok95"] == 300 and t["t_grok99"] == 350
    assert t["status95"] == "grokked"
    df2 = df.assign(test_acc=0.1)
    assert grokking_times(df2, 1000)["status95"] == "censored"
    df3 = df.assign(train_acc=0.5)
    assert grokking_times(df3, 1000)["status95"] == "never_fit"


def test_fit_recovers_exact_power_law():
    f = fit_group(fake_table(C=5000, alpha=-1.0))
    assert abs(f["slope_mean"] + 1) < 1e-9 and abs(f["C_at_gamma1"] - 5000) < 1e-6
    assert abs(10 ** f["log10C_fixed_slope_mean"] - 5000) < 1e-6
    f = fit_group(fake_table(C=5000, alpha=-0.5))
    assert abs(f["slope_mean"] + 0.5) < 1e-9


def test_censored_points_are_excluded_but_counted():
    tab = fake_table(C=5000, alpha=-1.0, censor={(0.3162, 1), (0.3162, 2)})
    f = fit_group(tab)
    assert f["n_censored"] == 2 and f["n_grokked"] == len(tab) - 2
    assert abs(f["slope_mean"] + 1) < 1e-9          # remaining points still lie on the law


def test_group_comparison():
    fits = {"A": fit_group(fake_table(5000, -1.0, noise=0.02)),
            "B": fit_group(fake_table(10000, -1.0, noise=0.02))}
    c = compare_groups(fits, "A", "B")
    assert abs(c["slope_difference"]["diff"]) < 0.05
    assert abs(c["C_ratio_fixed_slope"] - 2.0) < 0.1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
