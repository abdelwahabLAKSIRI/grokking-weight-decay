"""Grokking times, log-log fits of t vs weight decay, and all figures.

Usage (from the repo root, after training):
    python -m src.analysis --config configs/main.json

Definitions (used everywhere, also in the README):
  t_train   = first logged step with train accuracy >= 0.99
  t_grok    = first logged step t with test accuracy >= 0.95 AND t >= t_train
              (0.99 is also reported as a robustness check)
  censored  = train accuracy reached 0.99 but test accuracy never reached the
              threshold before max_steps. We only know t_grok > max_steps.
  never_fit = train accuracy never reached 0.99 (not grokking, a different failure)
Steps are logged every `eval_every` steps, so t is known to within that resolution.

Fit: for each group and each seed, ordinary least squares of log10 t_grok on
log10 gamma over the uncensored points -> slope alpha_s and intercept b_s, i.e.
t = C * gamma^alpha with C = 10^b (C is the fitted grokking time at gamma = 1).
We report mean +/- SD over seeds and a 95% t-interval. Censored points are
excluded from the fit and listed, never dropped silently.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TRAIN_THR = 0.99
TEST_THRS = (0.95, 0.99)        # first one is the primary definition

# ---- colours ------------------------------------------------------------------------------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
# One colour + one marker per group, the same in every figure. With 5 groups I could not find 5
# colours that stay easy to tell apart for colour-blind readers when all are in one scatter plot,
# so the comparison figures are split into rows of at most 3 groups (see "figure_rows" in the
# config): Z7xZ14 (violet) never shares a panel with Z97 (blue), and D47 is a darker orange than
# D49 so the two dihedral groups look like one family.
GROUP_STYLE = {
    "Z97": dict(color="#2a78d6", marker="o"),     # blue
    "D49": dict(color="#eb6834", marker="s"),     # orange
    "Z98": dict(color="#1baf7a", marker="D"),     # green
    "Z7xZ14": dict(color="#6250d6", marker="v"),  # violet
    "D47": dict(color="#9a3a12", marker="P"),     # dark orange
}
FALLBACK_STYLE = {"Z": GROUP_STYLE["Z97"], "D": GROUP_STYLE["D49"]}   # other sizes, e.g. in tests
# blue ramp from light to dark, used for the 7 weight decays in fig. 4
BLUE_STEPS = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
              "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def blue_ramp(k: int) -> list:
    idx = np.round(np.linspace(0, len(BLUE_STEPS) - 1, k)).astype(int)
    return [BLUE_STEPS[i] for i in idx]


def group_style(group: str) -> dict:
    return GROUP_STYLE.get(group) or FALLBACK_STYLE.get(group[0].upper(), GROUP_STYLE["Z98"])


def group_label(group: str) -> str:
    if "x" in group.lower():          # a product group such as "Z7xZ14"
        sizes = [int(p[1:]) for p in group.lower().split("x")]
        return " × ".join(f"Z$_{{{m}}}$" for m in sizes) + f" (order {int(np.prod(sizes))})"
    kind, size = group[0].upper(), int(group[1:])
    return f"Z$_{{{size}}}$ (order {size})" if kind == "Z" else f"D$_{{{size}}}$ (order {2 * size})"


# ---- loading ----------------------------------------------------------------------------------

def load_runs(results_dir: Path) -> list:
    runs = []
    for csv_path in sorted(results_dir.glob("*/wd*_seed*.csv")):
        meta = json.loads(csv_path.with_suffix(".json").read_text())
        runs.append(dict(group=meta["group"], gamma=meta["weight_decay"], seed=meta["seed"],
                         curves=pd.read_csv(csv_path), meta=meta))
    return runs


def first_step(df: pd.DataFrame, mask: pd.Series):
    hits = df.loc[mask, "step"]
    return int(hits.iloc[0]) if len(hits) else None


def grokking_times(df: pd.DataFrame, max_steps: int) -> dict:
    out = {"t_train": first_step(df, df.train_acc >= TRAIN_THR)}
    for thr in TEST_THRS:
        key = f"{int(round(thr * 100))}"
        if out["t_train"] is None:
            t, status = None, "never_fit"
        else:
            t = first_step(df, (df.test_acc >= thr) & (df.step >= out["t_train"]))
            status = "grokked" if t is not None else "censored"
        out[f"t_grok{key}"], out[f"status{key}"] = t, status
    # onset of the rise of test accuracy (used only for the transition width t_grok95 / t_test10)
    out["t_test10"] = first_step(df, df.test_acc >= 0.10)
    out["steps_run"] = int(df.step.iloc[-1])
    out["reached_max_steps"] = out["steps_run"] >= max_steps
    out["final_test_acc"] = float(df.test_acc.iloc[-1])
    out["max_weight_norm"] = float(df.weight_norm.max())
    out["final_weight_norm"] = float(df.weight_norm.iloc[-1])
    return out


def times_table(runs: list, max_steps: int) -> pd.DataFrame:
    rows = []
    for r in runs:
        row = dict(group=r["group"], order=r["meta"]["order"], gamma=r["gamma"], seed=r["seed"],
                   n_train=r["meta"]["n_train"], wall_time_s=round(r["meta"]["wall_time_s"], 1))
        row.update(grokking_times(r["curves"], max_steps))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["group", "gamma", "seed"]).reset_index(drop=True)


# ---- fitting ----------------------------------------------------------------------------------

def t_interval(x: np.ndarray, level: float = 0.95):
    """Mean, SD and the half-width of the Student-t confidence interval of the mean."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()) if n else np.nan, np.nan, np.nan
    sd = x.std(ddof=1)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n)
    return float(x.mean()), float(sd), float(half)


def fit_group(tab: pd.DataFrame, key: str = "95") -> dict:
    """Per-seed log-log OLS fits for one group, and their summary across seeds."""
    t_col, s_col = f"t_grok{key}", f"status{key}"
    per_seed = []
    for seed, d in tab.groupby("seed"):
        ok = d[d[s_col] == "grokked"]
        logt, logg = np.log10(ok[t_col].astype(float)), np.log10(ok.gamma)
        row = dict(seed=int(seed), n_points=len(ok), slope=np.nan, slope_se=np.nan,
                   intercept=np.nan, r2=np.nan, log10C_fixed_slope=np.nan)
        if len(ok) >= 1:
            # "constant" if the law were exactly t = C / gamma: log10 C = mean(log10 t + log10 gamma)
            row["log10C_fixed_slope"] = float(np.mean(logt + logg))
        if len(ok) >= 3:     # need >= 3 points for a slope with a residual
            lr = stats.linregress(logg, logt)
            row.update(slope=lr.slope, slope_se=lr.stderr, intercept=lr.intercept, r2=lr.rvalue ** 2)
        per_seed.append(row)
    ps = pd.DataFrame(per_seed)
    slope = t_interval(ps.slope.dropna())
    icpt = t_interval(ps.intercept.dropna())
    logC1 = t_interval(ps.log10C_fixed_slope.dropna())
    # pooled fit over all uncensored points (all seeds together), for reference
    ok = tab[tab[s_col] == "grokked"]
    pooled = stats.linregress(np.log10(ok.gamma), np.log10(ok[t_col].astype(float))) if len(ok) >= 3 else None
    return dict(
        threshold=float(key) / 100,
        n_runs=int(len(tab)),
        n_grokked=int((tab[s_col] == "grokked").sum()),
        n_censored=int((tab[s_col] == "censored").sum()),
        n_never_fit=int((tab[s_col] == "never_fit").sum()),
        censored_runs=tab.loc[tab[s_col] != "grokked", ["gamma", "seed", s_col]].to_dict("records"),
        per_seed=ps.to_dict("records"),
        slope_mean=slope[0], slope_sd=slope[1], slope_ci95=slope[2],
        intercept_mean=icpt[0], intercept_sd=icpt[1], intercept_ci95=icpt[2],
        C_at_gamma1=10 ** icpt[0] if np.isfinite(icpt[0]) else np.nan,
        log10C_fixed_slope_mean=logC1[0], log10C_fixed_slope_sd=logC1[1], log10C_fixed_slope_ci95=logC1[2],
        pooled_slope=pooled.slope if pooled else np.nan,
        pooled_slope_se=pooled.stderr if pooled else np.nan,
        pooled_r2=pooled.rvalue ** 2 if pooled else np.nan,
    )


def welch(x: np.ndarray, y: np.ndarray, level: float = 0.95) -> dict:
    """Difference of means mean(y) - mean(x) with a Welch t-interval and p-value."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return dict(diff=np.nan, ci95=np.nan, p=np.nan, df=np.nan)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    diff = y.mean() - x.mean()
    p = 2 * stats.t.sf(abs(diff) / se, df)
    return dict(diff=float(diff), ci95=float(stats.t.ppf(0.5 + level / 2, df) * se), p=float(p), df=float(df))


def compare_groups(fits: dict, ref: str, other: str) -> dict:
    a, b = pd.DataFrame(fits[ref]["per_seed"]), pd.DataFrame(fits[other]["per_seed"])
    d_slope = welch(a.slope.dropna(), b.slope.dropna())
    d_icpt = welch(a.intercept.dropna(), b.intercept.dropna())
    d_C1 = welch(a.log10C_fixed_slope.dropna(), b.log10C_fixed_slope.dropna())
    return dict(
        reference=ref, other=other,
        slope_difference=d_slope,                    # other - ref
        log10C_difference=d_icpt,                    # free-slope fits, at gamma = 1
        C_ratio=10 ** d_icpt["diff"],
        C_ratio_ci95=[10 ** (d_icpt["diff"] - d_icpt["ci95"]), 10 ** (d_icpt["diff"] + d_icpt["ci95"])],
        log10C_fixed_slope_difference=d_C1,          # if t = C / gamma exactly
        C_ratio_fixed_slope=10 ** d_C1["diff"],
        C_ratio_fixed_slope_ci95=[10 ** (d_C1["diff"] - d_C1["ci95"]), 10 ** (d_C1["diff"] + d_C1["ci95"])],
    )


# ---- figures ----------------------------------------------------------------------------------

def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "lines.linewidth": 1.8, "savefig.dpi": 200,
    })
    return plt


def gamma_axis(ax, gammas):
    """Log x-axis with ticks exactly at the gamma values we ran, as plain numbers."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.set_xscale("log")
    ax.set_xlabel(r"weight decay $\gamma$ (AdamW)")
    ax.xaxis.set_major_locator(FixedLocator(sorted(gammas)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2g}"))


def plot_loglog(tab: pd.DataFrame, fits: dict, rows: list, max_steps: int, path: Path, lr: float,
                key="95"):
    """KEY FIGURE. One row per list of groups in `rows` (at most 3 groups per panel, so that colours
    stay distinguishable). Left: grokking time vs weight decay, log-log. Right: eta*gamma*t, the
    grokking time in units of the weight-decay time 1/(eta*gamma); flat iff t ∝ 1/gamma.
    Both columns share their y-axis across rows, so rows can be compared directly."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    plt = setup_matplotlib()
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 4.2 * len(rows)), sharey="col", squeeze=False)
    t_col, s_col = f"t_grok{key}", f"status{key}"
    gmin, gmax = tab.gamma.min(), tab.gamma.max()
    xs = np.geomspace(gmin / 1.3, gmax * 1.3, 50)
    letters = iter("abcdefgh")
    for (ax_t, ax_r), groups in zip(axes, rows):
        jitter = {g: 1 + 0.035 * (i - (len(groups) - 1) / 2) for i, g in enumerate(groups)}  # avoid overplotting
        sub = tab[tab.group.isin(groups)]
        for g in groups:
            st, f = group_style(g), fits[g]
            d = tab[tab.group == g]
            ok, cens = d[d[s_col] == "grokked"], d[d[s_col] == "censored"]
            lab = group_label(g)
            if np.isfinite(f["slope_mean"]):   # a CI needs >= 2 seeds
                lab += (f":  slope {f['slope_mean']:.2f} ± {f['slope_ci95']:.2f}" if np.isfinite(f["slope_ci95"])
                        else f":  slope {f['slope_mean']:.2f} (1 seed)")
            for ax, yv in [(ax_t, ok[t_col]), (ax_r, lr * ok[t_col] * ok.gamma)]:
                ax.scatter(ok.gamma * jitter[g], yv, s=36, color=st["color"], marker=st["marker"],
                           edgecolor=SURFACE, linewidth=1.0, zorder=3, label=lab if ax is ax_t else None)
            if len(cens):   # censored: we only know t > max_steps -> open marker with an up arrow
                for ax, yv in [(ax_t, np.full(len(cens), max_steps)), (ax_r, lr * max_steps * cens.gamma)]:
                    ax.scatter(cens.gamma * jitter[g], yv, s=50, marker="^", facecolor="none",
                               edgecolor=st["color"], linewidth=1.3, zorder=3)
            nf = d[d[s_col] == "never_fit"]
            if len(nf):     # never reached 99% train accuracy: no grokking time exists at all
                ax_t.scatter(nf.gamma * jitter[g], np.full(len(nf), max_steps), s=50, marker="x",
                             color=st["color"], linewidth=1.3, zorder=3)
            if np.isfinite(f["slope_mean"]):
                fit_t = 10 ** f["intercept_mean"] * xs ** f["slope_mean"]
                ax_t.plot(xs, fit_t, color=st["color"], linewidth=1.5, zorder=2)
                ax_r.plot(xs, lr * fit_t * xs, color=st["color"], linewidth=1.5, zorder=2)
        # reference slope -1 through the row's first group's fit at gamma = 1
        f0 = fits[groups[0]]
        if np.isfinite(f0["intercept_mean"]):
            ax_t.plot(xs, 10 ** f0["intercept_mean"] / xs, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)),
                      zorder=1, label=r"reference $t \propto \gamma^{-1}$")
        if sub[s_col].eq("censored").any():
            ax_t.scatter([], [], marker="^", facecolor="none", edgecolor=MUTED,
                         label=f"censored (no grok by {max_steps:,} steps)")
        if sub[s_col].eq("never_fit").any():
            ax_t.scatter([], [], marker="x", color=MUTED, label="never fit the training set")
        if sub[s_col].isin(["censored", "never_fit"]).any():   # show the step budget only if something hit it
            ax_t.axhline(max_steps, color=AXIS, linewidth=0.8, zorder=0)
        for ax in (ax_t, ax_r):
            gamma_axis(ax, tab.gamma.unique())
        ax_t.set_ylabel(f"grokking time $t$ (steps to test acc ≥ {float(key) / 100:.2f})")
        ax_r.set_ylabel(r"$\eta\gamma\, t$   (flat if $t \propto 1/\gamma$)")
        ax_t.set_title(f"({next(letters)}) grokking time vs weight decay", loc="left")
        ax_r.set_title(rf"({next(letters)}) $t$ in units of the decay time $1/(\eta\gamma)$", loc="left")
        ax_t.legend(loc="lower left", fontsize=8.5)
    ax_t = axes[0, 0]
    ax_t.set_yscale("log")
    ax_t.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax_t.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax_t.yaxis.set_minor_formatter(NullFormatter())
    y1 = lr * tab[t_col].astype(float) * tab.gamma
    axes[0, 1].set_ylim(0, 1.15 * np.nanmax(np.r_[y1.values, 1.0]))   # linear axis from 0: ratios read honestly
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pick_representative(tab: pd.DataFrame, group: str, gamma: float, key="95") -> int:
    """Seed whose grokking time at this gamma is the median one (a rule, not a hand pick)."""
    d = tab[(tab.group == group) & (np.isclose(tab.gamma, gamma))].copy()
    d["t"] = d[f"t_grok{key}"].fillna(np.inf)
    d = d.sort_values("t").reset_index(drop=True)
    return int(d.seed.iloc[(len(d) - 1) // 2])


def plot_run_curves(runs: list, tab: pd.DataFrame, picks: list, path: Path, title: str):
    """One row per (group, gamma, seed): accuracy | loss | weight norm vs step."""
    plt = setup_matplotlib()
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 3.1 * len(picks)), squeeze=False)
    for row, (g, gamma, seed) in enumerate(picks):
        r = next(r for r in runs if r["group"] == g and np.isclose(r["gamma"], gamma) and r["seed"] == seed)
        c = r["curves"][r["curves"].step > 0]
        col = group_style(g)["color"]
        times = tab[(tab.group == g) & np.isclose(tab.gamma, gamma) & (tab.seed == seed)].iloc[0]
        ax = axes[row, 0]
        ax.plot(c.step, c.train_acc, color=MUTED, label="train")
        ax.plot(c.step, c.test_acc, color=col, label="test")
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("accuracy")
        ax.set_title(f"{group_label(g)},  γ = {gamma:g},  seed {seed}", loc="left")
        ax2 = axes[row, 1]
        ax2.plot(c.step, c.train_loss, color=MUTED, label="train")
        ax2.plot(c.step, c.test_loss, color=col, label="test")
        ax2.set_yscale("log")
        ax2.set_ylabel("cross-entropy loss")
        ax3 = axes[row, 2]
        ax3.plot(c.step, c.weight_norm, color=INK2)
        ax3.set_ylabel(r"weight norm $\|w\|_2$")
        for ax in axes[row]:
            ax.set_xscale("log")
            ax.set_xlabel("step")
            for t, name in [(times.t_train, "t_train"), (times.t_grok95, "t_grok")]:
                if pd.notna(t):
                    ax.axvline(t, color=AXIS, linewidth=1.0, zorder=0)
        for t, name in [(times.t_train, "train ≥ 0.99"), (times.t_grok95, "test ≥ 0.95")]:
            if pd.notna(t):
                axes[row, 0].annotate(name, (t, 0.5), rotation=90, fontsize=8, color=INK2,
                                      ha="left", va="center", xytext=(3, 0), textcoords="offset points")
        axes[row, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_all_gamma_curves(runs: list, groups: list, seed: int, path: Path):
    """Test accuracy vs step for every gamma (one seed), one panel per group (cf. Omnigrok Fig. 10c).
    Up to 3 groups in one row; more go on a 2-column grid."""
    plt = setup_matplotlib()
    ncols = len(groups) if len(groups) <= 3 else 2
    nrows = int(np.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows), sharey=True, squeeze=False)
    gammas = sorted({r["gamma"] for r in runs})
    ramp = dict(zip(gammas, blue_ramp(len(gammas))))   # larger gamma = darker
    for ax in axes.flat[len(groups):]:
        ax.set_visible(False)
    for ax, g in zip(axes.flat, groups):
        for gamma in gammas:
            r = next((r for r in runs if r["group"] == g and np.isclose(r["gamma"], gamma) and r["seed"] == seed), None)
            if r is None:
                continue
            c = r["curves"][r["curves"].step > 0]
            ax.plot(c.step, c.train_acc, color=ramp[gamma], linewidth=0.9, alpha=0.45)
            ax.plot(c.step, c.test_acc, color=ramp[gamma], linewidth=1.8, label=f"γ = {gamma:g}")
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.set_title(f"{group_label(g)}, seed {seed}", loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy (thick: test, thin: train)")
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5,   # outside: no overlap
                       title="weight decay", title_fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---- robustness and mechanism -----------------------------------------------------------------

def per_seed_slopes(tab: pd.DataFrame, g: str, sel=lambda d: d) -> list:
    """Per-seed OLS slope of log10 t_grok95 on log10 gamma, on the grokked runs kept by `sel`."""
    out = []
    ok = tab[(tab.group == g) & (tab.status95 == "grokked")]
    for _, d in ok.groupby("seed"):
        d = sel(d)
        if len(d) >= 3:
            out.append(float(stats.linregress(np.log10(d.gamma), np.log10(d.t_grok95.astype(float))).slope))
    return out


def summarise(values) -> dict:
    m, sd, h = t_interval(values)
    return dict(mean=m, sd=sd, ci95=h, per_seed=list(values))


def robustness(tab: pd.DataFrame, groups: list) -> dict:
    """Checks of the main fit (threshold 0.95): slope on each half of the gamma range,
    curvature (quadratic term in log-log), and fitting the delay t_grok - t_train instead of t_grok."""
    out = {}
    for g in groups:
        ok = tab[(tab.group == g) & (tab.status95 == "grokked")]
        quad = [float(np.polyfit(np.log10(d.gamma), np.log10(d.t_grok95.astype(float)), 2)[0])
                for _, d in ok.groupby("seed") if len(d) >= 4]
        delay = tab.assign(t_grok95=tab.t_grok95 - tab.t_train)
        f = fit_group(delay[delay.group == g])
        out[g] = dict(
            slope_gamma_le_1=summarise(per_seed_slopes(tab, g, lambda d: d[d.gamma <= 1 + 1e-9])),
            slope_gamma_ge_1=summarise(per_seed_slopes(tab, g, lambda d: d[d.gamma >= 1 - 1e-9])),
            curvature=summarise(quad),
            delay_slope=summarise([p["slope"] for p in f["per_seed"] if np.isfinite(p["slope"])]),
        )
    return out


def weight_norm_table(runs: list, tab: pd.DataFrame, lr: float) -> pd.DataFrame:
    """Per grokked run: weight norm at its peak and at grokking, eta*gamma*t, and the measured
    drift rate -d ln w/dt on [t_peak, t_grok], divided by eta*gamma (= 1 for pure weight decay)."""
    rows = []
    for r in runs:
        row = tab[(tab.group == r["group"]) & np.isclose(tab.gamma, r["gamma"]) & (tab.seed == r["seed"])].iloc[0]
        if row.status95 != "grokked":
            continue
        c = r["curves"]
        ip = c.weight_norm.idxmax()
        t_peak, w_peak = int(c.step[ip]), float(c.weight_norm[ip])
        w_grok = float(c.weight_norm[c.step == row.t_grok95].iloc[0])
        win = c[(c.step >= t_peak) & (c.step <= row.t_grok95)]
        ratio = np.nan
        # A drift rate is only measurable if there is a drift: at least 5 logged points and a >= 5%
        # drop of the norm between the peak and grokking (at large gamma the two coincide).
        if len(win) >= 5 and w_peak / w_grok >= 1.05:
            ratio = -np.polyfit(win.step, np.log(win.weight_norm), 1)[0] / (lr * r["gamma"])
        rows.append(dict(group=r["group"], gamma=r["gamma"], seed=r["seed"],
                         w_init=round(float(c.weight_norm.iloc[0]), 2), t_peak=t_peak, w_peak=round(w_peak, 2),
                         t_grok95=int(row.t_grok95), w_at_grok=round(w_grok, 2),
                         eta_gamma_t=round(lr * r["gamma"] * row.t_grok95, 3),
                         decay_rate_ratio=round(ratio, 4) if np.isfinite(ratio) else np.nan))
    return pd.DataFrame(rows).sort_values(["group", "gamma", "seed"]).reset_index(drop=True)


def plot_norms(nt: pd.DataFrame, rows: list, path: Path):
    """One row per list of groups (as in fig. 2). Left: weight norm at its peak and at grokking vs
    gamma. Right: measured drift rate divided by the pure-decay rate."""
    plt = setup_matplotlib()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 3.9 * len(rows)), sharey="col", squeeze=False)
    letters = iter("abcdefgh")
    for (ax_w, ax_r), groups in zip(axes, rows):
        jitter = {g: 1 + 0.035 * (i - (len(groups) - 1) / 2) for i, g in enumerate(groups)}
        for g in groups:
            st, d = group_style(g), nt[nt.group == g]
            x = d.gamma * jitter[g]
            ax_w.scatter(x, d.w_peak, s=36, marker=st["marker"], color=st["color"], edgecolor=SURFACE,
                         linewidth=1.0, zorder=3)
            ax_w.scatter(x, d.w_at_grok, s=40, marker=st["marker"], facecolor="none", edgecolor=st["color"],
                         linewidth=1.3, zorder=3)
            ax_r.scatter(x, d.decay_rate_ratio, s=36, marker=st["marker"], color=st["color"],
                         edgecolor=SURFACE, linewidth=1.0, zorder=3, label=group_label(g))
        for ax in (ax_w, ax_r):
            gamma_axis(ax, nt.gamma.unique())
        ax_w.set_ylabel(r"weight norm $\|w\|_2$")
        ax_w.set_title(f"({next(letters)}) weight norm at its peak and at grokking", loc="left")
        # legend = group identity (colour + marker) and, separately, what filled / open means; it sits
        # in the empty band between the grokking norms (≈ 83) and the peaks
        handles = [Line2D([], [], linestyle="none", marker=group_style(g)["marker"],
                          color=group_style(g)["color"], markersize=6, label=group_label(g)) for g in groups]
        handles += [Line2D([], [], linestyle="none", marker="o", color=MUTED, markersize=6, label="filled: peak"),
                    Line2D([], [], linestyle="none", marker="o", markerfacecolor="none", markeredgecolor=MUTED,
                           markeredgewidth=1.3, markersize=6.5, label="open: at test acc ≥ 0.95")]
        ax_w.legend(handles=handles, fontsize=8.5, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 0.16))
        ax_r.set_ylabel(r"$-\frac{d\ln\|w\|}{dt}\,/\,\eta\gamma$  on [peak, grokking]")
        ax_r.set_title(f"({next(letters)}) norm drift rate relative to pure decay (= 1)", loc="left")
        ax_r.legend(fontsize=8.5, loc="lower left")
    axes[0, 1].set_ylim(0, 1.25 * np.nanmax(np.r_[nt.decay_rate_ratio.values, 0.01]))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---- report -----------------------------------------------------------------------------------

def fmt_t(x):
    return "-" if pd.isna(x) else f"{int(x):,}"


def fmt_ci(s: dict) -> str:
    return f"{s['mean']:.2f} ± {s['ci95']:.2f}"


def markdown_robustness(tab: pd.DataFrame, rob: dict, nt: pd.DataFrame, groups: list) -> list:
    lines = ["", "## Robustness of the slope (threshold 0.95; mean ± 95% CI over seeds)", "",
             "| group | slope, γ ≤ 1 | slope, γ ≥ 1 | quadratic term c in log t = a + b x + c x² | slope of delay t_grok - t_train |",
             "|---|---|---|---|---|"]
    for g in groups:
        r = rob[g]
        lines.append(f"| {g} | {fmt_ci(r['slope_gamma_le_1'])} | {fmt_ci(r['slope_gamma_ge_1'])} | "
                     f"{fmt_ci(r['curvature'])} | {fmt_ci(r['delay_slope'])} |")
    ok = tab[tab.status95 == "grokked"].assign(width=lambda d: d.t_grok95 / d.t_test10)
    lines += ["", "## Sharpness of the transition: width = t(test acc ≥ 0.95) / t(test acc ≥ 0.10)", "",
              "| group | mean ± SD over all grokked runs | min – max |", "|---|---|---|"]
    for g in groups:
        w = ok[ok.group == g].width
        lines.append(f"| {g} | {w.mean():.2f} ± {w.std(ddof=1):.2f} | {w.min():.2f} – {w.max():.2f} |")
    agg = nt.groupby(["group", "gamma"]).agg(w_peak=("w_peak", "mean"), w_at_grok=("w_at_grok", "mean"),
                                              eta_gamma_t=("eta_gamma_t", "mean"),
                                              ratio=("decay_rate_ratio", "mean")).reset_index()
    lines += ["", "## Weight norm (means over seeds; per-run values in weight_norm_summary.csv)", "",
              "η γ t is the grokking time in units of the decay time 1/(η γ): constant iff t ∝ 1/γ. "
              "'drift / decay' = measured -d ln‖w‖/dt between the norm peak and grokking, divided by η γ "
              "(= 1 if weight decay alone moved the weights; blank when the norm drops by < 5% between "
              "its peak and grokking, i.e. when the two coincide).", "",
              "| group | γ | ‖w‖ at peak | ‖w‖ at grokking | η γ t | drift / decay |", "|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        ratio = "" if pd.isna(r.ratio) else f"{r.ratio:.3f}"
        lines.append(f"| {r.group} | {r.gamma:g} | {r.w_peak:.1f} | {r.w_at_grok:.1f} | {r.eta_gamma_t:.2f} | {ratio} |")
    return lines


def markdown_report(tab: pd.DataFrame, fits: dict, comp: dict, groups: list, rob=None, nt=None) -> str:
    lines = ["# Results tables (generated by `python -m src.analysis`)", ""]
    lines += ["## Grokking time per run (steps; t_grok uses test acc ≥ 0.95)", "",
              "| group | γ | seed | t_train | t_grok (0.95) | t_grok (0.99) | status | final test acc |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        lines.append(f"| {r.group} | {r.gamma:g} | {r.seed} | {fmt_t(r.t_train)} | {fmt_t(r.t_grok95)} | "
                     f"{fmt_t(r.t_grok99)} | {r.status95} | {r.final_test_acc:.3f} |")
    for key in ["95", "99"]:
        lines += ["", f"## Log-log fit  log10 t = log10 C + α log10 γ   (threshold {int(key) / 100:.2f})", "",
                  "| group | α (mean ± 95% CI over seeds) | α per seed | C = t(γ=1) [steps] | C if α = -1 | runs grokked / total |",
                  "|---|---|---|---|---|---|"]
        for g in groups:
            f = fits[key][g]
            ps = ", ".join("nan" if pd.isna(p["slope"]) else f"{p['slope']:.2f}" for p in f["per_seed"])
            lines.append(f"| {g} | {f['slope_mean']:.2f} ± {f['slope_ci95']:.2f} | {ps} | "
                         f"{f['C_at_gamma1']:,.0f} | {10 ** f['log10C_fixed_slope_mean']:,.0f} | "
                         f"{f['n_grokked']} / {f['n_runs']} |")
        if comp[key]:
            lines.append("")
        for c in comp[key]:
            sd, cd = c["slope_difference"], c["log10C_fixed_slope_difference"]
            lines += [f"- {c['other']} - {c['reference']}: Δα = {sd['diff']:+.2f} ± {sd['ci95']:.2f} "
                      f"(Welch, p = {sd['p']:.2g});  C ratio (free slope) = {c['C_ratio']:.2f} "
                      f"[{c['C_ratio_ci95'][0]:.2f}, {c['C_ratio_ci95'][1]:.2f}];  "
                      f"C ratio (α = -1) = {c['C_ratio_fixed_slope']:.2f} "
                      f"[{c['C_ratio_fixed_slope_ci95'][0]:.2f}, {c['C_ratio_fixed_slope_ci95'][1]:.2f}]"
                      f" (Welch p = {cd['p']:.2g})"]
    if rob is not None and nt is not None and len(nt):
        lines += markdown_robustness(tab, rob, nt, groups)
    return "\n".join(lines) + "\n"


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.json")
    ap.add_argument("--out", default="results", help="where grok_times.csv / fits.json go")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--baseline-gamma", type=float, default=1.0)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    groups, max_steps = cfg["groups"], cfg["max_steps"]
    runs = load_runs(Path(cfg["results_dir"]))
    if not runs:
        raise SystemExit(f"no runs found in {cfg['results_dir']}")
    out, figs = Path(args.out), Path(args.figures)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    tab = times_table(runs, max_steps)
    tab.to_csv(out / "grok_times.csv", index=False)
    fits = {key: {g: fit_group(tab[tab.group == g], key) for g in groups if (tab.group == g).any()}
            for key in ["95", "99"]}
    present = [g for g in groups if (tab.group == g).any()]
    # pairs [reference, other] from the config (default: the first two groups); skip absent groups
    pairs = cfg.get("comparisons", [present[:2]] if len(present) >= 2 else [])
    pairs = [p for p in pairs if all(g in present for g in p)]
    comp = {key: [compare_groups(fits[key], ref, other) for ref, other in pairs] for key in fits}
    rob = robustness(tab, present)
    nt = weight_norm_table(runs, tab, cfg["lr"])
    nt.to_csv(out / "weight_norm_summary.csv", index=False)
    (out / "fits.json").write_text(json.dumps(to_jsonable(dict(fits=fits, comparison=comp, robustness=rob)),
                                              indent=2))
    (out / "results_tables.md").write_text(markdown_report(tab, fits, comp, present, rob, nt), encoding="utf-8")

    # comparison figures: one row per group list in "figure_rows" (default: all groups in one row)
    rows = [[g for g in row if g in present] for row in cfg.get("figure_rows", [present])]
    rows = [row for row in rows if row]
    missing = [g for g in present if not any(g in row for row in rows)]
    if missing:                       # never leave a group out of the figures silently
        rows.append(missing)
    plot_loglog(tab, fits["95"], rows, max_steps, figs / "fig2_loglog_grok_time_vs_wd.png", cfg["lr"])
    plot_loglog(tab, fits["99"], rows, max_steps, figs / "figS1_loglog_threshold099.png", cfg["lr"], key="99")
    if len(nt):
        plot_norms(nt, rows, figs / "figS2_weight_norms.png")
    g0 = present[0]
    base_seeds = sorted(tab[(tab.group == g0) & np.isclose(tab.gamma, args.baseline_gamma)].seed)
    if base_seeds:
        plot_run_curves(runs, tab, [(g0, args.baseline_gamma, s) for s in base_seeds],
                        figs / "fig1_baseline_grokking.png",
                        f"Baseline: grokking on {g0} (γ = {args.baseline_gamma:g}), all seeds")
    picks = [(g, args.baseline_gamma, pick_representative(tab, g, args.baseline_gamma)) for g in present
             if (tab[(tab.group == g)].gamma.sub(args.baseline_gamma).abs() < 1e-9).any()]
    if picks:
        plot_run_curves(runs, tab, picks, figs / "fig3_representative_runs.png",
                        f"Representative runs (γ = {args.baseline_gamma:g}, median-t_grok seed)")
    plot_all_gamma_curves(runs, present, seed=min(cfg["seeds"]), path=figs / "fig4_all_gamma_curves.png")
    if hasattr(sys.stdout, "reconfigure"):   # Windows consoles/pipes default to cp1252, which lacks ≥, α, ...
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print((out / "results_tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
