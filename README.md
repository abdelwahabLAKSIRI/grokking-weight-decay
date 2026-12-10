# Grokking time vs weight decay on cyclic and dihedral groups

A small experiment I did after reading a few papers on grokking (list at the bottom).

Omnigrok (Liu, Michaud & Tegmark) says that the time a network takes to grok scales like **1/γ**, where γ is the
weight decay. Their main evidence for this is modular addition, i.e. the cyclic group Z_p. Chughtai et al. train a
small MLP on both cyclic and dihedral groups, but always with the same weight decay. Putting the two together, I
wanted to know:

> Does t ∝ 1/γ also hold for a non-abelian group like the dihedral group D_n?
> And if something changes, is it the exponent, or only the constant in front?

**Short answer** (3 seeds per setting, so not a strong result):

- The three abelian groups I tried all give **t ∝ γ^-0.8**, not γ^-1, even when I change the order of the group,
  whether the order is prime, and whether the group is cyclic.
- **D_49 gives γ^-1.00**, so it follows the Omnigrok law almost exactly, and it is clearly different from all three
  abelian groups.
- A second dihedral group, **D_47, lands in between (γ^-0.89)**, and with 3 seeds I can't tell it apart from
  either D_49 or the abelian groups.

So the dihedral groups look closer to 1/γ than the abelian ones, but I can only really show it for D_49.

![Grokking time vs weight decay](figures/fig2_loglog_grok_time_vs_wd.png)
*Left: grokking time vs weight decay (log-log), one point per run, lines are the average fit over 3 seeds. Right:
the same times multiplied by ηγ, so the curve is flat if t ∝ 1/γ. Top row: Z_97 vs D_49 (the original question).
Middle: the three groups of order 98. Bottom: the two dihedral groups, with Z_98 as an abelian reference.*

---

## Background

**Grokking.** A network trained on a small algorithmic dataset first memorises the training set (train accuracy
goes to 100% while test accuracy stays near 0), and only much later suddenly generalises.

**Why 1/γ?** The argument in Omnigrok goes like this. During memorisation the weights grow. AdamW multiplies all
weights by (1 - ηγ) at every step (η = learning rate), so if nothing else were going on, the weight norm would
shrink like e^(-ηγt). Omnigrok suggests that the network generalises once the norm has come down to some
"Goldilocks" value w_c. Then t ≈ ln(w_peak / w_c) / (ηγ), which is proportional to 1/γ.

**The task.** For a finite group G, every pair (a, b) is one example and the label is the product a·b. A random
40% of the |G|² pairs are used for training and the rest for testing.

**The dihedral group D_n** is the symmetry group of a regular n-gon: n rotations and n reflections, so it has
order 2n. Unlike a cyclic group, a·b ≠ b·a in general. Chughtai et al. found that the network solves these tasks
using the representations of the group. For Z_n these are rotations of the plane, which commute. D_n also has
2×2 representations that mix rotations and reflections and don't commute, which is why I expected it might behave
differently.

## What I did

**Model and training.** I copied the setup of Chughtai et al. (their appendix and code) as closely as I could:

- Separate 256-d embeddings for the left and right input (needed, since a·b ≠ b·a in D_n), concatenated, one hidden
  layer of 128 ReLU units, then an unembedding to one logit per group element. No biases.
- AdamW, learning rate 1e-3, betas (0.9, 0.98), full batch, cross-entropy computed in float64.
- Train fraction 0.4 (more on this below).

**Groups.**

| Group | Order | Abelian? | Cyclic? | Why I included it |
|---|---|---|---|---|
| Z_97 | 97 | yes | yes | the usual modular-addition case |
| D_49 | 98 | no | no | the dihedral group, same size as Z_97 |
| Z_98 | 98 | yes | yes | same order as D_49, and not prime (98 = 2·7²) |
| Z_7 × Z_14 | 98 | yes | no | same order, abelian but not cyclic, like D_49 is not cyclic |
| D_47 | 94 | no | no | a second dihedral group, with n prime |

Z_98 and Z_7×Z_14 were added after the first results, to check whether the difference between Z_97 and D_49
could just come from the size of the group, from 97 being prime, or from D_49 not being cyclic.

**Weight decay.** 7 values spaced evenly on a log scale over one decade, γ = 10^(k/6) for k = -3..3, i.e. from
0.32 to 3.16. Each (group, γ) pair is run with **3 seeds**. A seed fixes both the train/test split and the
initialisation, so for a given seed every γ sees the same data and the same starting point. That makes
5 groups × 7 γ × 3 seeds = **105 runs**.

**Grokking time.** The first logged step (every 50 steps) where test accuracy ≥ 0.95, among steps where train
accuracy is already ≥ 0.99. Runs are capped at 60,000 steps, and a run that never reaches the threshold would be
reported as censored, not dropped. In the end all 105 runs grokked. I also redo everything with a 0.99 threshold
to check that the definition doesn't matter.

**Fitting.** For each group and each seed I fit a straight line to log t vs log γ (7 points). The slope α is the
exponent, so t ∝ γ^α, and Omnigrok predicts α = -1. I report the mean over the 3 seeds with a 95% confidence
interval (t-distribution with 2 degrees of freedom, which is wide). To compare two groups I use a Welch t-test on
their per-seed slopes. With 3 vs 3 values this test has very little power, so "not significant" here does not
mean "the same".

**Compute.** Everything ran on my laptop CPU (Intel i5-8300H), 4 runs in parallel with one thread each. The full
sweep takes about 3.5 hours.

**Choices I made after a pilot** (kept in `results/pilot/`):

- I started with train fraction 0.3, like Chughtai et al. for D_59. With 0.3, Z_97 grokked at γ = 1 (after 28.6k
  steps) but not at γ = 0.3 or γ = 3 within 40k steps, so the grokking time wasn't even monotonic in γ. I think
  0.3 is too close to the critical data fraction for groups of size ~100, so I moved to 0.4.
- At γ = 10 the network can't even fit the training set (best train accuracy 0.67 at fraction 0.4), and γ = 0.1
  would have taken too long on CPU. That's why the range is only one decade, from 0.32 to 3.16. Omnigrok goes a
  bit wider (~0.1 to 5).

## Results

All numbers come from `results/results_tables.md`, which `src/analysis.py` generates.

| Group | Exponent α (t ∝ γ^α) | α per seed | Grokking time at γ = 1 (steps) | ηγt from γ = 0.32 to 3.16 |
|---|---|---|---|---|
| Z_97 | **-0.80 ± 0.08** | -0.77, -0.83, -0.80 | 9,032 | 7.7 → 11.5 |
| Z_98 | **-0.80 ± 0.12** | -0.85, -0.75, -0.79 | 8,850 | 7.7 → 12.1 |
| Z_7 × Z_14 | **-0.78 ± 0.19** | -0.78, -0.86, -0.71 | 7,134 | 5.9 → 9.9 |
| D_47 | **-0.89 ± 0.21** | -0.86, -0.82, -0.99 | 7,566 | 6.9 → 9.1 |
| D_49 | **-1.00 ± 0.15** | -1.07, -0.97, -0.96 | 7,443 | 7.1 to 7.9 (flat) |

(± is the 95% interval over the 3 seeds. The time at γ = 1 is from the fitted line.)

### What I see

**1. The abelian groups all have about the same exponent, -0.8.** Z_98 - Z_97 = +0.01 (p = 0.87) and
Z_7×Z_14 - Z_98 = +0.02 (p = 0.77). So changing the size from 97 to 98, using a non-prime order, or using a
non-cyclic group does not change the exponent.

**2. D_49 is the only group with exponent -1, and it differs from each abelian group.** D_49 minus Z_97 is
-0.20 ± 0.12 (Welch p = 0.014), minus Z_98 is -0.20 ± 0.12 (p = 0.011), minus Z_7×Z_14 is -0.22 ± 0.16
(p = 0.02, but only p = 0.06 with the 0.99 threshold because Z_7×Z_14's seeds are more spread out). In the
right-hand panels of the figure this shows up as D_49 being flat while every abelian group goes up.

**3. D_47 is in between.** D_49 - D_47 = -0.11 ± 0.18 (p = 0.15) and D_47 - Z_98 = -0.09 ± 0.18 (p = 0.20).
If I pool the seeds by family, the 6 dihedral slopes average -0.94 and the 9 abelian ones -0.79 (p = 0.007), but
that test treats seeds from the same group as independent, which isn't really fair if D_47 and D_49 are
genuinely different. From the spread between seeds, I'd need roughly 7 to 9 seeds per group to place D_47.

**4. The difference comes from large γ.** If I fit only γ ≤ 1, all groups give slopes between -0.90 and -0.97. If
I fit only γ ≥ 1, the abelian groups flatten (-0.75, -0.64, -0.66) while D_49 doesn't (-1.09), and D_47 is in
between (-0.80). So "-0.8" is really "close to -1 at small γ, flatter at large γ" for the abelian groups.

**5. The definition doesn't matter much.** With the 0.99 threshold the exponents are -0.77 (Z_97), -0.76
(Z_98), -0.76 (Z_7×Z_14), -0.87 (D_47) and -0.99 (D_49). Fitting the delay t_grok - t_train instead of t_grok
gives -0.85, -0.84, -0.84, -0.95 and -1.08.

**6. The constants: maybe a pattern, maybe not.** At γ = 1 Z_97 and D_49 do not differ significantly (ratio 0.82,
interval 0.60 to 1.13). But the three non-cyclic groups (Z_7×Z_14, D_47, D_49) all grok at 7.1k to 7.6k steps,
while the two cyclic ones take 8.9k to 9.0k. Z_7×Z_14 vs Z_98 alone gives a ratio of 0.81 [0.72, 0.90],
p = 0.006. I made 14 comparisons of constants without correcting for that, so I see this as a hint, not a result.

**7. The weight norm.** This is where I tried to check the Omnigrok mechanism and not only the scaling law.

![Weight norms](figures/figS2_weight_norms.png)
*Left: weight norm at its peak (filled) and when test accuracy reaches 0.95 (open). Right: how fast the norm
actually decreases between the peak and grokking, divided by ηγ (it would be 1 if only weight decay moved the
weights).*

- In all 105 runs, grokking happens when the weight norm is between 80 and 86, whatever the group and γ. The peak
  during memorisation goes from about 126 at γ = 0.32 down to about 85 at γ = 3.16. That fits the "Goldilocks
  norm" idea.
- But the norm comes down about **20 times more slowly** than pure weight decay would give (the ratio on the right
  is around 0.05, not 1), I guess because the Adam update keeps pushing the weights back out. The naive formula
  predicts ηγt ≈ ln(126/83) ≈ 0.4, and I measure between 5 and 14.
- 1/γ can still hold if this slowdown factor is the same for every γ. For D_49 it is (0.049 → 0.048 from γ = 0.32
  to 2.15). For the abelian groups it drops by about a third (Z_97 0.049 → 0.032, Z_98 0.050 → 0.032, Z_7×Z_14
  0.065 → 0.041), and for D_47 by 18% (0.052 → 0.043). That's the same order as the exponents, which I found
  satisfying, but it only shows the two go together, not what causes what.

**8. D_49 also groks differently.** Its test accuracy rises more gradually: the ratio t(test ≥ 0.95) /
t(test ≥ 0.10) is 2.62 for D_49 against 2.0 for the abelian groups and 2.23 for D_47. And while it is still
memorising (steps 300 to 2,000 at γ = 1), D_49's test accuracy sits at or above chance (0.010 to 0.017, chance is
0.010), while all abelian groups sit below chance (0.001 to 0.005). D_47 has one seed of three above chance. My
guess is that dihedral groups pick up a cheap partial solution early (for example the rotation vs reflection bit,
which Chughtai et al. saw learned first for S_5), but I didn't test this.

![Test accuracy for every γ](figures/fig4_all_gamma_curves.png)
*Test accuracy (thick) and train accuracy (thin) for all 7 weight decays, seed 1. Memorisation doesn't depend on
γ, but the test curves move left as γ grows.*

## How the project went (and what I got wrong)

| Step | What I ran | What came out |
|---|---|---|
| 1 | Z_97 and D_49, 7 γ × 3 seeds | D_49 -1.00, Z_97 -0.80 |
| 2 | Z_98, to rule out order and primality | -0.80, same as Z_97 |
| 3 | Z_7 × Z_14, to rule out cyclicity | -0.78, same as Z_97 |
| 4 | D_47 pilot: 1 seed, 3 values of γ | slope -0.83, looked like an abelian group |
| 5 | D_47 full sweep, 7 γ × 3 seeds | -0.89 ± 0.21, in between |

Step 4 misled me. After the pilot I thought D_49 was the odd one out and that dihedral groups in general behave
like abelian ones. The full sweep (step 5) reproduces the 3 pilot runs exactly, so it wasn't a bug. On the
pilot's 3 values of γ, D_47's three seeds give slopes of -0.83, -0.87 and -1.05: the pilot just happened to use the
most "abelian-looking" seed. The spread between seeds of one group is about as large as the gap between the
groups, so one seed can't tell you which family a group belongs to. I kept the pilot in `results/pilot/d47/` as a
reminder.

## Limitations

- Only 3 seeds per setting, so all the tests have 2 to 4 degrees of freedom and the intervals are wide.
- One model (a one-layer MLP), one learning rate, one train fraction, and only one decade of γ. Omnigrok's
  modular addition result is for a transformer, so my -0.8 for Z_97 doesn't contradict them, it's a different model.
- Only two non-abelian groups, and both are dihedral. So I can't say anything about non-abelian groups in general.
- I never varied the learning rate, so I can't check whether only the product ηγ matters.
- I only looked at accuracies, losses and the weight norm. I did no analysis of what the network actually learns
  (which representations, and when).

## Open questions

- Is D_47 really in between, or is it like D_49 (or like the abelian groups)? More seeds for D_47 and D_49 would
  answer this. 4 more seeds each is about 2 hours on my laptop.
- If D_49 really is more extreme than D_47, is it because 49 = 7²? D_49 has 2×2 representations that are not
  faithful (their kernel contains r^7), so it maps onto the smaller group D_7, which could be learned first as a
  partial solution. D_47 has no such quotient. A dihedral group like D_45 (45 = 3²·5) vs other prime n would test it.
- What about a non-abelian group that isn't dihedral, like S_5 (which Chughtai et al. use)?
- Why does the norm drift so much more slowly than pure weight decay, and why does that slowdown change with γ for
  abelian groups but not for D_49? This is the part of the mechanism I don't understand at all yet.
- Is the "non-cyclic groups grok sooner" pattern in the constants real? It would need its own experiment, with
  more seeds and a correction for multiple comparisons.
- Does any of this survive with a transformer, other train fractions, or a wider range of γ?
- Which representations does the network learn, and in which order? Tracking Chughtai et al.'s character-based
  metrics during training could show whether D_49's slower rise in test accuracy comes from learning the
  representations one after the other.

## Repository layout

```
├── src/
│   ├── data.py          multiplication tables of Z_m, Z_m1 × Z_m2 and D_n, train/test split
│   ├── model.py         the MLP from Chughtai et al.
│   ├── train.py         one training run per (group, γ, seed), many runs in parallel
│   └── analysis.py      grokking times, fits, statistics, all figures and tables
├── configs/
│   ├── main.json        the main sweep (groups, γ values, seeds, hyper-parameters)
│   └── pilot_*.json     the pilot runs used to choose the setup
├── results/
│   ├── runs/            raw logs: one CSV (curves) + one JSON (settings) per run
│   ├── grok_times.csv   one row per run
│   ├── fits.json        all fits and tests
│   ├── results_tables.md  every table, readable
│   └── pilot/           pilot runs and their analysis
├── figures/             all figures
├── tests/               sanity checks (group axioms, model, training, fitting)
└── reproduce.py         runs the tests, all training runs and the analysis
```

## Reproducing

```
pip install -r requirements.txt
python reproduce.py                 # tests, then all 105 runs (~3.5 h on 4 CPU cores), then analysis
python reproduce.py --skip-train    # only redo the analysis from results/runs
```

Training skips runs whose results already exist, so it can be stopped and restarted. Runs are deterministic: the
same seed gives the same curves. Figures and `results/results_tables.md` are regenerated by the analysis step.

## References

- Z. Liu, E. J. Michaud, M. Tegmark. *Omnigrok: Grokking Beyond Algorithmic Data.* ICLR 2023. [arXiv:2210.01117](https://arxiv.org/abs/2210.01117)
- Z. Liu, O. Kitouni, N. Nolte, E. J. Michaud, M. Tegmark, M. Williams. *Towards Understanding Grokking: An Effective Theory of Representation Learning.* NeurIPS 2022. [arXiv:2205.10343](https://arxiv.org/abs/2205.10343)
- N. Nanda, L. Chan, T. Lieberum, J. Smith, J. Steinhardt. *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR 2023. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- B. Chughtai, L. Chan, N. Nanda. *A Toy Model of Universality: Reverse Engineering How Networks Learn Group Operations.* ICML 2023. [arXiv:2302.03025](https://arxiv.org/abs/2302.03025)
- Z. Zhong, Z. Liu, M. Tegmark, J. Andreas. *The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks.* NeurIPS 2023. [arXiv:2306.17844](https://arxiv.org/abs/2306.17844)
- Z. Liu. *Physics of AI: How to Begin* (blog post), which is where the idea of running small controlled experiments on toy models came from.
