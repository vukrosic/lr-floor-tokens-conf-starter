# The Best Final Learning Rate Follows Run Length, Not Tokens per Parameter

## Abstract

Where a learning-rate schedule should end depends on how long training runs, not on how many tokens each parameter sees. A cosine schedule ends at a floor, a fraction of its peak rate. Bergsma et al. (2025) found that decaying to zero beats a 10% floor by more as tokens per parameter grow, which suggests that this ratio sets the best floor. We sweep the floor from 0 to 1 at 4 widths (8 thousand to 400 thousand non-embedding parameters) and 4 run lengths, tuning the peak rate per floor, in 732 small-scale Muon runs. Zero is never the best floor. The best floor falls as runs get longer and is interior in 15 of 16 settings; the shortest run of the smallest model prefers a constant rate. At a fixed run length, wider models want a slightly lower floor, the opposite of what tokens per parameter predicts. Cosine to zero loses 0.086 nats against the best floor per setting. The longest runs are 400 steps, there is no Adam-only control, and steps and tokens are not yet separated.

![](figs/fig1_floor_vs_tpp.png)

**Figure 1.** The best floor falls with run length at every width, but tokens per parameter does not line the widths up. (a) Width 32 (26,816 non-embedding parameters): validation loss above the best floor of each run length, against the floor (final learning rate divided by peak learning rate); each point is the best of 3-5 peak rates; stars mark the best floor on the grid. The vertical axis is linear below 0.005 and logarithmic above. (b) Best floor (a parabola through the lowest point and its two neighbours) against tokens per non-embedding parameter T, one line per width. The dashed line is one log-linear fit through all 16 points; it explains 0.5% of the variance. Width 16 at 50 steps sits at the edge of the range (floor 1, a constant rate).

## 1 Introduction

A learning-rate schedule warms up to a peak rate and then decays. With a cosine schedule the last step uses a floor times the peak, where the floor is a number between 0 and 1. For example, with a peak of 0.02 and a floor of 0.1, the run ends at 0.002. Common choices are a 10% floor (Hoffmann et al., 2022) and decay to zero (Bergsma et al., 2025), and the choice is usually made once and kept for every model size and run length.

Bergsma et al. (2025) showed at 111 million to 1.7 billion parameters that linear decay to zero beats a 10% floor and that the gain grows with tokens per parameter. A natural reading is that the best floor is a function of tokens per parameter: short runs of large models would want a high floor, long runs of small models a floor near zero. They compared two floors, so the best floor as a curve, and the variable that sets it, were left open.

We measure the best floor at 4 widths crossed with 4 run lengths, give every floor its own best peak rate, and ask which variable sets it. We find:

1. **Zero is never the best floor here.** In all 16 settings the best floor lies between 0.14 and 1.0, and decaying to zero costs 0.026-0.143 nats against it. Even a 10% floor beats zero in every setting (Section 3.1).
2. **The best floor follows run length, not tokens per parameter.** One line in the logarithm of run length explains 62% of the variance in the best floor; one line in the logarithm of tokens per parameter explains 0.5%. At a fixed run length, a larger model wants a slightly lower floor, while the ratio predicts a higher one (Section 3.2, Figure 1).
3. **Steps or tokens is not settled.** At batch 32 the best floor is lower than at batch 8 with the same number of steps in all 4 settings, and closer to batch 8 with the same tokens in 3 of 4; pooled, tokens and steps fit about equally well (Section 3.3, Figure 2).
4. **Published schedules lose 0.03-0.09 nats.** A 20% linear cooldown to zero and cosine to 10% are the best of five published choices; a run-length rule fitted to these settings loses 0.005 (Section 3.4).

Who it is for: anyone who sets the final learning rate of small-scale runs, or fits scaling laws from runs that all share one schedule.

Closest paper: Bergsma et al. 2025, "Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs" (arXiv 2502.15938).

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains, with the same peak rate. Text is FineWeb-Edu (Penedo et al., 2024) with a BPE vocabulary of 1,024 tokens.

**Grid.** 2 layers, a 64-token window and batch 8 (512 tokens per step). Widths 16, 32, 64 and 128 give 8,288, 26,816, 106,880 and 402,176 non-embedding parameters (41,056 to 664,320 in total). Run lengths are 50, 100, 200 and 400 steps (26 to 205 thousand tokens), so tokens per non-embedding parameter span 0.06 to 25. The schedule warms up linearly over the first 5% of steps, then follows a cosine from the peak down to floor times peak. Floors are 0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7 and 1.0 (1.0 is a constant rate after warmup).

**Peak rate per floor.** Each (width, run length, floor) gets 3-5 peak rates spaced by factors of 2 between 0.0025 and 0.08; we keep the lowest validation loss. Where the best rate sat at the end of the swept values, we added the next value. One of 128 floor cells (width 128, 400 steps, floor 0.5) still has its best rate at the lowest value tried; it is not the best floor of its setting. Validation loss is measured on the same 16,384 held-out tokens for every run.

**Best floor.** A parabola through the lowest point on the floor grid and its two neighbours gives the best floor, clamped to the swept range.

**Comparison schedules.** Linear decay to zero (warmup, then a straight line to zero) and a 20% linear cooldown to zero (warmup, constant peak, then a straight line to zero over the last 20% of steps), each at the best floor-0 peak rate times 0.5, 1 and 2. A batch-32 arm repeats the floor sweep at widths 16 and 32 for 50 and 100 steps.

**Runs.** 737 new runs on one core of a laptop CPU, plus 9 reused floor-0 runs from earlier packs. The 14 runs at 800 steps are left out because they exceeded 10 s; 20 runs at 400 steps took 10-15 s under machine load and are kept. 732 runs enter the analysis.

## 3 Results

### 3.1 Zero is never the best floor

| width | 50 steps | 100 steps | 200 steps | 400 steps | loss of floor 0 above best (nats) |
|---|---|---|---|---|---|
| 16 | 1.00 (edge) | 0.79 | 0.33 | 0.19 | 0.135 / 0.109 / 0.067 / 0.026 |
| 32 | 0.55 | 0.39 | 0.37 | 0.14 | 0.143 / 0.106 / 0.075 / 0.030 |
| 64 | 0.79 | 0.38 | 0.23 | 0.23 | 0.105 / 0.108 / 0.065 / 0.054 |
| 128 | 0.39 | 0.43 | 0.23 | 0.18 | 0.118 / 0.120 / 0.071 / 0.046 |

**Table 1.** Best floor for each width and run length, and the loss of decaying to zero above the best floor (one value per run length, 50 to 400 steps).

The best floor is above zero in every setting and above 0.1 in every setting. The cost of floor 0 shrinks with run length, from 0.105-0.143 nats at 50 steps to 0.026-0.054 at 400 steps, which matches the direction of Bergsma et al.'s result that the gap between decay to zero and a 10% floor depends on how long the run is. Here the gap has the opposite sign at every point: the 10% floor wins, by 0.024-0.076 nats (Figure 2b). At these run lengths the end of training is not long enough for a low rate to pay off.

### 3.2 Run length sets the best floor, tokens per parameter does not

Within each width the best floor falls as the run gets longer (Figure 1b), with 3 or 4 interior points per width. Across widths, tokens per parameter does not line the points up: width 16 at 3 tokens per parameter wants a constant rate, while width 128 at 0.06 tokens per parameter wants 0.39. One line in log tokens per non-embedding parameter explains 0.5% of the variance, one line in log tokens per total parameter 3.9%, and one line in log run length 62%.

A two-variable fit, floor = a + b log10(steps) + c log10(non-embedding parameters), gives b = -0.57 ± 0.10 and c = -0.13 ± 0.05 (R² 0.73). If tokens per parameter set the floor, c would equal -b = +0.57. The fitted c has the other sign: a model 48 times larger, at the same run length, wants a floor about 0.2 lower, not higher. The fit crosses zero near 760 steps (390 thousand tokens), past the longest runs tested.

### 3.3 Steps or tokens

![](figs/fig2_tokens.png)

**Figure 2.** Against training tokens the four widths follow one falling trend, and the gain of a floor above zero shrinks. (a) Best floor against training tokens; circles are batch 8, open squares are widths 16 and 32 at batch 32 (50 and 100 steps). The dashed line is one log-linear fit through all 20 points (R² 0.54; the same fit against steps gives 0.51). (b) Loss gain over floor 0 of the best floor (solid) and of floor 0.1 (dotted), against training tokens.

Batch 8 runs cannot tell steps from tokens, since tokens are 512 times steps. At batch 32, the same number of steps carries 4 times the tokens. In all 4 batch-32 settings the best floor is lower than at batch 8 with the same steps (for example 0.25 against 0.79 at width 16, 100 steps), and in 3 of 4 it is closer to batch 8 with the same tokens. Pooled over 20 settings, tokens (R² 0.54) and steps (R² 0.51) explain the best floor about equally well. We claim run length and leave steps against tokens open.

### 3.4 Published schedules on this grid

| # | Schedule | Source | Mean loss above best floor (nats) | Settings where it wins |
|---|---|---|---|---|
| 1 | Cosine to zero | Loshchilov and Hutter (2017) | 0.086 | 0 of 16 |
| 2 | Linear decay to zero | Bergsma et al. (2025) | 0.050 | 0 of 16 |
| 3 | Cosine to 10% of peak | Hoffmann et al. (2022) | 0.034 | 1 of 16 (ties) |
| 4 | 20% linear cooldown to zero | Hägele et al. (2024) | 0.031 | 1 of 16 |
| 5 | Constant rate | Hägele et al. (2024), no cooldown | 0.071 | 1 of 16 (edge) |
| | Run-length rule, fitted on these settings | this paper | 0.005 | in-sample |

**Table 2.** Each schedule at its best peak rate, scored as the loss above the best cosine floor of each setting, averaged over 16 settings. The run-length rule is the floor from the log-steps fit of Section 3.2; it is fitted on the same settings, so its score is optimistic.

Linear decay to zero beats cosine to zero by 0.036 nats on average, in line with Bergsma et al., but both lose to a floor. The 20% cooldown is the strongest published schedule in most short runs and falls behind cosine to 10% in the longest ones. A constant rate comes within 0.01 nats of the best only in runs of 100 steps or fewer at widths 16-64.

## 4 Related work

Bergsma et al. (2025) compare linear decay to zero with a 10% floor at 111 million to 1.7 billion parameters and find that decay to zero wins by more at higher tokens per parameter; they explain the result with a view of the weights as an average of updates. Our small-scale grid measures the full best-floor curve and finds that run length, not the ratio, carries the effect, and that at 26-205 thousand tokens a floor above zero still wins. Hoffmann et al. (2022) set the cosine cycle to the run length and decay to 10% of peak. Hägele et al. (2024) show that a constant rate followed by a short cooldown matches cosine, and Hu et al. (2024) use a warmup-stable-decay schedule for MiniCPM. Tissue et al. (2024) fit a loss law with an annealing-area term in which the benefit of a low final rate grows with training length, which agrees with a run-length rule. Schaipp et al. (2025) derive convex-optimization bounds that favour decay to zero after a cooldown. None of these vary the floor as a continuous knob against model size and run length.

## 5 Limits and open questions

The longest runs are 400 steps, and the fit puts the zero crossing just past the grid, so whether the best floor reaches zero, levels off or keeps falling at long runs is untested. All models are below 0.7 million parameters with a 1,024-token vocabulary, and no GPU check has been run. There is no Adam-only control, so the result may depend on Muon. Warmup is 5% of the run, which is 2-3 steps in the shortest runs. Each floor gets 3-5 peak rates, so part of the floor effect may be a coarse peak-rate grid. The batch arm has 4 settings and does not separate steps from tokens. The best floor is read from a parabola through three grid points, which moves it by up to 0.1. Open questions are in direction/IDEAS.md.

## References

- Bergsma, S., Dey, N., Gosal, G., Gray, G., Soboleva, D., and Hestness, J. Straight to zero: Why linearly decaying the learning rate to zero works best for LLMs. arXiv:2502.15938, 2025.
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. Training compute-optimal large language models. arXiv:2203.15556, 2022.
- Hägele, A., Bakouch, E., Kosson, A., Ben Allal, L., Von Werra, L., and Jaggi, M. Scaling laws and compute-optimal training beyond fixed training durations. arXiv:2405.18392, 2024.
- Hu, S., Tu, Y., Han, X., He, C., Cui, G., Long, X., et al. MiniCPM: Unveiling the potential of small language models with scalable training strategies. arXiv:2404.06395, 2024.
- Loshchilov, I. and Hutter, F. SGDR: Stochastic gradient descent with warm restarts. ICLR 2017. arXiv:1608.03983.
- Tissue, H., Wang, V., and Wang, L. Scaling law with learning rate annealing. arXiv:2408.11029, 2024.
- Schaipp, F., Hägele, A., Taylor, A., Simsekli, U., and Bach, F. The surprising agreement between convex optimization theory and learning-rate scheduling for large model training. arXiv:2501.18965, 2025.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
