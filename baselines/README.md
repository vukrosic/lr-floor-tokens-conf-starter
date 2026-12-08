# Baselines: five published final-learning-rate choices

Score on this pack's test: loss above the best cosine floor of each setting (validation loss, nats), each schedule at its own best peak rate, averaged over the 16 settings (4 widths x 50/100/200/400 steps, batch 8). Lower is better; 0 means the schedule matches the best floor everywhere. Numbers come from runs/summary.json (baselines).

| # | Method or rule | Source | What it predicts | How to score it here | Score |
|---|---|---|---|---|---|
| 1 | Cosine to zero | Loshchilov and Hutter 2017, SGDR (arXiv:1608.03983) | Decay the rate to 0 at the end of every run | Cosine floor 0, best of 3-5 peak rates | 0.086 (wins 0 of 16) |
| 2 | Linear decay to zero | Bergsma et al. 2025, Straight to Zero (arXiv:2502.15938) | A straight line to 0 beats any floor, more so at high tokens per parameter | Warmup-stable-decay rule with decay share 0.95, peak at 0.5/1/2 times the best floor-0 rate | 0.050 (wins 0 of 16) |
| 3 | Cosine to 10% of peak | Hoffmann et al. 2022, Chinchilla (arXiv:2203.15556) | Floor 0.1 for every run | Cosine floor 0.1, best of 3-5 peak rates | 0.034 (ties 1 of 16) |
| 4 | 20% linear cooldown to zero | Hägele et al. 2024 (arXiv:2405.18392); Hu et al. 2024, MiniCPM (arXiv:2404.06395) | Constant rate, then linear decay to 0 over the last 20% matches or beats cosine | Warmup-stable-decay rule with decay share 0.2, peak at 0.5/1/2 times the best floor-0 rate | 0.031 (wins 1 of 16) |
| 5 | Constant rate, no cooldown | Hägele et al. 2024, no-cooldown arm (arXiv:2405.18392) | Without a cooldown the run ends worse | Cosine floor 1.0, best of 3-5 peak rates | 0.071 (wins 1 of 16, at the grid edge) |
| | Run-length rule (extra row, this pack) | floor = 1.63 - 0.57 log10(steps), clamped to 0-1 | Best floor falls with run length | Fitted on the same 16 settings (in-sample), nearest swept floor | 0.005 |
| | Best floor per setting (extra row) | this pack | | Oracle | 0 |

Per-setting excess for every row is in runs/summary.json. Rows 2 and 4 use only 3 peak rates around the floor-0 best, so they may be slightly underestimated.
