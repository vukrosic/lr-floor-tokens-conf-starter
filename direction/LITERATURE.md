# Closest published work

Verdict: PARTLY KNOWN, narrow claim.

Closest paper: Bergsma et al. 2025 (arXiv 2502.15938, "Straight to Zero"): with Adam-type training at 111M-1.7B parameters and a tuned peak learning rate, linear decay to zero beats decay to 10% of peak, and the gain grows with dataset size (tokens per parameter). They compare two floors (0 and 0.1), not the best floor as a curve, and do not separate tokens per parameter from step count.

Also close: Hoffmann et al. 2022 (arXiv 2203.15556): cosine to 10% of peak, cycle length matched to the run. Hägele et al. 2024 (arXiv 2405.18392): constant rate plus cooldown matches cosine. Tissue et al. 2024 (arXiv 2408.11029): loss law with an annealing-area term, which predicts that a lower floor helps more in longer runs. Schaipp et al. 2025 (arXiv 2501.18965): convex-theory bounds favour decay to zero with a cooldown. No hit measured the best floor against tokens per parameter under Muon, or below 1M parameters.

Gap this starter takes: the full curve of best final-learning-rate floor (0 to 0.7 of peak, peak rate tuned per cell) against tokens per parameter, at 4 widths (about 7k-400k non-embedding parameters) crossed with 5 step counts under Muon, and a test of whether tokens per parameter or step count is the variable that sets it. Must not repeat wsd-decay-share (decay length), sqrt-cooldown (decay shape) or early-curve-predict.
