# Research direction

- Question (one sentence): How does the best final learning-rate floor (the fraction of peak a cosine schedule ends at) change with tokens per parameter?
- One-sentence result: The best floor is never zero at 26-205 thousand tokens and falls with run length, while tokens per parameter does not predict it (wider models at the same run length want a slightly lower floor).
- Findings (numbers, runs, how they were checked):
  - 732 runs (723 new, 9 reused), 16 settings (widths 16/32/64/128 = 8,288 to 402,176 non-embedding parameters; 50/100/200/400 steps at batch 8), 8 floors from 0 to 1, 3-5 peak rates per floor.
  - Best floor 0.14-1.0, interior in 15 of 16 settings (width 16 at 50 steps prefers a constant rate). Floor 0 costs 0.026-0.143 nats; floor 0.1 beats floor 0 in all 16.
  - R² of best floor against one line: log run length 0.62, log tokens per non-embedding parameter 0.005, log tokens per total parameter 0.039.
  - Two-variable fit: floor = a + b log10(steps) + c log10(non-embedding params), b = -0.57 ± 0.10, c = -0.13 ± 0.05 (tokens per parameter would need c = +0.57).
  - Batch-32 arm (widths 16/32, 50/100 steps): best floor below batch 8 at the same steps in 4 of 4, closer to batch 8 at the same tokens in 3 of 4; pooled R² tokens 0.54, steps 0.51.
  - Published schedules lose 0.031 (20% cooldown) to 0.086 (cosine to zero) nats on average; a fitted run-length rule loses 0.005 in-sample.
  - Checked by: every floor gets its own peak rate; peak-rate edges extended until interior (one non-best floor cell still at the lowest rate); reproduce.sh reruns 11 cells against stored losses.
- Who it is for (one sentence): Anyone setting the final learning rate of small-scale runs, or fitting scaling laws from runs that share one schedule.
- What is not shown yet: runs longer than 400 steps (the fit crosses zero near 760 steps), an Adam-only control, fixed-length warmup, steps against tokens, a GPU check at 1-20M parameters, other data.
