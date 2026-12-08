<!-- starter-top:start -->
# The Best Final Learning Rate Follows Run Length, Not Tokens per Parameter

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 11 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_floor_vs_tpp.png)

**Question:** How does the best final learning-rate floor (the fraction of peak a cosine schedule ends at) change with tokens per parameter?

**Result:** The best floor is never zero at 26-205 thousand tokens and falls with run length, while tokens per parameter does not predict it (wider models at the same run length want a slightly lower floor).

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/lr-floor-tokens-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/lr-floor-tokens-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/lr-floor-tokens-conf-starter
cd lr-floor-tokens-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each question can start the same day on a laptop. Commands use the pack's protocol (2 layers, sequence 64, batch 8, cosine schedule with 5% warmup, Muon plus Adam), with the floor set by the min-lr-fraction flag of the training script.

**Where does the best floor reach zero?** The run-length fit predicts zero near 760 steps (390 thousand tokens at batch 8). Run width 16 and 32 at 800, 1,600 and 3,200 steps, floors 0 / 0.05 / 0.1 / 0.2, peak rates 0.01 / 0.02 on a machine where these runs take under 10 s. A best floor still above 0.05 at 3,200 steps would break the log-run-length fit.
   `python3 testbed/train.py --d 32 --layers 2 --seq 64 --batch 8 --steps 1600 --lr 0.02 --min_lr_frac 0.1 --eval_tokens 16384 --tag f01_s1600`

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "The Best Final Learning Rate Follows Run Length, Not Tokens per Parameter".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter: where should a cosine learning-rate schedule end? We sweep the final learning rate (the floor, as a fraction of the peak) from 0 to 1 at 4 widths (8 thousand to 400 thousand non-embedding parameters) and 4 run lengths (50 to 400 steps), give every floor its own best peak rate, and ask whether tokens per parameter or run length sets the best floor. In 732 small-scale runs trained with Muon, zero is never the best floor; the best floor falls from 0.4-1.0 at 50 steps to 0.14-0.23 at 400 steps, and tokens per parameter explains 0.5% of its variance against 62% for run length. Wider models at the same run length want a slightly lower floor, the opposite of what the ratio predicts.

Closest paper: Bergsma et al. 2025, "Straight to Zero" (arXiv 2502.15938).

**No GPU check yet.** All runs are below 0.7 million parameters on one laptop CPU core, the longest run is 400 steps, there is no Adam-only control, and steps and tokens are not separated (the batch-32 arm leans toward tokens in 3 of 4 settings).

## What is inside

| Path | What it is |
|---|---|
| PAPER.md, PAPER.pdf | The paper (two-column ICML preprint, built by the script in paper/). |
| testbed/ | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices, Adam on embeddings, head and norms; cosine, constant and warmup-stable-decay schedules with a final-rate floor. One JSON row per run. |
| data/ | FineWeb-Edu tokens, vocabulary 1,024, built by the data script in testbed/. |
| runs/ | Every new run (new), the 9 reused floor-0 runs from the shared run index (index rows), the grid files (grids/) and the summary: per setting the loss at each floor, best peak rate, best floor, fits, baselines and the batch test. |
| analysis/ | The floor analysis (summary, both figures and the check grid), the grid runner (at most 2 trainers at once) and the reproduction check. |
| baselines/README.md | 5 published schedules scored on this grid. |
| direction/ | DIRECTION.md (result), IDEAS.md (open questions), LITERATURE.md (closest papers). |
| figs/ | Figure 1 (loss against floor at width 32; best floor against tokens per parameter) and Figure 2 (best floor against tokens with the batch-32 arm; gain over floor 0). |
| grid file and reproduce.sh (top level) | The check protocol: 11 runs at floors 0, 0.1 and 0.3 in four settings, 1-9 s each, compared with the stored losses. |

## Quick start

Install the packages in requirements-train.txt, then run reproduce.sh. On the first run it builds the tokenized data; then it trains the 11 check runs (about 40 s on one core) and prints each loss next to the stored value. The floor analysis script in analysis/ rebuilds the summary and both figures from the stored runs without training.

A single run is one call of the training script in testbed/ with width, layers, window, batch, steps, peak rate and floor (the min-lr-fraction setting). A width-32, 200-step run takes about 3 s on one core of an M-series Mac.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
