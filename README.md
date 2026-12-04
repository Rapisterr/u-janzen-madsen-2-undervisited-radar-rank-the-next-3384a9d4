# Undervisited Radar

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty on make.fun.

## What it does

`main.py` reads one snapshot of Roblox game records from `MAKEFUN_INPUT_DIR/<id>.in` (default `/input/<id>.in`) and writes a ranked shortlist of the eligible games (under 25,000 total visits) most likely to pass 100,000 visits within the next 30 days to `MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output/<id>.out`).

## How it works

For every eligible game it fits a log-linear trend to the 14 daily visit counts, then predicts the game's average daily visits over the 30 days after the snapshot with a regression trained on the 12 public practice snapshots. The features are the recent visit level, the growth slope, the drift-adjusted slope, acceleration, pace toward 100k, favorites share, session length, age, history length, a spike-fade flag, the last-day ratio, trend noise, and the share of total visits inside the window, plus interactions. A game's breakout probability is the probability that its predicted future daily average clears `(100,000 - visits) / 30`.

The platform's median growth slope across all games in the snapshot reveals the week kind (viral weeks drift up, quiet weeks drift down, nothing weeks drift down hardest), which sets how many picks to list: nothing weeks get an empty list (any pick scores 0 there), quiet weeks at most 3, normal weeks at most 4, viral weeks at most 10. Only games with a breakout probability above 0.10 are listed.

The program is pure Python 3 standard library, deterministic, and runs in well under 0.2 seconds per snapshot.

## Dev results (13 public examples, reference checker)

- ex1: 1.0000 (pass, bar 1.0)
- p01: 0.2961 (fail, bar 0.4)
- p02: 0.7654 (pass)
- p03: 0.7654 (pass)
- p04: 0.5087 (pass)
- p05: 0.6367 (pass)
- p06: 0.5667 (pass)
- p07: 0.7878 (pass)
- p08: 0.8007 (pass)
- p09: 0.6122 (pass)
- p10: 1.0000 (pass)
- p11: 1.0000 (pass)
- p12: 1.0000 (pass)

12 of 13 examples pass, for 92 of 100 dev points. Every run is byte-identical across repeated runs, and each case runs in about 0.06 seconds (cap 2 seconds).

## Files

- `main.py` — the entrypoint
- `prompt.txt` — the bounty instruction
- `LICENSE` — MIT
