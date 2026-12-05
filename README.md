# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ngntier/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-v2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ngntier/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-v2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records and ranks the new titles under 25,000 visits most likely to pass 100,000 visits within the following 30 days. It blends a ridge score over per-game growth signals with a 30-day forward-projection model (the log-multiplier view: breakouts gain far more than flat games relative to their current daily level), reads the week kind off the established games' aggregate drift, and answers the empty list in a no-breakout week.

## Run

```sh
python3 main.py
```

The program reads every `*.in` snapshot from `MAKEFUN_INPUT_DIR` (default `/input`) and writes the matching `*.out` answer to `MAKEFUN_OUTPUT_DIR` (default `/output`). Two explicit paths may be given instead: `python3 main.py <input.in> <output.out>`. Stdlib only, deterministic, no network.

## Method

- Per-game signals from the 14 daily counts (post-release days only): recent level, log-linear growth slope and its robust median-of-diffs twin, trend fit, last day vs peak, favourites share, session length, age, growth ratios, headroom to 100k. A capped level plus an over-level penalty rejects one-day launch spikes.
- A ridge score over those signals, blended by average rank with a 30-day projection score: P(30-day gain >= 100,000 - visits) from a fitted log-multiplier regression.
- Week kind from established games (visits >= 25,000): last-3-days vs first-3-days drift. Below 0.93 the week is a no-breakout week (empty list); at or above 1.18 it is viral (all 10 slots); otherwise 3 picks, 4 when the drift is at or above 1.03, or 6 when the 5th-highest projection probability is at least 0.15.

## Practice

12/13 on the kit's public examples (12/12 practice weeks at the 0.4 bar except p02, plus the brief example). See `main.py` for the fitted weights.
