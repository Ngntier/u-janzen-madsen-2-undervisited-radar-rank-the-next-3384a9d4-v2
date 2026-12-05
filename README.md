# Undervisited Radar v2

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ngntier/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-v2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ngntier/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-v2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty. It reads one snapshot of Roblox game records and writes a ranked shortlist (at most 10) of the eligible games — under 25,000 total visits — most likely to pass 100,000 visits within the 30 days after the snapshot.

## How it works

- **Logistic-regression scorer** over 26 robust per-game trajectory features, fitted on the 12 public practice snapshots: recent level (medians, immune to one-day spikes), a Theil–Sen growth slope with shrinkage for young games, favorites/visits ratio and session length as staying-power signals, age, closeness to the 100k line, and a geometric-mean 30-day growth projection.
- **Rank ensemble**: the final order blends the logistic rank (0.9) with the rank by the growth-projection score (0.1), which rescues steady growers the pure classifier underrates.
- **Week-kind detection**: the platform drift of established games (visits ≥ 25,000) tells quiet/normal/viral weeks apart from no-breakout weeks. Below a drift of 0.93 the answer is the empty list — an empty list scores 1 on a no-breakout week, any pick scores 0.
- **Adaptive list length** by drift band (quiet 4, normal 5–6, viral 10): extra picks past the breakout count only dilute the NDCG score.

## Practice results (kit checker, bar 0.4)

12/13 passed — ex1 1.00, p01 0.23, p02 0.55, p03 0.77, p04 0.65, p05 0.57, p06 0.43, p07 0.62, p08 0.93, p09 0.81, p10–p12 1.00 (empty, correctly detected no-breakout weeks). Leave-one-case-out estimate for the same design was 11/12 at the 0.4 bar.

## Run

```sh
python3 main.py /input/<id>.in /output/<id>.out
```

With no arguments it reads the single `*.in` file in `/input` and writes `/output/<id>.out`. Python 3.13, standard library only, deterministic (no randomness, no network, no wall-clock use).
