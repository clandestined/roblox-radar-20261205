# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/clandestined/roblox-radar-20261205/rank.svg)](https://make.fun)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/clandestined/roblox-radar-20261205/reward.svg)](https://make.fun)

An offline forecaster for the make.fun bounty "Undervisited Radar: Rank the
Next Roblox Breakout" ($500, sponsor Janzen Madsen). It reads one JSON snapshot
of Roblox game records and writes a ranked shortlist (max 10) of the games
under 25,000 total visits most likely to pass 100,000 visits within 30 days.

## Run

```
python3 main.py <snapshot.in> <answer.out>
```

With no arguments it reads the single `*.in` file under `$MAKEFUN_INPUT_DIR`
(default `/input`) and writes `<id>.out` under `$MAKEFUN_OUTPUT_DIR`
(default `/output`), as the program/v1 grader invokes it. Python 3.13,
stdlib only, deterministic, runs in well under the 2-second cap.

## Approach

A logistic model on 12 per-game features, fitted on the kit's 12 practice
snapshots (68 breakouts / 1,374 eligible games after the hard rejects).
Strongest signals: the projected 30-day total (recent level x sustained
growth vs the 100k gap), the jump of the recent level over the game's
established base (2.5-6x is a real ramp, 10x+ is a spike), clean steady
growth in both halves of the 14-day window (log-slope near 0.17/day), and
staying power (favorites share, session length). Slopes are measured over the
nonzero days only, so a young launch's leading zeros don't fake a steep slope.

Two hard rejects (zero breakouts with either in all 12 practice snapshots):
a faded spike (a day in the first 11 days >= 1.5x the recent level) and a
last day below 70% of the recent 3-day level.

Week kind is read off platform drift (last-3-days / first-3-days total daily
visits, all games and established games only). A week where nothing broke out
drifts down, so those weeks get an empty list (passed only by an empty list).
A viral week gets the full 10 picks; otherwise the list length follows the
number of strong candidates, because the nDCG denominator grows with list
length.

## Validation (leave-one-snapshot-out, 12 practice snapshots)

Mean nDCG 0.66, 11/12 practice tests pass at the 0.4 bar; all three
no-breakout weeks score 1.0 (empty list). The one miss is a quiet week whose
two breakouts include a 3-day-old launch with a declining 3-day series.
