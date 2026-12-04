# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/vyan0089-afk/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/vyan0089-afk/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks the under-25,000-visit Roblox games most likely to pass 100,000 visits
within 30 days. One file, `main.py` (Python 3.13, stdlib only): it reads a
snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` (at most 10
eligible game ids, likeliest first) to `/output/<id>.out`.

## How it works

A logistic model fitted on the kit's 12 practice snapshots. Per game it uses
a spike-robust recent level (median of the last 3 nonzero days, winsorized;
a single day more than 3x the median of the 3 days before it is treated as a
spike and the level falls back to pre-spike days), 7-day growth, favorites
share, average session length, and age. A snapshot-level platform-drift
feature (total visits in the last 3 days over the first 3) calibrates the
week: when the platform is flat (drift below 1.08) the answer is an empty
list, which is the only passing answer on a week where nothing breaks out.
The list itself follows a marginal rule: a pick is added only while its
breakout probability beats the expected score it would dilute, so quiet
weeks get short lists and viral weeks get ten.

## Run it

```sh
python3 main.py <snapshot.in> <answer.out>
```

With no arguments it reads the single `*.in` file in `/input` and writes the
matching `*.out` in `/output`, as the grader runs it. Deterministic: two
runs write byte-identical output. About 40 ms per snapshot.
