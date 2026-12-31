# Reference Runs

A fresh set of runs with version 3.0.0 (individual voters as the default strategy engine, finding their moves by pooled discovery, valuing them on a belief around the poll and each weighing that value against a personal cost of voting insincerely; candidates chosen among the voters; the field as drawn by default, strategic nomination as a family of conditions), for comparison and as the base for new tests: the defaults, a large base, the main robustness tests, strategic nomination in several forms and a vse-sim-like setting. This file says how to make them again. It can also serve as the README of a repository of the results.

The set is chosen to show how robust the findings are, not to tune the model: the tests that only served to set the model's defaults (noise strength, dimensions and the like; see [journal.md](journal.md)) are not repeated. The parameters of the strategy engine are tested, since individual voters depend on them directly: the poll error sets how flat the chances are, the coordination how many of their camp a voter expects to act alike, the honesty cost how much a move must gain, and the reversal cost how much more a move must gain that goes against the voter's own preferences.

Strategic nomination is not part of the base. Its model is crude (nothing fixes the cost of a move, how often candidates reconsider, how far they foresee the result), and it changes the results a lot: most methods move towards the Condorcet corner, the methods that attract clones away from it. So it is run as a family of conditions from none to cheap moves in every round, and a method is read by the area its results span across them (`compare.py --trace`), with the conditions at the corners as the extremes. For that, the conditions should stay within what a real election could look like: a setting far outside it marks a corner of every method's area and says more about the setting than about the methods. The one deliberate extreme is the strategic share of 1 (every voter strategic), as the upper bound of strategy.

## Before Starting

- **One commit of the lab for everything.** Run all commands from the lab's folder at one commit and record it with the results:

  ```
  R=../bffl-runs                            # where the results go (a folder of its own)
  mkdir -p $R && git rev-parse HEAD > $R/lab-commit.txt
  python tests/test_methods.py              # the hand-built checks
  python tools/regression.py                # the same numbers as the stored reference?
  ```

  The regression check should end with "all equal"; methods or columns it lists as new or missing do not matter. If it finds differences in unchanged code, do not run it with `--update`: that would only store the new numbers as the reference. A few differing values can come from rounding on another machine and are no obstacle, as long as all runs are made on the same one; many mean that something is wrong with the commit or the installation ([running.md](running.md), Checking changes).

  Every results row also records the simulator version and a fingerprint of each method's results ([running.md](running.md), Safety), so `compare.py` can tell later whether runs belong to the same code.
- **Add-ons.** Move the test add-ons out of `addons/` (keep `ids.py` and `_template.py`), so the runs contain only the lab's methods.
- **Methods.** The tests use the set `extended`: the standard set, the strongest newer methods (ESR, DMS, Soft Minimax, Soft Minimax-40, MARS-T, IMDS, ESR-MARS) and Delegated 321 (36 methods), so every test shows them in all conditions. Asset voting (Asset, Asset-foresight) and Kemeny-Young are in none of the runs: special cases rather than serious proposals, and among the slowest to count. Delegated 321 differs from 321 only with laziness (the laziness and hard tests). The default run uses the plain standard set, as a user gets it.
- **The same elections everywhere.** All runs use seed 1, so a test that changes only strategy or ballots faces exactly the electorates of the base. The base has 4000 elections and every test 2000 (at least): a test's elections are the base's first 2000, and the base's other 2000 make the reference more precise. Since the tests are smaller than the base, the rank stability table has a second noise row for them ([analysis.md](analysis.md), rank stability).
- **Time it first.** Run `python run.py --elections 60 --methods extended --out timing`, subtract about 6 s for the fingerprints and the start, and divide by 60: **the whole set takes about 37 hours for every second an election takes**. The cost of each item is given below in **units**: one unit is 1000 elections of the extended set at the defaults. Measured on 2026-12-30 on two cores with the belief engine and temptation, 20 elections per condition: 0.8 s per election, so 13 minutes per unit; the same machine has been up to 1.6 times slower at busy times. Single elections differ a lot, so the units are good to about a fifth. The costliest settings, in units per 1000 elections: nomination in the race without a cost per move and with 6 rounds 5.7, 10 candidates 5.5, nomination in the race 2.9, clones only 3.4. The pooled engine, which does not work out temptation, is the cheapest (0.7).

## The Runs

```
# 1. Reference                                                            units
python run.py --out $R/defaults                                          # 0.1   200 elections, standard set
python run.py --elections 4000 --methods extended --manipulation --out $R/base           # 4.2
python run.py --elections 4000 --methods all --exclude extended inverse Asset Asset-foresight Kemeny-Young \
    --out $R/base-rest                                                   # 3.9     every other method and the references, same elections
python sweep.py --model ks-quinn --utility linear --strategic 0.5 1 --adaptive 0 --rounds 1 \
    --voters 40 --elections 15000 --max-score 10 --exits 0 --clones 0 --cands-vote 0 --methods 321 STAR Score \
    Approval "Ranked Pairs" Schulze IRV MJ MAV Borda Plurality --out $R/vsesim   # 5.8

# 2. Strategy
python sweep.py --strategic 0.5 1 --adaptive 0 --elections 2000 --methods extended --out $R/strategic-share  # 3.7
python sweep.py --coordination 0 0.1 0.5 --elections 2000 --methods extended --out $R/coordination        # 5.0
python sweep.py --honesty 0.02 0.2 --elections 2000 --methods extended --out $R/honesty                     # 3.6
python sweep.py --poll-error 1 4 --elections 2000 --methods extended --out $R/poll-error                   # 3.7
python sweep.py --reversal 0 10 --elections 2000 --methods extended --out $R/reversal                    # 3.2
python run.py --engine pooled --elections 2000 --methods extended --out $R/pooled                         # 1.3
python sweep.py --rounds 1 2 4 5 --elections 2000 --methods extended --out $R/rounds                       # 3.2     (one run)
python run.py --start previous --elections 2000 --methods extended --out $R/lockin                         # 1.9
python sweep.py --campaign 0 1 --engine arithmetic --strategic 0 1 --elections 2000 --methods extended --out $R/campaigns   # 7.3
python sweep.py --engine groups --strategic 0 1 --elections 2000 --methods extended --out $R/groups         # 6.1

# 3. Ballots and candidates
python sweep.py --lazy 0.25 0.5 --elections 2000 --methods extended --out $R/laziness                        # 3.6
python run.py --max-score 99 --elections 2000 --methods max-score --exclude inverse references --out $R/max-score   # 2.8
python run.py --exits 1 --clones 2 --race-cost inf --elections 2000 --methods extended --out $R/nomination-before   # 2.0
python sweep.py --exits 1 --clones 2 --race-cost 0.05 0 --elections 2000 --methods extended --out $R/nomination-race  # 12
python run.py --exits 1 --clones 2 --race-cost 0 --rounds 6 --elections 2000 --methods extended --out $R/nomination-free  # 11
python run.py --exits 1 --clones 0 --elections 2000 --methods extended --out $R/nomination-parts/exits      # 2.4     (optional)
python run.py --exits 0 --clones 2 --elections 2000 --methods extended --out $R/nomination-parts/clones     # 6.7     (optional)

# 4. Electorates
python sweep.py --model clusters field ks --elections 2000 --methods extended --out $R/models                # 6.1
python run.py --width 1.4 --elections 2000 --methods extended --out $R/width                                 # 1.7
python sweep.py --utility linear quadratic --elections 2000 --methods extended --out $R/utility              # 4.0
python sweep.py --cand-dispersion 0.8 1.2 --elections 2000 --methods extended --out $R/cand-dispersion         # 4.0
python sweep.py --cand-shift 0.5 1 --elections 2000 --methods extended --out $R/cand-shift                   # 4.5
python sweep.py --cands 4 8 10 --elections 2000 --methods extended --out $R/candidates                       # 17  (10 candidates: 11)
python run.py --voters 199 --elections 2000 --methods extended --out $R/voters                               # 2.1

# 5. Combined
python run.py --lazy 0.25 --cand-dispersion 0.8 --poll-error 4 --elections 2000 --methods extended \
    --out $R/hard                                                        # 2.3
```

About 136 units in all: 30 to 48 hours on two cores, about 8 to 12 on eight if the time falls in proportion (not measured). Nearly a third of that goes to the candidates and to nomination in the race; the analysis below adds about an hour. If that is too long, these come first (about 61 units): the defaults, the base, strategic share, coordination, honesty, reversal, poll error, groups, nomination before and in the race, the utility fall-off (width and utility), models and the vse-sim setting; the rest can follow. Every run can be interrupted and continued with the same command plus `--resume`; the same way, a finished run can be extended with a larger `--elections`.

**Also left out: the number of draws** (`--draws`): it only makes the expected gains more exact, and 200 instead of 50 changes little (journal, 2026-12-23).

**Left out, from the results of version 1.0.0** (findings.md of those runs): smaller polls (only the methods that strategy repairs, which the poll error test covers), 49 voters (the base's order of methods, as from noise), scores 0–9 (no clear change; the effect is at 0–99), width 2.8 (the same as width 1.4 and linear utility, further along), laziness 0.1 (hardly a change), 5, 7 and 9 candidates (the trends are monotone, the endpoints carry them), poll rounds beyond 5 (the result settles after the first rounds). Also left out: random variations of the moves (`--search`, no effect beyond noise in their first trial, journal 2026-10-31) and a lock-in test with nomination (the lock-in test runs on the field as drawn, like the base; nomination has its own family of runs).

**Temptation** ([analysis.md](analysis.md), Sincerity and temptation) is worked out by the belief engine only. The runs with another engine (pooled, campaigns, groups) have none: their points in the arrow plots are grey and the tables show —.

What each part answers:

| Part | Question |
|---|---|
| defaults | what a user gets with `python run.py`: the example to compare one's own runs with |
| base, base-rest | every method but Asset voting and Kemeny-Young on the same 4000 elections at the defaults (the reference methods too), with the manipulation test; the reference for all tests |
| vsesim | close to vse-sim: Quinn's hierarchical model as in its code, linear utility, 40 voters, scores 0–10, a fixed share of strategic voters answering one poll, a fixed field of candidates apart from the voters; vse-sim's methods |
| strategic-share | a fixed share of always-strategic voters (half, all) instead of adaptive voters |
| coordination | individual voters expecting nobody but themselves (0), a tenth or half of their camp to vote as they do, instead of a quarter (the base) |
| honesty | the cost of voting insincerely a third (0.02) and about three times (0.2) as large as in the base (0.06): much more and much less strategy |
| poll-error | voters treating polls as exactly as precise as their sampling error (1) or four times less precise (4), instead of twice: the poll error sets how flat the chances are, and so how much a move gains |
| reversal | no extra cost for reversing one's own preferences (0), and twice the base's (10): how much the results depend on this judgement, above all for IRV (push-over) and the score methods (exaggeration). The honesty cost stays, so the amount of strategy changes too |
| pooled | the engine that was the default until 2026-12-24 (moves valued on ten simulated polls, one cost for every kind of insincerity): how much the findings depend on the change |
| rounds | one, two, four and five poll rounds (three in the base), all from one run: does the result settle, now that voters learn from round to round how many follow? |
| lockin | the first poll from a previous election's strategic result (its ballots carried over to a field that can differ): can the electorate leave a strategic state? |
| campaigns | candidates recommending moves to their audience, with adaptive and with all voters strategic: how much coordination by campaigns changes. Campaigns need the arithmetic engine (`--engine arithmetic`), so the test brings its own baseline without campaigns (campaign 0), with adaptive and with all voters strategic |
| groups | the ranking groups (the engine of version 1.0.0) instead of individual voters, at the defaults and with all voters strategic: how much the findings depend on the strategy engine |
| laziness | truncated rankings, fewer approvals and scores: a moderate (0.25) and a strong (0.5) cut |
| max-score | the score range 0–99 against 0–5: how much the coarse scale costs |
| nomination-before | strategic nomination before the race only (as the defaults from 2026-11-03): candidates withdraw, re-enter or field clones when the result with sincere ballots favours them |
| nomination-race | nomination also between the poll rounds, judged by the polls: at a cost of 0.05 of a candidate's utility range per move, and at no cost |
| nomination-free | no cost and 6 poll rounds: enough rounds for every candidate to leave if it pays, the far end of the family |
| nomination-parts | (optional) exits only and clones only, in the race: which of the two moves a method's results |
| models | three other electorate models: clusters (close to the base's), field and ks (Quinn's model as in vse-sim's code is in the vsesim setting) |
| width, utility | how quickly utility falls with distance: the default (mode-like), wider (towards linear), linear (median) and quadratic (mean) |
| cand-dispersion | candidates somewhat more central or more spread out than the voters (0.8 and 1.2; since 2026-11-03 by who stands among the voters: rather the more central or the more extreme voters, see [model.md](model.md), Candidates who vote). The 2.1.0 runs used 0.5 and 2: across all conditions these gave the most extreme results by far and pushed the methods together, too far from any real field to weigh in a comparison |
| cand-shift | candidates half or one standard deviation of the voters further along the main dimension: candidates from one side (by who stands) |
| candidates | 4, 8 and 10 candidates (6 in the base), 2000 elections each; the base's 6 candidates are the first 6 of 8 and 10, with the same voters (nested electorates), so the comparison is paired |
| voters | 199 voters instead of 99 (polls of half the electorate): does the electorate's size matter, now that voters expect a share of their camp to act alike? The base's 99 voters are the first 99 of these 199 (nested electorates), so the comparison is paired |
| hard | several hard assumptions at once: candidates more central than the voters (dispersion 0.8; 0.5 in the 2.1.0 runs), laziness 0.25 and poor poll information (poll error 4) |

## Analysis

```
for t in strategic-share coordination honesty reversal poll-error pooled rounds lockin campaigns groups laziness nomination-before nomination-race nomination-free nomination-parts/exits nomination-parts/clones models width utility cand-dispersion cand-shift candidates voters hard; do
    python analyze.py $R/base $R/$t                   # -> $R/$t/analysis-vs-base/
done
python analyze.py $R/base                             # -> $R/base/analysis/: the base on its own (manipulation test)
python analyze.py $R/defaults                         # -> $R/defaults/analysis/
python analyze.py $R/base $R/base-rest --out $R/overview-all-methods
python analyze.py $R/base $R/base-rest $R/max-score --show max-score --hide inverse references --out $R/max-score
                                                      # -> $R/max-score/analysis-vs-base-base-rest/
python analyze.py $R/vsesim                           # -> $R/vsesim/analysis/
python analyze.py $R/base $R/width $R/utility --out $R/overview-utility
python compare.py $R --pairs "Approval:Plurality" "Supplementary vote:Plurality" "TTR:Supplementary vote" \
    "IRV:TTR" "IRV-3:TTR" "Approval cond. runoff:TTR" "Approval cond. runoff:Approval" \
    "Approval runoff:Approval cond. runoff" "BTR-score:IRV" "IMDS:INS" "BTR-score:Smith//Score" \
    --trace Plurality TTR IRV Approval Score BTR-score Minimax "Soft Minimax-D" --trace-together
                                                      # -> $R/comparison/: every method over all conditions, with the pairs
                                                      #    and the traced methods' areas across the conditions
python tools/show_electorates.py --sav --model noise clusters field ks --out $R-electorates
                                                      # the models' electorates without methods; beside $R, since
                                                      #    compare.py refuses folders in it that are not runs
```

`compare.py` counts every condition once and refuses runs of different code (fingerprints), so it should run cleanly on this folder. It uses the same bootstrap draws as analyze.py, so its dominance calls agree with the single reports. To read the vse-sim numbers against vse-sim's own, note the different zero point: the lab's VSE is 0 for a random ballot, vse-sim's for a random candidate ([analysis.md](analysis.md), Axes; the report gives a random candidate's value on the lab's scale).

## What to Publish

The results files are large: about 75 MB per 1000 elections of the extended set, more for sweeps over poll rounds (one set of rows per number of rounds) and in all about 8 GB. A results repository can hold this file, `lab-commit.txt`, the `defaults` run complete (its `elections.csv` is about 11 MB), and of every other run its `command.txt` and its analysis folders (`report.md`, `summary.csv`, plots), plus `comparison/`, the `overview-*` folders and the electorates. With the commit and the commands here, anyone can make the full results again: every election depends only on its parameters, seed and number, so the same commands give the same numbers.

A `.gitignore` for that:

```
*/elections.csv
*/runs/
!defaults/elections.csv
```
