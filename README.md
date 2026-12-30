# Ballot Front Finder Lab

A simulator for comparing single-winner voting methods: plurality, runoffs, IRV, Condorcet methods, score and approval methods and their hybrids, 64 in all (one of them, IDS, as an add-on; more can be added), plus seven reference methods and eight test methods. A standard set of 29, the most discussed and the strongest, is what a run uses unless told otherwise. It asks how good the winner of each method is, not only when everyone votes honestly but also when voters respond strategically to polls, and how honest voters can afford to be under each method.

[Results](https://github.com/CasimirKaPazi/Ballot-Front-Finder-Lab-Results) in a separate repository.

**The question.** Every voting method turns ballots into a winner, and every method can be gamed to some degree. Comparisons with honest ballots alone flatter methods that are easy to manipulate; comparisons under fully rational strategy depend on assumptions nobody believes. This lab places voters in between: some of them read polls and adjust their ballots when it pays, the way people vote tactically in real elections, and it measures what the method makes of that.

**How a simulation runs.**

1. **An electorate.** Voters and candidates are points in an issue space (by default six issues, with voters gathered in clumps within clumps). A voter likes a candidate less the farther away they are. Each election draws a new electorate ([model](docs/model.md), Electorates).
2. **Honest ballots.** Each voter fills in the method's ballot sincerely: a name, a ranking, approvals or scores, depending on the method ([model](docs/model.md), Ballots and sincere voting).
3. **Poll rounds.** Polls show the totals a real poll could publish, from a sample of the electorate. The moves that pay are found for each kind of voter (by their order of the poll's top three), by counting the published polls again as if part of them made the move; each voter weighs those moves with their own preferences and makes one if its gain exceeds their personal cost of voting insincerely, else stays sincere; everyone answers the same poll at once, and the next poll shows the new ballots ([model](docs/model.md), Strategy engine).
4. **Candidates** may withdraw or field clones before the vote and between the poll rounds when that clearly helps them (Strategic nomination, off by default), and optionally a diagnostic checks whether some voters would do better by staying home (Participation; both in [model](docs/model.md)).

**What is measured.** Two efficiencies, both 0 for a random ballot and 100 for the best candidate of each election ([analysis](docs/analysis.md), Axes):

- **VSE**, voter satisfaction efficiency: the winner's total utility (how well the electorate as a whole likes them);
- **SLE**, smooth lottery efficiency: how much of the electorate would rather have another candidate than the winner, measured against a lottery of the candidates who win their head-to-head matches (nearly always the Condorcet winner). Little is lost where the Condorcet winner leads by a vote, a lot where they lead by far.

The two pull apart, so no method can reach 100 on both; the lab computes the boundary that any rule could reach knowing everyone's true preferences (the reachable frontier). Each value comes with sincere ballots (VSE, SLE) and after the poll rounds (VSE\*, SLE\*), together with the **temptation**: how far voters would go against their own preferences if that cost them nothing. The main comparison is on VSE\* and SLE\*: how good the result is with strategic voters.

**What you get.** `run.py` and `sweep.py` produce CSV files with one row per election, method and ballot set; `analyze.py` turns them into a Markdown report with paired bootstrap intervals, the methods no other method beats (the front), paired comparisons and plots: how strategy moves each method in the VSE/SLE plane, how methods change across parameter sweeps, and where they stand relative to the frontier. `compare.py` looks across a whole folder of runs: how each method does over all its conditions, who beats whom how often, and the exceptions.

The model builds on voter satisfaction efficiency (Jameson Quinn's VSE simulations) and on Chris Smith's spatial voter model, and the strategy model takes inspiration from John Huang's votesim ([summary report](http://votesim.usa4r.org/summary-report.html), [code](https://github.com/johnh865/election_sim)): front-runners, coalitions of the voters who prefer one of them, and one- and two-sided strategy; in the strategy model, rounds of best responses to the previous poll (level-k reasoning), the leader rule of Myerson and Weber (1993) emerges instead of being coded. Its assumptions are spelled out in [the model](docs/model.md), and eight Inverse-\* methods (honest voting elects the worst candidate) test whether voters learn their way back.

## Features

**Methods** ([methods](docs/methods.md))
- 66 single-winner methods in eleven families: plurality-based (Plurality, IRV and variants, coalition methods), Condorcet (Ranked pairs, Schulze, Kemeny-Young, Copeland, Copeland//Margins, …), the minimax family, Condorcet-based hybrids (Black, Baldwin, Nanson, BTR, Smith//Score, …), approval-based (Approval, MDDA, MAMPO), rated (Score, DMS, ESR, …), median-based (MJ, MAV, MCA), score–pairwise hybrids (STAR, MARS, ARA, 3-2-1, Soft Minimax, …), positional (Borda, Dowdall), two-round methods with a real, separate runoff (TTR, Approval runoff, Score runoff, …) and delegated methods, where candidates cast or fill in votes (Asset voting, Delegated 3-2-1). Ties are counted exactly, as shared winning chances.
- A standard set of 29, the most discussed methods and the strongest found here, is the default; every other method, family or set can be named. The set `extended` adds the strongest newer methods and the delegated ones (36 in all).
- New methods as add-ons: one Python file in `addons/` with a counting rule; ballots, strategy and measures come with the ballot type. A [tutorial](docs/addons.md) walks through writing one with little Python.

**Electorates** ([model](docs/model.md), Electorates)
- Five electorate models: fractal-noise clumps (the default, tuned against real data: Condorcet winners as often as in real ranked elections, an approval map close to that of real ballots with a few candidates), voter clusters with Zipf dimensions and per-group salience, scale-free opinion fields, and Quinn's hierarchical model (as the lab's version and as in vse-sim's code).
- Three shapes of utility: falling off exponentially with distance (the default; far-away voters are nearly indifferent), linearly (as vse-sim) or quadratically, which put the best candidate near a dense group of voters, the median or the mean of the electorate.
- `tools/show_electorates.py` draws and measures the electorates without any method: example plots, dimensionality, how costly the Condorcet winner is, and the candidates' map from approval ballots compared with real data.
- Candidates can be made unlike the electorate (clustered in the centre, spread out or shifted).

**Voters and strategy** ([model](docs/model.md), Strategy engine)
- Poll rounds: voters see only totals a real poll could show, with realistic poll error, and answer them all at once. The strategy engine is chosen with `--engine`: by default individual voters, each picking among the moves found for voters who see the race as they do, valued on a belief around the poll, and making one if it gains more than their personal cost of voting insincerely, which grows the further the ballot goes against their own preferences. A variant values the moves on a few simulated polls (the default until 2026-12-24). Two others value moves by arithmetic on the averaged poll or by counting it again, and the engine of version 1.0.0, ranking groups acting as blocs, is still available. An experimental engine of sides and inertia (voters on the sides of each race, changing their ballot only when it gains them more than their inertia) is under development ([design note](docs/strategy-design.md)). Candidates' campaigns are an option.
- Who strategises: by default adaptive voters, who strategise in a round when it is worth it to them (individual voters: when a move gains more than their cost; ranking groups: when the race between the two leaders matters enough to them), so attack and defence come from the same rule; or a fixed share of always-strategic voters, as in other simulations.
- Laziness: truncated rankings and fewer approvals or scores, each voter with their own cut.
- Honest approval fitted to real approval elections: each voter approves above a personal threshold between their mean and their favourite, so approvals stay few as the field grows ([model](docs/model.md), Honest approval).
- Also: strategic nomination (candidates withdraw or field clones, before and between the poll rounds; off by default), a first poll from a previous election (does a method let the electorate leave a strategic state?), a check of the no-show paradox, and a manipulation test (how often and how badly an informed coalition can manipulate from honest ballots, one- and two-sided).

**Measures** ([analysis](docs/analysis.md))
- VSE and SLE with the same reference points (random ballot and best candidate), with honest and with strategic ballots, plus Condorcet efficiency and how often the winner is a poor candidate (below the median candidate), which averages hide.
- The reachable frontier and region: what any rule could reach knowing every voter's utilities; and the frontier of normalized ballots: what is within reach when every voter uses their own scale, as ballots do.
- Temptation (how far a method tempts voters to vote against their own preferences), sincerity (how far the strategic ballots do) and expression (how much of the voters' preferences honest and strategic ballots show), the kinds of strategy used (compromise, burial, push-over), the Condorcet winner as cast ballots would show it, and ties (results decided by lot, pairs the ballots leave tied).

**Analysis** ([analysis](docs/analysis.md), Analysis)
- Paired bootstrap over elections, so methods are compared on the same electorates; the Pareto front and the methods no other clearly beats; paired differences.
- Sweeps over any parameter, one at a time or as a grid, with rank stability against a noise reference: does an assumption change which methods do well?
- Plots: honest-to-strategic shifts in the VSE/SLE plane, temptation and expression, chains across sweeps, heatmaps and single methods tracked across conditions.

**Working with runs** ([running](docs/running.md))
- One folder per run with its analysis; runs can be resumed after an interruption and give the same result row for row; results of separate runs combine, so a new method is compared without rerunning the others; older results files stay readable.
- `compare.py` summarizes a whole folder of runs, each condition counted once: averages, how often a method is undominated or near the front, who dominates whom (with a beatpath plot of clear dominance), the exceptions, and pairs asked for; its bootstrap draws match those of `analyze.py`, so both agree on each condition.
- Every run records a fingerprint of each method's results, so runs of changed code are not pooled by mistake; output folders with other files in them are refused.
- Hand-built tests and a regression check that compares every number with a stored reference after a code change.
- [Reference runs](docs/reference-runs.md): the commands for a fresh set of the main experiments, and how to analyse and publish them.

## Getting started

Python 3.9 or newer + NumPy; the analysis also needs matplotlib (`pip install -r requirements.txt`).

```
python tests/test_methods.py                             # hand-built checks
python tools/regression.py                               # same numbers as before? (after a code change)
python run.py --out base                                 # one condition at the defaults -> output/base/
python sweep.py --rounds 1 2 3 --coordination 0.1 0.25 0.5 --out rounds   # grid of conditions -> output/rounds/
python sweep.py --engine belief groups --out engines     # the default engine against the ranking groups
python analyze.py rounds --compare "BTR-score:STAR"      # -> output/rounds/analysis/
python tools/show_electorates.py --model noise clusters --out look        # look at the electorates, no methods
```

Every run or sweep writes into its own folder in `output/`, and `analyze.py` writes its report (`report.md`, tables and plots) into an `analysis/` folder inside it. A run uses the standard set of 29 methods; `--methods all` runs every one (200 elections with all methods take about 20 minutes), and `--methods` takes methods, groups or sets by name.

## Documentation

| File | Contents |
|---|---|
| [docs/model.md](docs/model.md) | The model: electorates and their defaults, ballots and sincere voting (honest approval, laziness, the score range), the strategy engine (poll rounds, partial strategy and adaptive voters, coordination), starting information, strategic nomination, participation, manipulation test |
| [docs/methods.md](docs/methods.md) | Groups and sets, every method's rule, add-ons |
| [docs/analysis.md](docs/analysis.md) | Measures and analysis: the axes (VSE, SLE, CE), the reachable frontier, strategy types, sincerity, temptation and expression, the front, the report and its plots, robustness and rank stability |
| [docs/running.md](docs/running.md) | Running: output folders and what a run writes, progress and resuming, all parameters of `run.py`, `sweep.py` and `analyze.py`, combining runs, older results files, renamed methods, safety and fingerprints, comparing across many runs (`compare.py`), the files of the code, checking changes |
| [docs/reference-runs.md](docs/reference-runs.md) | The reference runs: the main experiments as commands, their cost, the analysis, and what to publish |
| [docs/addons.md](docs/addons.md) | Tutorial: writing your own method as an add-on |
| [docs/journal.md](docs/journal.md) | Development journal: how the lab developed, the experiments, what they showed and the decisions they led to, with the settings and commands |
| [docs/roadmap.md](docs/roadmap.md) | What is planned or under consideration for later versions, by area |
| [docs/strategy-design.md](docs/strategy-design.md) | Design note for the next strategy engine: what is wrong with the current one, the proposed principle, open questions (a proposal, not implemented) |
| [docs/compositions.md](docs/compositions.md) | Composing methods from parts: the plan and its reasons, phase 1 built (compositions on the command line and in add-ons; the parts in [methods.md](docs/methods.md), Compositions) |

## Versions

Version numbers have three parts, major.minor.patch (currently 3.0.0, `run.VERSION`; every results row records it together with a fingerprint of each method's results, and the reports warn when files of different versions or code are combined):

- **patch** (1.0.x): changes that leave every existing result as it is: plots, documentation, new methods;
- **minor** (1.x.0): changes that alter some results (a fixed bug, a changed rule for some methods); the journal names which;
- **major** (x.0.0): larger, breaking changes, or ones that alter all or almost all results (e.g. a new default model).

## Authors and AI Use

The lab is developed by Hiveism together with Claude, an AI model by Anthropic, in conversation. Hiveism sets the questions and the direction, decides the model's assumptions, runs the reference runs and reviews the results; Claude writes most of the code and the documentation and checks them with the tests and the regression check (`tests/test_methods.py`, `tools/regression.py`). The development journal ([docs/journal.md](docs/journal.md)) records the experiments and decisions. Results come from the code and can be made again from the commands given; the interpretations in the documentation may contain errors.

## License

Ballot Front Finder Lab is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed in the hope that it will be useful, but without any warranty; see [LICENSE](LICENSE) for details.
