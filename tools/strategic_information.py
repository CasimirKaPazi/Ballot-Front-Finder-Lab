"""What the count holds when voters reply to a poll (a diagnostic, not part of the model).

tools/information.py says what a method's ballots and count can carry (stage 1 of the notes on
strategic information, repository contextuality-voting-paradox). This tool measures what they do carry
when every voter casts a best reply to a common poll (stage 2), with the notes' own model of beliefs
(properties/strategic.py: beliefs drawn around the poll with precision s, the poll moving towards the
best replies until it rests), not with the lab's strategy engine. Electorates are the notes' two
cultures: "ic", impartial with random utilities, and "spatial", two dimensions; several starting polls
per electorate (the sincere one, one concentrated on each ordered pair of front-runners, three random).

First table, means over the resting polls:
    rank       the rank of the count (stage 1) and, after the slash, the mean strategic rank: the rank of
               the count's numbers over the voters' replies. The difference is what the count could keep
               and the replies do not use
    in use     the mean number of different count vectors among the replies, and in brackets the share
               of them that are no vertices of the ballot polytope (how far the run is from the linear regime)
    revealed   the mean number of pairs of candidates on which all voters with the same count vector agree
    certified  the mean number of pairs whose majority margin is a combination of the count's numbers
               over these voters (so the count holds it, whoever the voters of each reply are)
    star, all  the share of resting polls where every pair with the poll's leader is certified
               (level 2), and where every pair is (level 3), in per cent
    e          the mean number of the count's numbers that go to what neither target depends on:
               every voter gets an opposite with the utilities negated, who replies to the same poll,
               and e is the rank of the sums of the two count vectors beyond a constant

Second table, over the electorates:
    at rest    runs that come to rest, of all runs
    start      electorates whose resting polls elect more than one candidate, of those with a resting poll
    majority   electorates with a Condorcet winner at which some resting poll elects another candidate
               (in brackets those with no resting poll), of those with a Condorcet winner
    utility    electorates at which some resting poll elects another than the candidate with the largest
               total utility, of all
    own        the error of the method's own rule: the share of resting polls that do not elect the
               Condorcet winner, in per cent
    fitted     the error of a fitted reader: a multinomial logistic regression that reads the count at
               the resting poll and names the Condorcet winner, tested on electorates not used to fit it
               (five folds; fitted on every renaming of the candidates). Every rule that reads the count
               errs at least as often as the best one, so this is an estimate from above of the error the
               count forces. Far below "own": the count holds the winner and the rule does not use it

A "*" marks figures from fewer than 20 resting polls. The winners of the many samples are read from
the cells of the count (properties/cells.py) and checked against the method itself on a few of them;
the last column of the second table gives the checks and how many differed (each difference is repaired).

Not covered: what tools/information.py does not cover, and methods whose boundaries are not flat.

--ballots says which ballots the voters choose among. "format" (default): every ballot of the method's
format. "full": only the ballots that rank every candidate without ties, which gives the Borda and the
instant runoff of the notes (the lab's ranking formats also allow truncation). "vertices": one ballot
per vertex of the ballot polytope, for formats with very many ballots (scores): the beliefs add one
half per ballot to the poll, as in the notes, and with 216 score ballots that half outweighs a poll
of precision 85; a best reply in a large electorate is a vertex anyway.

Usage (from the lab's folder):
    python tools/strategic_information.py                          # five methods, 3 candidates, both cultures
    python tools/strategic_information.py --ballots full           # the notes' Borda and instant runoff
    python tools/strategic_information.py --methods Score STAR --ballots vertices --models ic --precision 85
    python tools/strategic_information.py --cands 4 --profiles 20 --ballots full
Writes nothing; prints the tables. A run takes about a second with three candidates; 40 electorates
with ten starting polls take five to ten minutes per method, culture and precision.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the lab's modules
import methods  # noqa: E402
from methods import METHODS  # noqa: E402
from properties import strategic  # noqa: E402
from properties.count import Count, lottery  # noqa: E402
from properties.formats import ENUMERATE  # noqa: E402

DEFAULT = ["Plurality", "Approval", "Borda", "IRV", 'ballots("rank") >> btr(firsts, margins)']


def prepare(name, C, seed, seconds=60):
    """The count of a method with its boundaries, or a string saying why there is none."""
    M = METHODS[name]
    if M.ballot not in ENUMERATE or M.full is not None or not M.feats or M.decide is None or M.delegate:
        return "not covered (see tools/information.py)"
    with M.applied():
        count = Count(M, C)
        rng = np.random.default_rng(seed)
        if lottery(count, rng):
            return "the outcome is a lottery"
        until = time.time() + seconds
        count.search(rng, until=until)
        if not count.complete(rng, until=until):
            return "boundaries that are not flat, or not measurable"
        count.settle()
        count.more_walls(rng, 400, time.time() + seconds / 2)
    return count


def study(count, model, s, profiles, voters, ballots, seed):
    """One method, culture and precision: the figures of both tables as a dict."""
    M, C = count.method, count.C
    rng = np.random.default_rng(seed)
    R = strategic.Replies(count, np.random.default_rng(seed), ballots=ballots)
    polls, at, labels, groups = [], [], [], []
    S = dict(runs=0, rest=0, with_rest=0, start=0, cw=0, other=0, none=0, util=0, cw_polls=0, own=0)
    with M.applied():
        for p in range(profiles):
            U = strategic.profile(model, voters, C, rng)
            c, best = strategic.condorcet_winner(U), int(np.argmax(U.sum(axis=0)))
            won = set()
            for k, v0 in enumerate(R.starts(U, np.random.default_rng(100 + p))):
                R.rng = R.cells.rng = np.random.default_rng(1000 * p + k)
                rest, w, v = R.run(U, v0, s)
                S["runs"] += 1
                if not rest:
                    continue
                S["rest"] += 1
                won.add(w)
                b = R.best(U, v, s)
                q = strategic.at_poll(R, U, b, w)
                q["e"] = strategic.opposite(R, U, v, s, b)
                at.append(q)
                if c is not None:
                    S["cw_polls"] += 1
                    S["own"] += w != c
                    polls.append(v)
                    labels.append(c)
                    groups.append(p)
            S["with_rest"] += bool(won)
            S["start"] += len(won) > 1
            S["util"] += any(w != best for w in won)
            if c is not None:
                S["cw"] += 1
                S["none"] += not won
                S["other"] += any(w != c for w in won)
        pts = count.points()[R.allowed]
        S["fitted"] = strategic.reader_error(polls, labels, groups, C, lambda V: V @ pts, strategic.renamings(R))
    for key in ("rank", "in_use", "vertices", "e"):
        S[key] = float(np.mean([q[key] for q in at])) if at else float("nan")
    for key in ("revealed", "certified"):
        S[key] = float(np.mean([len(q[key]) for q in at])) if at else float("nan")
    S["star"] = float(np.mean([q["level"] >= 2 for q in at])) if at else float("nan")
    S["all"] = float(np.mean([q["level"] == 3 for q in at])) if at else float("nan")
    S.update(profiles=profiles, voters=voters, rank1=count.rank()[0], ballots=len(R.allowed),
             checked=R.cells.checked, wrong=R.cells.wrong, unclear=R.cells.unclear)
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--methods", nargs="+", default=DEFAULT, help="methods, groups, sets or compositions")
    ap.add_argument("--cands", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=["ic", "spatial"], choices=["ic", "spatial"])
    ap.add_argument("--precision", type=float, nargs="+", default=[85, 20], help="the precision s of the beliefs")
    ap.add_argument("--profiles", type=int, default=40, help="electorates per culture")
    ap.add_argument("--voters", type=int, default=101)
    ap.add_argument("--ballots", default="format", choices=["format", "full", "vertices"],
                    help="the ballots voters choose among: all of the format; only full rankings without ties; "
                         "or one per vertex of the ballot polytope")
    ap.add_argument("--max-score", type=int, default=None, help="the score range 0..max (run.py --max-score)")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    if a.max_score is not None:
        methods.set_max_score(a.max_score)
    names = methods.run_selection(a.methods, None)
    width = max(len(n) for n in names)
    counts = {n: prepare(n, a.cands, a.seed) for n in names}
    for n, c in counts.items():
        if isinstance(c, str):
            print(f"{n}: {c}")
    pc = lambda x: "  -" if x is None or x != x else f"{100 * x:3.0f}"   # noqa: E731
    for model in a.models:
        for s in a.precision:
            rows = []
            for n in names:
                if not isinstance(counts[n], str):
                    t0 = time.time()
                    rows.append((n, study(counts[n], model, s, a.profiles, a.voters, a.ballots, a.seed)))
                    print(f"# {model} s = {s:g} {n}: {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
            head = (f"\n{a.cands} candidates, {model}, s = {s:g}, {a.profiles} electorates of {a.voters} voters"
                    + {"format": "", "full": ", full rankings only", "vertices": ", vertex ballots only"}[a.ballots])
            print(head + ": at the resting polls")
            print(f"{'method':{width}}  ballots  rank    in use      revealed certified  star  all     e")
            for n, S in rows:
                mark = "*" if S["rest"] < 20 else " "
                off = 1 - S["vertices"] / S["in_use"] if S["in_use"] == S["in_use"] and S["in_use"] else float("nan")
                print(f"{n:{width}}  {S['ballots']:7d}  {S['rank1']}/{S['rank']:4.2f}  {S['in_use']:5.2f} ({pc(off)})"
                      f"  {S['revealed']:8.2f} {S['certified']:9.2f}  {pc(S['star'])}  {pc(S['all'])}  {S['e']:4.2f}{mark}")
            print(head + ": over the electorates")
            print(f"{'method':{width}}  at rest    start    majority      utility   own  fitted  checks")
            for n, S in rows:
                mark = "*" if S["rest"] < 20 else " "
                own = S["own"] / S["cw_polls"] if S["cw_polls"] else None
                print(f"{n:{width}}  {S['rest']:3d}/{S['runs']:<3d}  {S['start']:3d}/{S['with_rest']:<3d}"
                      f"  {S['other']:3d} ({S['none']})/{S['cw']:<3d}  {S['util']:3d}/{S['profiles']:<3d}"
                      f"  {pc(own)}{mark}  {pc(S['fitted'])}{mark}  {S['checked']} ({S['wrong']}"
                      + (f", {S['unclear']} unclear" if S["unclear"] else "") + ")")


if __name__ == "__main__":
    main()
