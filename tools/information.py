"""What a method's ballots and count can carry, and which criteria it keeps (a diagnostic, not part
of the model). Three tables.

For every method and number of candidates this lists, from the method's own definition (its ballot
format and the features it is counted from), with no electorate and no strategy:

    ballots    how many ballots the format has
    counts     how many of them the count tells apart
    vertices   the vertices of the ballot polytope, the convex hull of what single ballots add to the
               count. In a large electorate a best reply is one of them, so this is what a strategic
               ballot can say
    rank       the number of independent numbers about the electorate the count keeps, not counting
               the size of the electorate
    level      the highest level of what a strategic count could certify that vertices and rank do not
               exclude: 1 one comparison; 2 the poll leader's row of majority margins (at least
               2^(m-1) vertices and rank m - 1); 3 the whole majority relation (at least m! vertices and
               rank m(m-1)/2). Necessary conditions only: a method can fail a level it is not excluded from
    sym        whether the ballot polytope is centrally symmetric (opposite voters then add the same
               to the strategic count, whoever they are)
    EC         whether a ballot together with its reverse never changes the outcome (the Equality
               Criterion): yes, no, "part" (yes for the ballots that have a reverse in the format, but
               some have none: truncated rankings), "-" (the format has no reverses)

and in a second table criteria that say a change of ballots must never move the outcome a certain way:

    mono       raising the winner on one ballot, nothing else changed, must not end their win
    part       participation: one more ballot must not end the win of a candidate it ranks above the
               one who gains
    LNHarm     later-no-harm: adding a later preference must not end the win of one ranked before
    LNHelp     later-no-help: adding a later preference must not make one ranked before win
    cons       reinforcement (consistency): two profiles with the same winner, joined, keep the winner

The count is the coarsest additive summary of ballots that determines the outcome. A method's features
are an additive summary that determines it, but they can hold more than the outcome ever depends on
(a number added to all totals; both directions of a pairwise count where only the margin matters). So
the tool finds what the outcome depends on by looking:

1. Search. It draws large random profiles, finds points between two of them where the outcome changes,
   and measures there how the boundary lies (its normal: by how much each of a set of ballots moves the
   outcome across). A normal is kept only if it predicts the boundary in other directions too. The
   normals found span what the outcome depends on; a ballot's count vector is what they see of it.
2. Test. Changes of ballots that none of the normals sees should never change the outcome. Many such
   changes are tried on random profiles; where the outcome does differ, the boundary in between is
   measured and taken in, and the test starts again.

Both steps are random, so the result is evidence, not proof: every normal kept is real, but a boundary
that random profiles rarely come near can be missed by both steps, and the count found is then too
small. A rank without a mark means the test found nothing more. A "+" on the rank (and "?" on vertices,
level, sym and EC) means the test ended unclear: it saw differences whose boundary it could not measure,
or ran out of time. That happens for rules with boundaries that are not flat (products of totals) or
that move in whole steps (medians counted position by position). Other seeds (--seed) are a further check.

A "+" on the vertices means there are at least so many: with more than 4000 different count vectors
(Score runoff with four candidates) only the vertices that random directions find are counted, and sym
is left open.

The criteria are checked at the boundaries between two winners (--walls of them): the normal says for
every ballot, and every change of a ballot, which way it moves the outcome there, so one boundary tests
a criterion against all ballots at once. A change that moves it the wrong way is then confirmed in whole
numbers: the profile at the boundary, rounded to whole voters, in which one voter's change ends a
candidate's sole win (for a tie with, or the win of, the other candidate). Only confirmed violations
count, so "fail" is a fact about the method as the lab defines it (--show prints the witness), while
"ok" means no violation at the boundaries looked at. Reinforcement is tried on pairs of profiles,
those at the boundaries included. What the readings are:
- A ballot's preferences are what it says: its values per candidate (two-round ballots: the runoff
  ranking). Participation is checked only where the ballot ranks the two candidates differently.
- Raising a candidate: on rankings, higher against some, lower against none, the others' order kept
  (unranked candidates are tied last, so truncating can raise the one left unranked last); on marks and
  scores a higher mark, all else kept; one name: the vote moves to the candidate. Not defined for veto.
- Later preferences: one more candidate ranked (rank, trunc, trunc3) or approved (approval).
- Boundaries where one side is a tie between several winners are left out. A rule that answers a
  majority cycle with a tie (Copeland with three candidates) is so only checked between its sole winners.

A third table compares the winner with the voters' sincere rankings. The ballots are the honest ones,
as the lab's voters cast them, so the question is whether the method finds the right winner, not the
best one on the ballots:

    Cond       a candidate who beats every other in the sincere rankings must win
    CLoser     a candidate who loses to every other must not win
    Maj        a candidate ranked first by more than half must win
    MajLos     a candidate ranked last by more than half must not win
    MutMaj     if more than half rank a set of candidates above all others, one of the set must win
    Smith      the winner must be in the smallest set whose members beat all outside it
    Pareto     a candidate whom every voter ranks below another must not win
    RevSym     reversal symmetry: with every ranking reversed, the same candidate must not win again

A ranking does not fix the honest ballot where the format asks for more than an order (how many to
approve, which score for the candidates in the middle), and a ballot does not fix the ranking where it
says less. Both depend on the voter's utilities, and any utilities are allowed: a criterion fails if
some electorate of honest voters violates it. So a method on score ballots can fail a criterion its
count would keep on rankings, because an honest score ballot can give two candidates the same score
(with scores 0..5 and three candidates the middle one gets 0 or 5 when close to an end). The search
looks inside each criterion's own electorates (who wins there), moves electorates where a wrong
candidate wins into a criterion's region, and asks at random profiles of honest ballots which sincere
rankings behind them make a criterion hold. "fail" is again confirmed in whole numbers (a number of
voters per pair of sincere ranking and honest ballot); "ok" means none found, and for rare violations
that is weaker evidence here than in the second table. Ties are left out here too.

The last column of the third table belongs to a second, complete search: every electorate of honest
voters with 1, 2, 3, ... voters, as far as a budget of 40000 electorates goes ("all up to n voters": 14
voters for rankings of three candidates, 3 for scores 0..5). It gives the smallest electorate that
violates a criterion (--show prints it: so many voters of each sincere ranking, with the honest ballot
where the ranking does not fix it), and where it finds none the verdict has a certain part: no
violation with up to n voters. A violation it finds counts as "fail" like the others. Small electorates
tie often, so a method can be clean here and fail in larger ones. Reversal symmetry is searched this
way only where each ranking has one honest ballot.

Not covered: methods without features (counted from the ballots directly), methods whose outcome is a
lottery, methods that need the candidates' own ballots (asset voting, delegation), and add-on ballot
formats without an entry in ENUMERATE (properties/formats.py).

The work is done by the package properties/ (the count, the polytope, the criteria, the ballot
formats); this file runs it and prints the tables.

Usage (from the lab's folder):
    python tools/information.py                                  # the standard set, 3 candidates
    python tools/information.py --cands 3 4 --methods Plurality Approval Score Borda IRV Schulze
    python tools/information.py --methods IRV --show             # also the vertices and the witnesses
    python tools/information.py --methods 'smith >> "Score"'    # a composition
Writes nothing; prints the tables. The standard set takes about 7 minutes with three candidates.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the lab's modules
import methods  # noqa: E402
from properties import analyse  # noqa: E402
from properties.criteria import CRITERIA  # noqa: E402
from properties.sincere import SINCERE  # noqa: E402
from properties.small import describe  # noqa: E402


def _yes(x, exact):
    return "-" if x is None else ("yes" if x else "no") + ("" if exact else "?")


def _verdict(x):
    return "-" if x is None else "ok" if x is True else "fail"


def _witness(w):
    b = lambda x: " ".join(f"{int(v)}" for v in x)            # noqa: E731
    text = f"candidate {w['winner']} wins" + (f" ({w['voters']} voters)" if "voters" in w else "")
    if "ballot" not in w and "then" not in w:                 # against the sincere rankings
        over = w.get("over")
        return text + ("" if over is None else f"; against {over}")
    if "changed" in w:
        return f"{text}; one ballot {b(w['ballot'])} changed to {b(w['changed'])} and {w['then']} wins or ties"
    if "ballot" in w:
        return f"{text}; one further ballot {b(w['ballot'])} and {w['then']} wins or ties"
    return f"{text} in two profiles, and {w['then']} in a mixture of them"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--methods", nargs="+", default=None, help="methods, groups or sets (default: the standard set)")
    ap.add_argument("--exclude", nargs="+", default=None)
    ap.add_argument("--cands", type=int, nargs="+", default=[3])
    ap.add_argument("--max-score", type=int, default=None, help="the score range 0..max (run.py --max-score)")
    ap.add_argument("--points", type=int, default=400, help="boundaries looked at per method for the count, at most")
    ap.add_argument("--trials", type=int, default=2000, help="random changes tried per test that nothing else matters")
    ap.add_argument("--walls", type=int, default=400, help="boundaries between two winners the criteria are checked on")
    ap.add_argument("--seconds", type=float, default=120, help="time for the search per method and number of candidates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="list one ballot per vertex and a witness per failed criterion")
    a = ap.parse_args()
    if a.max_score is not None:
        methods.set_max_score(a.max_score)
    names = methods.run_selection(a.methods, a.exclude)
    width = max(len(n) for n in names)
    for C in a.cands:
        print(f"\n{C} candidates" + (f", scores 0..{methods.MAXS}" if any(methods.follows_score_range(n) for n in names) else ""))
        print(f"{'method':{width}}  {'ballot':9} {'ballots':>7} {'counts':>7} {'vertices':>8} {'rank':>5} {'level':>5}  {'sym':4} {'EC':5}")
        rows, left = [], []
        for n in names:
            t0 = time.time()
            r = analyse(n, C, a.seed, a.points, a.trials, a.seconds, a.walls)
            if isinstance(r, str):
                left.append((n, r))
                continue
            rows.append(r)
            ex = r["exact"]
            ec = r["equality"]
            print(f"{n:{width}}  {r['ballot']:9} {r['ballots']:7d} {r['counts']:7d} "
                  f"{str(r['vertices']) + ('' if r['vertices_complete'] else '+') + ('' if ex else '?'):>8} "
                  f"{str(r['rank']) + ('' if ex else '+'):>5} {str(r['level']) + ('' if ex else '?'):>5}  "
                  f"{_yes(r['symmetric'], ex):4} {('-' if ec is None else ec + ('' if ex else '?')):5}"
                  + (f"   ({time.time() - t0:.0f} s)" if time.time() - t0 > 30 else ""), flush=True)
            if a.show:
                for b in r["vertex_ballots"]:
                    print(" " * width + "    " + " ".join(f"{int(x)}" for x in b))
        for n, why in left:
            print(f"{n:{width}}  - {why}")
        if rows:
            print(f"\n{C} candidates: criteria at the boundaries between winners")
            print(f"{'method':{width}}  " + " ".join(f"{short:6}" for _, short in CRITERIA) + " boundaries")
            for r in rows:
                print(f"{r['method']:{width}}  " + " ".join(f"{_verdict(r[k]):6}" for k, _ in CRITERIA) + f" {r['walls']:6d}")
                if a.show:
                    for k, short in CRITERIA:
                        if isinstance(r[k], dict):
                            print(" " * width + f"    {short}: {_witness(r[k])}")
            print(f"\n{C} candidates: the winner against the sincere rankings (honest ballots)")
            print(f"{'method':{width}}  " + " ".join(f"{short:6}" for _, short in SINCERE) + " profiles  all up to")
            for r in rows:
                print(f"{r['method']:{width}}  " + " ".join(f"{_verdict(r[k]):6}" for k, _ in SINCERE)
                      + f" {r['sincere_points']:6d}  {r['small_complete']:3d} voters")
                if a.show:
                    for k, short in SINCERE:
                        w = r["small"][k] or r[k]
                        if isinstance(w, dict) and "electorate" in w:
                            print(" " * width + f"    {short}: candidate {w['winner']} wins with {w['voters']} voters: "
                                  + describe(w, r["small_pairs"], r["plain"]))
                        elif isinstance(w, dict):
                            print(" " * width + f"    {short}: {_witness(w)}; none with up to {r['small_complete']} voters")


if __name__ == "__main__":
    main()
