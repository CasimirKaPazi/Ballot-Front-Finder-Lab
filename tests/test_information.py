"""Tests of the properties package (what a method's ballots and count can carry, and criteria), as
tools/information.py prints them, against answers known
without it. Run from the lab's folder:
python tests/test_information.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import methods  # noqa: E402
from properties import analyse  # noqa: E402

assert methods.MAXS == 5


def row(name, C):
    r = analyse(name, C)
    assert isinstance(r, dict) and r["exact"], (name, C, r)
    return r


def sincere(r):
    """Against the sincere rankings: Condorcet, Condorcet loser, majority, majority loser, mutual
    majority, Smith, Pareto, reversal symmetry; True (no violation found) or False (a witness)."""
    return tuple(r[k] is True for k in ("condorcet", "condorcet_loser", "majority", "majority_loser",
                                        "mutual_majority", "smith", "pareto", "reversal"))


def verdicts(r):
    """mono, participation, later-no-harm, later-no-help, reinforcement: True (no violation found),
    False (a witness), None (not defined for the format)."""
    return tuple(x if x is None or x is True else False
                 for x in (r[k] for k in ("monotone", "participation", "later_no_harm", "later_no_help", "consistent")))


for C in (3, 4):
    pairs = C * (C - 1) // 2
    fact = 1
    for i in range(2, C + 1):
        fact *= i

    # Plurality: one vertex per candidate, the totals up to a number added to all, and no reverses
    r = row("Plurality", C)
    assert (r["ballots"], r["vertices"], r["rank"], r["symmetric"], r["equality"]) == (C, C, C - 1, False, None), r
    assert r["level"] == 1 and verdicts(r) == (True, True, None, None, True), r
    # ... elects a majority's favourite and nothing else of the kind
    assert sincere(r) == (False, False, True, False, False, False, True, False), r

    # Approval: every set but the empty and the full one is a vertex; a set and its complement cancel
    r = row("Approval", C)
    assert (r["vertices"], r["rank"], r["symmetric"], r["equality"]) == (2 ** C - 2, C - 1, True, "yes"), r
    # ... the leader's row at most; approving one more can only harm those approved before
    assert r["level"] == 2 and verdicts(r) == (True, True, False, True, True), r
    # ... and honest approval ballots can hide any majority (only Pareto is kept)
    assert sincere(r) == (False, False, False, False, False, False, True, False), r

    # Score: more ballots, the same vertices as Approval (intermediate scores are mixtures)
    s = row("Score", C)
    assert s["ballots"] == 6 ** C and s["counts"] == 6 ** C - 5 ** C, s
    assert (s["vertices"], s["rank"], s["symmetric"], s["equality"]) == (2 ** C - 2, C - 1, True, "yes"), s

    # A method that reads only the margins: one vertex per strict ranking (a truncated ranking is a
    # mixture of the rankings it lies between), one number per pair, and reverses cancel (where a
    # ballot has one: a truncated ranking has none). Monotone; no reinforcement (Young and Levenglick)
    for name in ("Minimax", "Schulze", "Ranked pairs"):
        r = row(name, C)
        assert (r["vertices"], r["rank"], r["symmetric"], r["equality"]) == (fact, pairs, True, "part"), r
        assert r["level"] == 3 and r["monotone"] is True and r["consistent"] is not True, r
        # Schulze and Ranked pairs keep everything; Minimax keeps it with three candidates and loses
        # the Condorcet loser, the majority loser, mutual majority, Smith and reversal with four
        assert sincere(r) == ((True,) * 8 if C == 3 or name != "Minimax" else
                              (True, False, True, False, False, False, True, False)), (name, C, r)

    # Winning votes: a tie is no mixture of the two orders, so every weak order but the full tie is a vertex
    r = row("MMWV", C)
    weak = {3: 13, 4: 75}[C]
    assert (r["counts"], r["vertices"], r["equality"]) == (weak, weak - 1, "no"), r

    # IRV: the first preferences among every subset of at least two candidates, each up to its sum;
    # with three candidates the whole histogram of rankings. A ballot and its reverse do not cancel
    r = row("IRV", C)
    subsets = sum((k - 1) * {3: {2: 3, 3: 1}, 4: {2: 6, 3: 4, 4: 1}}[C][k] for k in range(2, C + 1))
    assert (r["vertices"], r["rank"], r["equality"]) == (fact, subsets, "no"), r
    # ... not monotone, no participation, no reinforcement, but later preferences never matter earlier
    assert verdicts(r) == (False, False, True, True, False), r
    # ... and the majority criteria without the Condorcet winner
    assert sincere(r) == (False, True, True, True, True, False, True, False), r

# Borda with rankings that may be truncated (the unranked share the bottom): truncation adds vertices
r = row("Borda", 3)
assert (r["vertices"], r["rank"], r["equality"]) == (9, 2, "part"), r
assert r["level"] == 2 and verdicts(r) == (True, True, False, True, True), r
# ... never elects the Condorcet loser or the majority loser, and is symmetric under reversal
assert sincere(r) == (False, True, False, True, False, False, True, True), r
# ... on strict rankings only the rankings, a centrally symmetric polytope
r = row("Inverse-Borda", 3)
assert (r["vertices"], r["rank"], r["symmetric"], r["equality"]) == (6, 2, True, "yes"), r
# Borda-ER gives a tie no points, so a ballot and its reverse do not cancel
assert row("Borda-ER", 3)["equality"] == "no"

# STAR: the totals and the pairwise preferences
r = row("STAR", 3)
assert (r["rank"], r["symmetric"], r["equality"]) == (5, True, "yes"), r
assert verdicts(r) == (True, False, None, None, False), r

# 3-2-1: more "good" for the winner can drop the third semifinalist (kept only with half the leader's
# "good") and change the final: not monotone
assert row("321", 3)["monotone"] is not True
# The witnesses are whole-number profiles
w = row("IRV", 3)["monotone"]
assert w["voters"] > 0 and len(w["ballot"]) == 3 and len(w["changed"]) == 3, w

# The complete search of small electorates: the smallest violations, and none where none can be
r = row("IRV", 3)
assert r["small_complete"] == 14 and r["small"]["condorcet"]["voters"] == 5, r["small"]
assert r["small"]["majority"] is None and r["small"]["condorcet_loser"] is None
assert row("Borda", 3)["small"]["majority"]["voters"] == 5
assert row("Plurality", 3)["small"]["condorcet"]["voters"] == 7
assert all(w is None for w in row("Schulze", 3)["small"].values())
w = row("Approval", 3)["small"]["condorcet"]                 # with the honest ballots: 3 voters are enough
assert w["voters"] == 3 and w["electorate"].sum() == 3, w

# What is left out says why
assert isinstance(analyse("Random ballot", 3), str)
assert isinstance(analyse("Condorcet-random-drop", 3), str)

print("ok")
