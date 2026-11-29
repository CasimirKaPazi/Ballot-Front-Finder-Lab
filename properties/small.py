"""A complete search of small electorates for the criteria of sincere.py: every electorate of honest
voters with 1, 2, 3, ... voters, as far as a budget of electorates allows. It gives the smallest
electorate that violates a criterion, to read and to check by hand, and where there is none a
statement that is certain: no violation with up to so many voters. Small electorates tie often, and
ties are left out, so a method can be clean here and fail in larger electorates; the search of
sincere.py covers those."""
from itertools import combinations, permutations
from math import comb

import numpy as np

from . import sincere


def electorates(P, n):
    """Every way to spread n voters over P kinds: an array (ways, P) of whole numbers."""
    if P == 1:
        return np.array([[n]])
    bars = np.array(list(combinations(range(n + P - 1), P - 1)))         # stars and bars
    edges = np.concatenate([np.full((len(bars), 1), -1), bars, np.full((len(bars), 1), n + P - 1)], axis=1)
    return np.diff(edges, axis=1) - 1


def check(count, H, budget=40000, most=30):
    """Per criterion of sincere.SINCERE the smallest violating electorate (a dict with the voters per
    pair), or None; and "complete", the number of voters up to which every electorate was looked at
    (within `budget` electorates in all)."""
    C, P = count.C, len(H.of)
    todo = sincere.cases(H)
    out = {name: None for name, _ in sincere.SINCERE}
    wrong = [np.array([bad(x) for x in range(C)]) for _, _, _, bad, _ in todo]
    back = _reversed_pairs(H)
    looked = complete = 0
    for n in range(1, most + 1):
        if looked + comb(n + P - 1, n) > budget:
            break
        Y = electorates(P, n)
        looked += len(Y)
        O = np.array([count.outcome(s) for s in (Y @ H.member.T) @ H.F])
        sole = O.max(axis=1) == 1
        win = O.argmax(axis=1)
        for (name, rows, const, _, what), bad in zip(todo, wrong):
            if out[name] is None:
                hit = np.flatnonzero(sole & bad[win] & ((Y @ rows.T - const * n) > 1e-9).all(axis=1))
                if len(hit):
                    out[name] = dict(winner=int(win[hit[0]]), voters=n, electorate=Y[hit[0]], **what)
        if out["pareto"] is None:
            for a, x in permutations(range(C), 2):
                hit = np.flatnonzero(sole & (win == x) & (Y @ H.above[:, a, x] == n))
                if len(hit):
                    out["pareto"] = dict(winner=x, over=a, voters=n, electorate=Y[hit[0]])
                    break
        if out["reversal"] is None and back is not None:
            where = {row.tobytes(): i for i, row in enumerate(Y)}
            turned = np.array([where[row.tobytes()] for row in np.ascontiguousarray(Y[:, back])])
            hit = np.flatnonzero(sole & sole[turned] & (win == win[turned]))
            if len(hit):
                out["reversal"] = dict(winner=int(win[hit[0]]), voters=n, electorate=Y[hit[0]])
        complete = n
    return {"small": out, "small_complete": complete, "small_pairs": [(H.order[p], count.X[H.ballots[H.of[p]]])
                                                                      for p in range(P)]}


def _reversed_pairs(H):
    """Where each ranking has one honest ballot: for every pair, the pair of the reversed ranking (so
    that Y[:, this] is the electorate with every ranking reversed); else None (the reversed voters
    could cast several ballots, which this search does not go through)."""
    index = {}
    for p, r in enumerate(map(tuple, H.order)):
        if r in index:
            return None
        index[r] = p
    if any(tuple(reversed(r)) not in index for r in index):
        return None
    return np.array([index[tuple(reversed(r))] for r in map(tuple, H.order)])


def describe(w, pairs, plain):
    """A small electorate in words: "2 voters 0>1>2, 1 voter 1>2>0" (with the honest ballot where the
    ranking does not fix it)."""
    parts = []
    for n, (order, ballot) in zip(w["electorate"], pairs):
        if n:
            text = f"{int(n)} x " + ">".join(str(int(c)) for c in order)
            parts.append(text if plain else text + " casting " + " ".join(str(int(v)) for v in ballot))
    return ", ".join(parts)
