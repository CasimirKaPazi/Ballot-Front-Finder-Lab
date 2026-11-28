"""What the lab's ballot formats contain, for the tools that study a method from its definition: every
ballot of a format, the reverse of a ballot, the preferences a ballot states, and the pairs of ballots
that differ by raising one candidate or by one later preference. An add-on ballot format needs an
entry in ENUMERATE to be covered, and in the others where the notion makes sense for it."""
from itertools import permutations, product

import numpy as np

import ballots as ballots_mod
import methods


# ---------- every ballot of a format ----------
def _rankings(C):
    return np.array(list(permutations(range(C))), float)


def _all(levels, C):
    return np.array(list(product(range(levels), repeat=C)), float)


def _marks(C):
    """Approval marks: any set but the empty and the full one (as the lab's approval ballots)."""
    X = _all(2, C)
    s = X.sum(axis=1)
    return X[(s > 0) & (s < C)]


def _truncated(C, kmax, points):
    out = []
    for k in range(1, kmax + 1):
        for order in permutations(range(C), k):
            b = np.zeros(C)
            for pos, c in enumerate(order):
                b[c] = points(k, pos)
            out.append(b)
    return np.unique(np.array(out), axis=0)


def _scorecut(C):
    S = _all(methods.MAXS + 1, C)
    out = [ballots_mod.cut_join(S, S >= t) for t in range(methods.MAXS + 1)]
    return np.unique(np.concatenate(out), axis=0)


def _two_round(C, marks):
    R = _rankings(C)
    return (R[:, None, :] + C * marks[None, :, :]).reshape(-1, C)


ENUMERATE = {   # ballot type -> every ballot for C candidates, in the encoding of ballots.py
    "fav": lambda C: np.eye(C),
    "veto": lambda C: -np.eye(C),
    "strict": _rankings,
    "rank": lambda C: _truncated(C, C - 1, lambda k, pos: C - 1 - pos),
    "weak": lambda C: _all(C, C),
    "trunc": lambda C: _truncated(C, C - 1, lambda k, pos: k - pos),
    "trunc3": lambda C: _truncated(C, min(methods.TRUNC3, C), lambda k, pos: k - pos),
    "approval": _marks,
    "score": lambda C: _all(methods.MAXS + 1, C),
    "grade3": lambda C: _all(3, C),
    "scorecut": _scorecut,
    "fav_run": lambda C: _two_round(C, np.eye(C)),
    "app_run": lambda C: _two_round(C, _marks(C)),
    "score_run": lambda C: _two_round(C, _all(methods.MAXS + 1, C)),
}


def _rev_scorecut(X):
    S, a = ballots_mod.cut_parts(X)
    return (methods.MAXS - S) + (methods.MAXS + 1) * ~a


REVERSE = {     # ballot type -> the reversed ballots (those not in the format are left out afterwards)
    "strict": lambda X: X.shape[1] - 1 - X,
    "rank": lambda X: X.shape[1] - 1 - X,
    "weak": lambda X: X.shape[1] - 1 - X,
    "approval": lambda X: 1 - X,
    "score": lambda X: methods.MAXS - X,
    "grade3": lambda X: 2 - X,
    "scorecut": _rev_scorecut,
    "app_run": lambda X: (X.shape[1] - 1 - np.mod(X, X.shape[1])) + X.shape[1] * (X < X.shape[1]),
    "score_run": lambda X: (X.shape[1] - 1 - np.mod(X, X.shape[1]))
    + X.shape[1] * (methods.MAXS - np.floor_divide(X, X.shape[1])),
}


# ---------- what a ballot says, and ballots that differ in one respect ----------
def preferences(kind, X):
    """What each ballot says about the voter's preferences: values per candidate, higher is better."""
    if kind in ("fav_run", "app_run", "score_run"):
        return np.mod(X, X.shape[1])                     # the runoff ranking
    if kind == "scorecut":
        return ballots_mod.cut_parts(X)[0]
    return X


def raises(kind, X, c):
    """Pairs of ballots (i, j) where j is i with candidate c raised and nothing else changed: arrays
    I, J; None if the format has no such pairs."""
    C = X.shape[1]
    others = [d for d in range(C) if d != c]
    if kind == "fav":                                         # the vote moves to c
        j = int(np.flatnonzero(X[:, c] == 1)[0])
        I = np.array([i for i in range(len(X)) if i != j])
        return I, np.full(len(I), j)
    if kind == "fav_run":                                     # the round-1 mark moves to c, the same runoff ranking
        index = {tuple(x): i for i, x in enumerate(X)}
        R = np.mod(X, C)
        I = np.flatnonzero(X[:, c] < C)
        return I, np.array([index[tuple(r + C * (np.arange(C) == c))] for r in R[I]], int)
    if kind in ("approval", "score", "grade3", "app_run", "score_run"):
        # a higher mark for c, every other mark (and the runoff ranking) as it was
        mark = np.floor_divide(X, C) if kind.endswith("_run") else X
        rest = X[:, others] if not kind.endswith("_run") else np.concatenate([X[:, others], np.mod(X[:, [c]], C)], axis=1)
        groups = {}
        for i, key in enumerate(map(tuple, rest)):
            groups.setdefault(key, []).append(i)
        I, J = [], []
        for g in groups.values():
            for i in g:
                for j in g:
                    if mark[j, c] > mark[i, c]:
                        I.append(i)
                        J.append(j)
        return np.array(I, int), np.array(J, int)
    if kind in ("rank", "strict", "weak", "trunc", "trunc3"):
        # c higher against some and lower against none, the order of the others as it was
        sg = np.sign(X[:, :, None] - X[:, None, :])
        groups = {}
        for i, key in enumerate(map(tuple, sg[:, others][:, :, others].reshape(len(X), -1))):
            groups.setdefault(key, []).append(i)
        I, J = [], []
        for g in groups.values():
            for i in g:
                for j in g:
                    up = sg[j, c] - sg[i, c]
                    if (up >= 0).all() and up.any():
                        I.append(i)
                        J.append(j)
        return np.array(I, int), np.array(J, int)
    return None


def laters(kind, X):
    """Pairs (i, j) where j is i with one later preference added, and per pair which candidates i
    already ranks (approves): I, J, ranked (pairs, C); None if the format cannot be truncated."""
    C = X.shape[1]
    if kind == "approval":
        index = {tuple(x): i for i, x in enumerate(X)}
        out = [(i, index[tuple(y)]) for i, x in enumerate(X) for c in range(C) if x[c] == 0
               for y in [np.where(np.arange(C) == c, 1.0, x)] if tuple(y) in index]
        I, J = np.array(out, int).T
        return I, J, X[I] > 0
    if kind in ("rank", "trunc", "trunc3"):
        lists = [tuple(int(c) for c in np.argsort(-x, kind="stable") if x[c] > 0) for x in X]
        index = {L: i for i, L in enumerate(lists)}
        out = [(i, index[L + (c,)]) for i, L in enumerate(lists) for c in range(C)
               if c not in L and L + (c,) in index]
        if not out:
            return None
        I, J = np.array(out, int).T
        return I, J, X[I] > 0
    return None
