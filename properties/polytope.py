"""The ballot polytope of a count: the convex hull of what single ballots add to it. In a large
electorate a best reply is one of its vertices."""
import math

import numpy as np

from .count import TOL
from .formats import REVERSE


def vertices(count, limit=4000):
    """Indices (into count.X) of one ballot per vertex of the ballot polytope, the number of different
    count vectors, and whether the vertices are all of them (with more than `limit` count vectors
    only those found as a clear maximum in some random direction are given: a lower bound)."""
    key = ("vertices", count.dim(), limit)
    if key not in count.cache:
        uniq, first = _unique_rows(count.points())
        hull, complete = _hull(uniq, limit=limit)
        count.cache[key] = (first[hull], len(uniq), complete)
    return count.cache[key]

def symmetric(count):
    """Is the ballot polytope centrally symmetric? None if not all its vertices are known."""
    vert, _, complete = vertices(count)
    if not complete:
        return None
    V = count.points()[vert]
    if V.shape[1] == 0:
        return True
    mirror = 2 * V.mean(axis=0) - V
    return all(np.abs(V - m).max(axis=1).min() < TOL for m in mirror)

def equality(count):
    """Does a ballot with its reverse add nothing to the count found? "yes", "no" (some pair does),
    "part" (yes for the ballots that have a reverse in the format, but not all have one: truncated
    rankings), or None if the format has no reverses."""
    rev = REVERSE.get(count.method.ballot)
    if rev is None:
        return None
    index = {tuple(x): i for i, x in enumerate(count.X)}
    pairs = [(i, index[tuple(r)]) for i, r in enumerate(rev(count.X)) if tuple(r) in index]
    if not pairs:
        return None
    P = count.points()
    if P.shape[1] and not all(np.abs(P[i] + P[j]).max() < TOL for i, j in pairs):
        return "no"
    return "yes" if len(pairs) == len(count.X) else "part"

def level(count):
    """The highest level of the ladder the bounds do not exclude (1: one comparison; 2: the leader's
    row, at least 2^(m-1) vertices and rank m - 1; 3: the whole majority relation, at least m!
    vertices and rank m(m-1)/2). The bounds are necessary, not sufficient."""
    m, v, r = count.C, len(vertices(count)[0]), count.rank()[0]
    if v < 2 ** (m - 1) or r < m - 1:
        return 1
    return 3 if v >= math.factorial(m) and r >= m * (m - 1) // 2 else 2


def _unique_rows(P, tol=TOL):
    """The different rows of P (rows closer than tol are the same) and the index of the first of each."""
    if P.shape[1] == 0:
        return P[:1], np.array([0])
    from scipy.spatial import cKDTree
    label = np.arange(len(P))
    for i, j in sorted(cKDTree(P).query_pairs(tol)):          # i < j: every row takes the lowest index near it
        label[j] = min(label[j], label[i])
    first = np.unique(label)
    return P[first], first


def _hull(P, tol=TOL, limit=np.inf):
    """Indices of the rows of P (all different) that are vertices of their convex hull, and True. The
    rows are measured, so a row counts as a vertex only if it lies more than tol outside the hull of
    the others. With more than `limit` rows: only the rows that are a clear maximum in one of many
    random directions (all of them vertices, but not all vertices), and False."""
    from scipy.optimize import linprog
    k = len(P)
    if k <= 2:
        return np.arange(k), True
    Z = P - P.mean(axis=0)
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    d = int((s > 1e-6 * max(s[0], 1e-12)).sum())
    Z = Z @ Vt[:d].T                                          # the points in their affine hull
    Z = Z / np.abs(Z).max()
    if k == d + 1:
        return np.arange(k), True
    rng = np.random.default_rng(0)
    sure = set()
    for _ in range(1 if k <= limit else 40):
        proj = Z @ rng.normal(size=(d, 500 + 50 * d))
        top2 = np.partition(proj, -2, axis=0)[-2:]
        clear = (top2[1] - top2[0]) > 1e-3                    # a clear maximum in some direction: a vertex
        sure |= set(np.unique(proj.argmax(axis=0)[clear]).tolist())
    if k > limit:
        return np.array(sorted(sure)), False

    def gap(i, others):
        """How far row i is from the mixtures of the rows `others` (largest coordinate), and the way out."""
        n = len(others)
        A = np.block([[Z[others].T, -np.ones((d, 1))], [-Z[others].T, -np.ones((d, 1))]])
        res = linprog(np.append(np.zeros(n), 1.0), A_ub=A, b_ub=np.concatenate([Z[i], -Z[i]]),
                      A_eq=np.append(np.ones(n), 0.0)[None], b_eq=[1.0], bounds=(0, None), method="highs")
        return res.fun, Z[i] - res.x[:n] @ Z[others]

    for i in range(k):
        while i not in sure:
            if not sure:
                sure.add(int(Z[:, 0].argmax()))
                continue
            far, way = gap(i, sorted(sure))
            if far <= tol:
                break                                         # a mixture of vertices found: no vertex
            val = Z @ way                                     # the rows furthest that way hold a vertex
            tied = np.flatnonzero(val >= val.max() - tol * np.abs(way).sum())
            if i in tied:                                     # row i is among them: a vertex unless the
                rest = [j for j in tied if j != i]            # others there mix to it
                if not rest or gap(i, rest)[0] > tol:
                    sure.add(i)
                    break
                tied = np.array(rest)
            best = int(tied[(Z[tied] @ (way + 1e-3 * np.abs(way).max() * rng.normal(size=d))).argmax()])
            if best in sure:                                  # (nothing new that way: decide by all rows)
                if gap(i, [j for j in range(k) if j != i])[0] > tol:
                    sure.add(i)
                break
            sure.add(best)
    return np.array(sorted(sure)), True
