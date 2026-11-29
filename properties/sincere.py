"""Criteria that compare the winner with the voters' sincere rankings: with this property of the
rankings, this candidate must (or must not) win. The ballots are the honest ones, as the lab's voters
cast them (Method.sincere), so the question is whether the method finds the right winner, not whether
it finds the best one on the ballots.

A ranking does not fix the honest ballot where the format asks for more than an order (how many to
approve, which score for the middle), and a ballot does not fix the ranking where it says less (one
name). Both depend on the voter's utilities, and any utilities are allowed. So a criterion fails if
some electorate of honest voters violates it: there are numbers of voters per pair (sincere ranking,
honest ballot of that ranking) for which the property holds and the wrong candidate wins alone.

The pairs are found by drawing utilities and asking the lab for the honest ballots. Profiles of honest
ballots are then drawn at random, and on both sides of boundaries between two winners; at each, for
each criterion, a linear programme looks for sincere rankings behind the ballots that make the property
hold with the most to spare. What it finds is confirmed in whole numbers. Outcomes that are a tie
between several winners are left out, as everywhere in this package."""
import time
from itertools import combinations, permutations

import numpy as np

from .count import VOTERS

SINCERE = (("condorcet", "Cond"), ("condorcet_loser", "CLoser"), ("majority", "Maj"),
           ("majority_loser", "MajLos"), ("mutual_majority", "MutMaj"), ("smith", "Smith"),
           ("pareto", "Pareto"), ("reversal", "RevSym"))
SPARE = 1e-4      # a property must hold by this share of the voters to be tried in whole numbers
WHOLE = 100       # the electorate in whole numbers: this many times VOTERS


class Honest:
    """The honest ballots of a count's method: the pairs (ballot, sincere ranking) that occur."""

    def __init__(self, count, rng, draws=200000):
        self.count, C = count, count.C
        M = count.method
        U = _utilities(rng, draws, C)
        B = M.sincere(-U if M.inverse else U, 0.0, rng.random(draws))
        order = np.argsort(-U, axis=1, kind="stable")                    # the sincere ranking, best first
        index = {tuple(x): i for i, x in enumerate(count.X)}
        pairs = sorted({(index.get(tuple(row[:C]), -1), tuple(int(c) for c in row[C:]))
                        for row in np.unique(np.concatenate([B, order], axis=1), axis=0)})
        self.outside = sum(b < 0 for b, _ in pairs)                      # honest ballots the format's list lacks
        pairs = [p for p in pairs if p[0] >= 0]
        self.ballots = np.array(sorted({b for b, _ in pairs}))           # indices into count.X
        local = {b: i for i, b in enumerate(self.ballots)}
        self.of = np.array([local[b] for b, _ in pairs])                 # per pair: its ballot (local index)
        self.order = np.array([r for _, r in pairs])                     # per pair: the ranking, best first
        self.pos = np.argsort(self.order, axis=1)                        # per pair and candidate: the place (0 = top)
        self.member = (self.of[None, :] == np.arange(len(self.ballots))[:, None]).astype(float)   # (ballots, pairs)
        self.plain = bool((self.member.sum(axis=1) == 1).all())          # every ballot has one ranking
        self.above = self.pos[:, :, None] < self.pos[:, None, :]         # (pairs, a, j): a ranked above j
        self.F = count.F[self.ballots]

    # ----- profiles of honest ballots -----
    def shares(self, rng, allowed=None):
        """Random shares of the honest ballots (of those `allowed`): mixed, lopsided or nearly balanced,
        as Count.profile."""
        k = len(self.ballots) if allowed is None else len(allowed)
        w = 0.02 * rng.dirichlet(np.ones(k))
        mode = rng.integers(3)
        if mode == 0:
            w += 0.98 * rng.dirichlet(np.full(k, 10 ** rng.uniform(-2, 0.5)))
        elif mode == 1:
            some = rng.choice(k, size=min(k, int(rng.integers(2, 9))), replace=False)
            w[some] += 0.98 * rng.dirichlet(np.ones(len(some)))
        else:
            w = np.ones(k) + 10 ** rng.uniform(-3, 0) * rng.uniform(-1, 1, size=k)
            w /= w.sum()
        if allowed is None:
            return w
        full = np.zeros(len(self.ballots))
        full[allowed] = w
        return full

    def winner(self, w):
        """The sole winner of the profile with the numbers (or shares) w of the honest ballots, or None."""
        o = self.count.outcome((w * (VOTERS / w.sum())) @ self.F)
        return int(np.argmax(o)) if max(o) == 1 else None

    def points(self, rng, randoms=300, boundaries=300):
        """Profiles to test (shares of the honest ballots) with their sole winners: random ones, and
        pairs close to either side of a boundary between two winners."""
        out = []
        for _ in range(randoms):
            w = self.shares(rng)
            out.append((w, self.winner(w)))
        for _ in range(boundaries):
            w0, w1 = self.shares(rng), self.shares(rng)
            a, b = self.winner(w0), self.winner(w1)
            if a is None or b is None or a == b:
                continue
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = (lo + hi) / 2
                if self.winner(w0 + mid * (w1 - w0)) == a:
                    lo = mid
                else:
                    hi = mid
            for t in (lo - 1e-3, hi + 1e-3):
                if 0 <= t <= 1:
                    w = w0 + t * (w1 - w0)
                    out.append((w, self.winner(w)))
        return [(w, x) for w, x in out if x is not None]

    # ----- sincere rankings behind a profile -----
    def behind(self, w, rows, const):
        """Numbers of voters per pair that give the ballot shares w and make every row hold with the
        most to spare: rows @ y - const >= spare (y: shares per pair). Returns (spare, y) or None if
        nothing holds by more than SPARE."""
        top = np.array([np.where(self.member > 0, r[None, :], -np.inf).max(axis=1) @ w for r in rows]) - const
        if top.min() <= SPARE:                                 # not even with the kindest rankings
            return None
        if self.plain:
            y = w[self.of]
            spare = float((rows @ y - const).min())
            return (spare, y) if spare > SPARE else None
        from scipy.optimize import linprog
        P = len(self.of)
        res = linprog(np.append(np.zeros(P), -1.0),
                      A_ub=np.concatenate([-rows, np.ones((len(rows), 1))], axis=1), b_ub=-const,
                      A_eq=np.concatenate([self.member, np.zeros((len(w), 1))], axis=1), b_eq=w,
                      bounds=[(0, None)] * P + [(None, 1)], method="highs")
        if res.status != 0 or -res.fun <= SPARE:
            return None
        return float(-res.fun), res.x[:P]

    def inside(self, rng, rows, const, wrong=(), corners=30, mixes=60, steps=8):
        """Electorates in which the rows hold (rows @ y - const >= 2 SPARE): shares per pair. First
        corners of that region, each the best electorate for a random aim (leaning towards electorates
        that rank one of the candidates `wrong` high, who must not win there), then mixtures of a few or
        of many of them, and from each mixture a short random walk inside the region. Nothing if the
        rows cannot hold."""
        from scipy.optimize import linprog
        P = len(self.of)
        found = []
        C = self.pos.shape[1]
        for _ in range(corners):
            aim = rng.normal(size=P)
            if len(wrong):                                    # mostly towards electorates that like a wrong winner
                x = wrong[rng.integers(len(wrong))]
                liked = ((C - 1 - self.pos[:, x]) / (C - 1)) ** (10 ** rng.uniform(-0.5, 0.5))
                aim -= 10 ** rng.uniform(-1, 2) * liked
            res = linprog(aim, A_ub=-rows, b_ub=np.full(len(rows), -(const + 2 * SPARE)),
                          A_eq=np.ones((1, P)), b_eq=[1.0], bounds=(0, None), method="highs")
            if res.status != 0:
                return
            found.append(np.clip(res.x, 0, None))
            yield found[-1]
        V = np.array(found)
        need = const + 2 * SPARE
        for _ in range(mixes):
            some = rng.choice(len(V), size=min(len(V), 1 + int(rng.geometric(0.25))), replace=False)   # mostly few
            y = rng.dirichlet(np.full(len(some), 10 ** rng.uniform(-1, 1))) @ V[some]
            yield y
            for _ in range(steps):                            # a walk from there, staying inside
                if rng.random() < 0.5:                        # voters move from one pair to another
                    i, j = rng.choice(P, 2, replace=False)
                    d = np.zeros(P)
                    d[i], d[j] = -1.0, 1.0
                else:                                         # or everywhere a little
                    d = rng.normal(size=P)
                    d -= d.mean()
                lo, hi = -np.inf, np.inf                      # how far either way: y + t d stays an electorate
                for value, slope in ((y, d), (rows @ y - need, rows @ d)):   # and the rows hold
                    with np.errstate(divide="ignore", invalid="ignore"):
                        t = np.where(np.abs(slope) > 1e-12, -value / slope, np.nan)
                    lo = max(lo, np.nanmax(np.where(slope > 1e-12, t, -np.inf)))
                    hi = min(hi, np.nanmin(np.where(slope < -1e-12, t, np.inf)))
                if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                    break
                y = np.clip(y + rng.uniform(lo, hi) * d, 0, None)
                yield y

    def nearest(self, y, rows, const):
        """The electorate closest to y (least voters moved) in which the rows hold, or None."""
        from scipy.optimize import linprog
        P = len(self.of)
        eye = np.eye(P)
        res = linprog(np.append(np.zeros(P), np.ones(P)),
                      A_ub=np.block([[eye, -eye], [-eye, -eye], [-rows, np.zeros((len(rows), P))]]),
                      b_ub=np.concatenate([y, -y, np.full(len(rows), -(const + 2 * SPARE))]),
                      A_eq=np.append(np.ones(P), np.zeros(P))[None], b_eq=[1.0], bounds=(0, None), method="highs")
        return np.clip(res.x[:P], 0, None) if res.status == 0 else None

    def whole(self, y, rows, const, winner):
        """The same in whole numbers: voters per pair for which the rows hold strictly and `winner`
        wins alone. Returns the number of voters, or 0."""
        Y = np.rint(y * (WHOLE * VOTERS / y.sum()))
        if not ((rows @ Y - const * Y.sum()) > 0).all():
            return 0
        o = self.count.outcome((self.member @ Y) @ self.F)
        return int(Y.sum()) if o[winner] == 1 else 0

    # ----- the properties, as rows -----
    def beats(self, a, j):
        """Row: the majority margin of a over j (as a share of the voters)."""
        return np.where(self.above[:, a, j], 1.0, -1.0)

    def top_set(self, S):
        """Row: the share of voters who rank the candidates S above all others."""
        return (self.pos[:, list(S)] < len(S)).all(axis=1).astype(float)


def _utilities(rng, n, C):
    """Utilities of n voters for C candidates, of many shapes (even, bunched at either end, with near
    ties), so that every honest ballot of every ranking turns up."""
    U = rng.random((n, C))
    shape = rng.integers(4, size=n)
    power = 10 ** rng.uniform(-1, 1, size=(n, 1))
    U = np.where((shape == 1)[:, None], U ** power, U)                   # bunched at the top or the bottom
    levels = rng.integers(2, 4, size=(n, 1))
    U = np.where((shape == 2)[:, None], np.floor(U * levels) / levels + 1e-6 * rng.random((n, C)), U)   # near ties
    U = np.where((shape == 3)[:, None], np.sort(rng.random((n, C)), axis=1)[np.arange(n)[:, None],
                                                                               np.argsort(U, axis=1)] ** 3, U)
    return U


def cases(H):
    """The criteria as cases: (criterion, rows, const, who may not win, what holds). A case speaks of
    the electorates where rows @ y - const > 0 (y: the share of voters per pair), and says a
    candidate x with bad(x) must not win."""
    C = H.count.C
    cands = range(C)
    out = []
    for a in cands:
        rest = [c for c in cands if c != a]
        out.append(("condorcet", np.array([H.beats(a, j) for j in rest]), 0.0, lambda x, a=a: x != a, dict(over=a)))
        out.append(("condorcet_loser", np.array([H.beats(j, a) for j in rest]), 0.0, lambda x, a=a: x == a, {}))
        out.append(("majority", H.top_set((a,))[None], 0.5, lambda x, a=a: x != a, dict(over=a)))
        out.append(("majority_loser", H.top_set(rest)[None], 0.5, lambda x, a=a: x == a, {}))
    for k in range(1, C):
        for S in combinations(cands, k):
            bad = lambda x, S=S: x not in S                   # noqa: E731
            out.append(("mutual_majority", H.top_set(S)[None], 0.5, bad, dict(over=S)))
            out.append(("smith", np.array([H.beats(s, j) for s in S for j in cands if j not in S]), 0.0, bad,
                        dict(over=S)))
    return out


def check(count, rng, randoms=300, boundaries=300, corners=40, mixes=60, moved=40, until=np.inf, H=None):
    """The criteria of SINCERE for the count's method: per criterion True (no violation found), a
    witness, or None (no honest ballots found); with "sincere_points", the profiles looked at.
    Three searches: (1) inside each case's own electorates (corners of that region, found with random
    aims, mixtures of them and random walks from the mixtures), who wins, each electorate tested against every case; (3) electorates
    met where a case's wrong candidate wins, above all the violations found for other cases, moved
    into the case's region by the fewest voters; (2) at random profiles of honest ballots and beside
    boundaries between winners, which sincere rankings behind the ballots make a case hold."""
    H = Honest(count, rng) if H is None else H
    out = {k: True for k, _ in SINCERE}
    if not len(H.ballots):
        return {**{k: None for k in out}, "sincere_points": 0, "honest_ballots": 0}
    todo = cases(H)
    R = np.concatenate([rows for _, rows, _, _, _ in todo])             # every case's rows, to test them all
    c = np.concatenate([np.full(len(rows), const) for _, rows, const, _, _ in todo])   # on one electorate
    ends = np.cumsum([len(rows) for _, rows, _, _, _ in todo])
    looked = 0
    back = _Reversal(H)
    seen = []                                                 # electorates met, with their winners
    for name, rows, const, bad, what in todo:                 # (1)
        if out[name] is not True or time.time() > until:
            continue
        for y in H.inside(rng, rows, const, [x for x in range(count.C) if bad(x)], corners, mixes):
            looked += 1
            x = H.winner(H.member @ y)
            if x is None:
                continue
            if len(seen) < 3000:
                seen.append((y, x))
            if out["reversal"] is True and looked % 2 == 0:
                out["reversal"] = back.test(y, rng)
            spare = np.minimum.reduceat(R @ y - c, np.append(0, ends[:-1]))
            for i in np.flatnonzero(spare > SPARE):           # every case that holds here
                name2, rows2, const2, bad2, what2 = todo[i]
                if out[name2] is True and bad2(x):
                    n = H.whole(y, rows2, const2, x)
                    if n:
                        out[name2] = dict(winner=x, voters=n, y=y, **what2)
            if out[name] is not True:
                break
    hits = [(w["y"], w["winner"]) for w in out.values() if isinstance(w, dict) and "y" in w]
    for name, rows, const, bad, what in todo:                 # (3)
        if out[name] is not True or time.time() > until:
            continue
        own = [(y, x) for y, x in seen if bad(x)]
        some = [own[i] for i in rng.choice(len(own), size=min(moved, len(own)), replace=False)] if own else []
        for y, x in [h for h in hits if bad(h[1])] + some:
            near = H.nearest(y, rows, const)
            looked += 1
            x2 = None if near is None else H.winner(H.member @ near)
            if x2 is not None and bad(x2):
                n = H.whole(near, rows, const, x2)
                if n:
                    out[name] = dict(winner=x2, voters=n, y=near, **what)
                    hits.append((near, x2))
                    break
    points = H.points(rng, randoms, boundaries)
    for w, x in points:                                       # (2)
        if time.time() > until:
            break
        for name, rows, const, bad, what in todo:
            if out[name] is not True or not bad(x):
                continue
            found = H.behind(w, rows, np.full(len(rows), const))
            if found is not None:
                n = H.whole(found[1], rows, const, x)
                if n:
                    out[name] = dict(winner=x, voters=n, y=found[1], **what)
    out["pareto"] = _pareto(H, rng)
    for y, _ in seen:                                         # reversal: every electorate met, then random ones
        if out["reversal"] is not True:
            break
        out["reversal"] = back.test(y, rng)
    if out["reversal"] is True:
        out["reversal"] = back.random(rng)
    out["sincere_points"] = looked + len(points)
    out["honest_ballots"] = len(H.ballots)
    return out


def _pareto(H, rng, tries=200):
    """Every voter ranks a above x, and x wins alone: a witness, or True."""
    C = H.count.C
    for a, x in permutations(range(C), 2):
        fits = H.above[:, a, x]                               # pairs whose ranking has a above x
        allowed = np.flatnonzero((H.member * fits[None, :]).sum(axis=1) > 0)
        if len(allowed) < 1:
            continue
        for _ in range(tries):
            N = np.rint(H.shares(rng, allowed) * WHOLE * VOTERS)
            if N.sum() and H.winner(N) == x:
                return dict(winner=x, over=a, voters=int(N.sum()))
    return True


class _Reversal:
    """Reversal symmetry: the same candidate must not win alone with every sincere ranking reversed
    (each voter then casting an honest ballot of the reversed ranking)."""

    def __init__(self, H):
        self.H = H
        self.ranks = sorted({tuple(r) for r in H.order})
        self.of = {r: np.flatnonzero((H.order == np.array(r)).all(axis=1)) for r in self.ranks}   # ranking -> pairs
        self.defined = all(tuple(reversed(r)) in self.of for r in self.ranks)

    def cast(self, q, rng):
        """Ballot numbers when the voters of each ranking (numbers q) cast honest ballots of that
        ranking reversed, split at random over those ballots."""
        N = np.zeros(len(self.H.ballots))
        for r, n in zip(self.ranks, q):
            pairs = self.of[tuple(reversed(r))]
            np.add.at(N, self.H.of[pairs], np.rint(n * rng.dirichlet(np.ones(len(pairs)))))
        return N

    def test(self, y, rng):
        """For the electorate y (shares per pair): a witness, True, or None if not defined."""
        if not self.defined:
            return None
        H = self.H
        Y = np.rint(y * (WHOLE * VOTERS / y.sum()))
        x = H.winner(H.member @ Y) if Y.sum() else None
        if x is None:
            return True
        q = np.array([Y[self.of[r]].sum() for r in self.ranks])
        return dict(winner=x, voters=int(Y.sum())) if H.winner(self.cast(q, rng)) == x else True

    def random(self, rng, tries=1500):
        """The test on random electorates."""
        if not self.defined:
            return None
        P = len(self.H.of)
        for _ in range(tries):
            found = self.test(rng.dirichlet(np.full(P, 10 ** rng.uniform(-1.5, 0.5))), rng)
            if found is not True:
                return found
        return True
