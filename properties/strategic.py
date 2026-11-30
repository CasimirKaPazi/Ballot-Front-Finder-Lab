"""What the count holds when voters reply to a poll (stage 2 of the notes on strategic information,
repository contextuality-voting-paradox, notes/strategic-information).

The model of beliefs is that of the notes' smooth model, for any method the count of which has flat
boundaries: a poll is a vector of expected shares of the method's ballots; every voter believes the
other ballots to have shares drawn from a Dirichlet distribution around the poll with precision s (plus
one half per ballot), and casts the ballot with the highest expected utility of the winner when it is
added with weight 0.002 (6000 samples, the same for every ballot; ties go to the most sincere ballot).
The poll moves 5 per cent towards the shares of the best replies, for 300 rounds, and is at rest if its
winner is the same over the last 100 rounds and no share moved by more than 0.03 over them.

The winners of the samples are read from the cells of the count (cells.py), which is what makes this
affordable for a method given only by its tally."""
import itertools

import numpy as np

from . import formats, polytope
from .cells import Cells
from .count import TOL

DELTA, STEP, ROUNDS, SAMPLES, PRIOR = 0.002, 0.05, 300, 6000, 0.5


def profile(model, n, m, rng):
    """Utilities of n voters for m candidates, as in the notes: "ic", impartial with random utilities
    (uniform), or "spatial", minus the distance in two dimensions (voters and candidates standard normal)."""
    if model == "ic":
        return rng.random((n, m))
    cand, V = rng.normal(size=(m, 2)), rng.normal(size=(n, 2))
    return -np.linalg.norm(V[:, None, :] - cand[None], axis=2)


def condorcet_winner(U):
    m = U.shape[1]
    for x in range(m):
        if all((U[:, x] > U[:, y]).sum() > len(U) / 2 for y in range(m) if y != x):
            return x
    return None


class Replies:
    """Best replies to polls for one method (a Count with its boundaries measured) and one electorate.
    `ballots` says which ballots the voters choose among: "format", every ballot of the format; "full",
    only those that rank every candidate without ties (the Borda and the instant runoff of the notes;
    the lab's ranking formats also allow truncation); "vertices", one ballot per vertex of the ballot
    polytope (what a best reply is in a large electorate; for formats with very many ballots, where
    the half per ballot in the beliefs would otherwise outweigh the poll)."""

    def __init__(self, count, rng, ballots="format", prior=PRIOR, samples=SAMPLES, delta=DELTA):
        self.count, self.rng = count, rng
        self.prior, self.samples, self.delta = prior, samples, delta
        self.cells = Cells(count, rng)
        X, C = count.X, count.C
        P = formats.preferences(count.method.ballot, X)
        self.allowed = np.arange(len(X))
        if ballots == "full":
            strict = np.array([len(set(p)) == C for p in P])
            if strict.any():                                  # (formats without such ballots keep all)
                self.allowed = np.flatnonzero(strict)
        elif ballots == "vertices":
            self.allowed = np.sort(polytope.vertices(count)[0])
        self.X, self.P = X[self.allowed], P[self.allowed]
        pts = count.points()[self.allowed]
        uniq, first = polytope._unique_rows(pts) if pts.shape[1] else (pts[:1], np.array([0]))
        self.choice = first                                   # one ballot per count vector (into allowed)
        self.same = np.array([int(np.abs(uniq - p).max(axis=1).argmin()) for p in pts])   # ballot -> its choice
        self._version = -1

    def _sides(self):
        """How far each allowed ballot moves a profile across each sheet (kept until a sheet is added)."""
        if self._version != self.cells.version:
            E = np.zeros((len(self.allowed), len(self.count.X)))
            E[np.arange(len(self.allowed)), self.allowed] = 1.0
            self._E, self._ballot = E, self.cells.sides(E)
            self._version = self.cells.version
        return self._ballot

    def winner(self, v):
        """The winner of the poll v (shares of the allowed ballots)."""
        return int(self.cells.lookup((v @ self._sides())[None], lambda i: v @ self._E)[0])

    def keys(self, U):
        """For the ties between ballots of equal expected utility: per voter and allowed ballot, how far
        the ballot is from sincere (pairs it ranks against the voter's preference, then its distance
        from the voter's honest ballot)."""
        M = self.count.method
        above = self.P[:, :, None] > self.P[:, None, :]                  # (ballots, i, j): the ballot has i over j
        worse = U[:, :, None] < U[:, None, :]                             # (voters, i, j): the voter has j over i
        inversions = np.einsum("bij,vij->vb", above.astype(float), worse.astype(float))
        honest = M.sincere(-U if M.inverse else U, 0.0, np.zeros(len(U)))
        distance = np.abs(self.X[None, :, :] - honest[:, None, :]).sum(axis=2)
        return inversions * 1e6 + distance

    def best(self, U, v, s, keys=None):
        """The ballot (index into the allowed ones) every voter casts at the poll v."""
        sides = self._sides()
        S = self.rng.dirichlet(s * v + self.prior, size=self.samples)
        k = len(self.choice)
        shifted = (S @ sides)[:, None, :] + self.delta * sides[self.choice][None]
        E = self._E

        def one(i):
            W = S[i // k] @ E
            W[self.allowed[self.choice[i % k]]] += self.delta
            return W

        win = self.cells.lookup(shifted.reshape(-1, sides.shape[1]), one).reshape(len(S), k)
        C = self.count.C
        prob = np.array([np.bincount(win[:, j][win[:, j] >= 0], minlength=C) for j in range(k)]) / len(S)
        EU = (U @ prob.T)[:, self.same]                                  # (voters, allowed ballots)
        keys = self.keys(U) if keys is None else keys
        tied = EU >= EU.max(axis=1, keepdims=True) - 1e-12
        return np.where(tied, keys, np.inf).argmin(axis=1)

    def run(self, U, v, s, rounds=ROUNDS, step=STEP):
        """From the poll v: (at rest?, the last poll's winner, the last poll)."""
        keys = self.keys(U)
        polls, wins = [], []
        for _ in range(rounds):
            b = self.best(U, v, s, keys)
            v = (1 - step) * v + step * np.bincount(b, minlength=len(v)) / len(U)
            polls.append(v.copy())
            wins.append(self.winner(v))
        rest = len(set(wins[-100:])) == 1 and np.abs(polls[-1] - polls[-101]).max() < 0.03
        return rest, wins[-1], v

    def starts(self, U, rng, randoms=3):
        """Starting polls: the sincere one, one concentrated on each ordered pair of front-runners (the
        ballots that put the first alone on top get 0.54 between them, those of the second 0.4, every
        ballot 0.02 besides), and a few random ones."""
        M, C, k = self.count.method, self.count.C, len(self.allowed)
        honest = M.sincere(-U if M.inverse else U, 0.0, np.zeros(len(U)))
        cast = np.abs(self.X[None, :, :] - honest[:, None, :]).sum(axis=2).argmin(axis=1)   # (the nearest allowed)
        out = [np.bincount(cast, minlength=k) / len(U)]
        top = [np.flatnonzero((self.P[:, c][:, None] > np.delete(self.P, c, axis=1)).all(axis=1)) for c in range(C)]
        for L, R in itertools.permutations(range(C), 2):
            if len(top[L]) and len(top[R]):
                v = np.full(k, 0.02)
                v[top[L]] += 0.54 / len(top[L])
                v[top[R]] += 0.4 / len(top[R])
                out.append(v / v.sum())
        return out + [rng.dirichlet(np.ones(k)) for _ in range(randoms)]


def at_poll(replies, U, b, leader, tol=1e-6):
    """The quantities of the notes at one poll, from the ballots b the voters cast there (indices into
    the allowed ballots) and the poll's leader:
        in_use      different count vectors among the ballots cast
        vertices    how many of them are vertices of the ballot polytope
        rank        strategic rank: the rank of the count's numbers over these voters, without the size
        revealed    pairs (i, j) on which all voters with the same count vector agree
        certified   pairs whose majority row (+1 for a voter who prefers i, -1 otherwise) is a combination
                    of the count's rows over these voters, within tol (root mean square of what is left)
        star        every pair with the leader is certified;  level  3 all pairs, 2 the star, else 1"""
    count, C = replies.count, replies.count.C
    pts = count.points()[replies.allowed]
    vert = set(np.flatnonzero(np.isin(replies.allowed, polytope.vertices(count)[0])).tolist())
    vertex_points = pts[sorted(vert)] if vert else pts[:0]
    used = np.unique(replies.same[b])                                    # the count vectors in use
    is_vertex = [bool(len(vertex_points)) and np.abs(vertex_points - pts[replies.choice[u]]).max(axis=1).min() < TOL
                 for u in used]
    group = np.searchsorted(used, replies.same[b])                       # per voter: which count vector
    M = np.vstack([pts[replies.choice[used]].T, np.ones(len(used))])     # rows of the count, per count vector
    rank = int(np.linalg.matrix_rank(M, tol=1e-6)) - 1
    weight = np.bincount(group, minlength=len(used)).astype(float)
    revealed, certified = [], []
    for i, j in itertools.combinations(range(C), 2):
        prefers = np.where(U[:, i] > U[:, j], 1.0, -1.0)
        mean = np.bincount(group, weights=prefers, minlength=len(used)) / weight
        if np.abs(np.abs(mean) - 1).max() > 1e-12:                       # some group disagrees within itself
            continue
        revealed.append((i, j))
        x = np.linalg.lstsq(M.T * np.sqrt(weight)[:, None], mean * np.sqrt(weight), rcond=None)[0]
        if np.sqrt((weight * (M.T @ x - mean) ** 2).sum() / weight.sum()) < tol:
            certified.append((i, j))
    star = all((min(leader, c), max(leader, c)) in certified for c in range(C) if c != leader)
    level = 3 if len(certified) == C * (C - 1) // 2 else 2 if star else 1
    return dict(in_use=len(used), vertices=int(sum(is_vertex)), rank=rank, revealed=revealed,
                certified=certified, star=star, level=level)


def opposite(replies, U, v, s, b):
    """The number e of the notes (Bounds from Criteria, Proposition 4): every voter gets an opposite,
    with the utilities negated, who replies to the same poll; the rank of the sums of the two count
    vectors over the pairs, beyond a constant vector."""
    pts = replies.count.points()[replies.allowed]
    sums = pts[b] + pts[replies.best(-U, v, s)]
    return int(np.linalg.matrix_rank(sums - sums.mean(axis=0), tol=1e-6))


def reader_error(polls, labels, groups, C, feature, permute=None, folds=5, seed=0):
    """The error of a fitted reader of the count: a multinomial logistic regression from the count at a
    resting poll (`feature(polls)`: the count per voter) to the Condorcet winner, tested on profiles
    (groups) not used for fitting. `permute`, if given, lists for every renaming of the candidates how
    the polls and the labels change; the fit then uses every renaming of its data, as a neutral rule would."""
    from scipy.optimize import minimize
    polls, labels, groups = np.asarray(polls, float), np.asarray(labels), np.asarray(groups)
    if len(set(groups.tolist())) < folds or len(polls) < 4 * folds:
        return None
    features = feature(polls)
    mean, sd = features.mean(axis=0), features.std(axis=0) + 1e-9

    def design(F):
        return np.concatenate([(F - mean) / sd, np.ones((len(F), 1))], axis=1)

    def fit(F, y):
        A, Y = design(F), np.eye(C)[y]

        def loss(w):
            Z = A @ w.reshape(A.shape[1], C)
            Z -= Z.max(axis=1, keepdims=True)
            logp = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
            grad = A.T @ (np.exp(logp) - Y) / len(A) + 2e-3 * w.reshape(A.shape[1], C)
            return -(Y * logp).sum() / len(A) + 1e-3 * (w ** 2).sum(), grad.ravel()

        return minimize(loss, np.zeros(A.shape[1] * C), jac=True, method="L-BFGS-B").x.reshape(A.shape[1], C)

    rng = np.random.default_rng(seed)
    names = rng.permutation(sorted(set(groups.tolist())))
    wrong = total = 0
    for f in range(folds):
        test = np.isin(groups, names[f::folds])
        F, y = features[~test], labels[~test]
        if permute is not None:
            F = np.concatenate([feature(move(polls[~test])) for move, _ in permute])
            y = np.concatenate([rename[labels[~test]] for _, rename in permute])
        w = fit(F, y)
        wrong += int(((design(features[test]) @ w).argmax(axis=1) != labels[test]).sum())
        total += int(test.sum())
    return wrong / total if total else None


def renamings(replies):
    """For every renaming of the candidates: how a poll's count changes (as a function of the count
    features: polls go through the ballots, so this works on polls) and how a candidate's index changes.
    Returns pairs (move, rename) where move takes polls (rows, allowed ballots) to polls."""
    C = replies.count.C
    index = {tuple(x): i for i, x in enumerate(replies.X)}
    out = []
    for pi in itertools.permutations(range(C)):
        pi = np.array(pi)                                     # candidate c becomes pi[c]
        to = []
        for x in replies.X:
            y = np.empty(C)
            y[pi] = x
            if tuple(y) not in index:
                return None
            to.append(index[tuple(y)])
        to = np.array(to)

        def move(V, to=to):
            W = np.zeros_like(V)
            W[:, to] = V
            return W

        out.append((move, pi))
    return out
