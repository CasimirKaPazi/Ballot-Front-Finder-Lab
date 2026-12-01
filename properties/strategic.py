"""What the count holds when voters reply to a poll (stage 2 of the notes on strategic information,
repository contextuality-voting-paradox, notes/strategic-information).

The model of beliefs is that of the notes' smooth model, for any method the count of which has flat
boundaries: a poll is a vector of expected shares of the method's ballots; every voter believes the
other ballots to have shares drawn from a Dirichlet distribution around the poll with precision s (plus a
weight of 3 spread over the vertices of the ballot polytope), and casts the ballot with the highest expected utility of the winner when it is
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

DELTA, STEP, ROUNDS, SAMPLES, PRIOR = 0.002, 0.05, 300, 6000, 3.0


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
    polytope (what a best reply is in a large electorate; for formats with very many ballots)."""

    def __init__(self, count, rng, ballots="format", prior=PRIOR, samples=SAMPLES, delta=DELTA,
                 values="samples"):
        self.count, self.rng = count, rng
        self.samples, self.delta, self.values = samples, delta, values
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
        # what the beliefs add to s times the poll: the weight `prior` in all, spread evenly over the
        # vertices of the polytope of these ballots (it does not grow with the format; with six vertices
        # it is one half each, the notes' first model)
        corner = first[polytope._hull(uniq)[0]] if len(uniq) > 1 else first
        self.prior = np.zeros(len(self.allowed))
        self.prior[corner] = prior / len(corner)
        self._version = -1

    def _sides(self):
        """How far each allowed ballot moves a profile across each sheet (kept until a sheet is added)."""
        if self._version != self.cells.version:
            E = np.zeros((len(self.allowed), len(self.count.X)))
            E[np.arange(len(self.allowed)), self.allowed] = 1.0
            self._E, self._ballot = E, self.cells.sides(E)
            # The sheets are measured to about one part in a million. Ballots that move a profile equally
            # far across a sheet must do so exactly, or the error on a heavy sheet drowns a light one:
            # per sheet, values closer than 1e-5 are made one value (true differences are far larger).
            even = self._ballot.copy()
            for k in range(even.shape[1]):
                order = np.argsort(even[:, k])
                start = np.concatenate([[0], np.flatnonzero(np.diff(even[order, k]) > 1e-5) + 1, [len(order)]])
                for a, b in zip(start[:-1], start[1:]):
                    even[order[a:b], k] = even[order[a:b], k].mean()
            self._even = even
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
        if self.values == "sheets":
            return self.best_on_sheets(U, v, s, keys)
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

    # ----- values without sampling profiles: the belief on the sheets -----
    def on_sheets(self, v, s, samples=2000, widths=(1, 4, 16, 64), turns=3):
        """What a ballot is worth, to first order in its weight, is a sum over the sheets between
        winners: how far the ballot moves the profile across the sheet, times what lies on the sheet,
        the density of the belief there weighted with the gain from the winner on one side to the
        winner on the other. This gives the second factor: per sheet a vector over the candidates
        (+ for the winner on the positive side, - for the other), as `mant * exp(expo)` (the sheets can
        differ by hundreds of orders of magnitude).

        The density on a sheet is not met by drawing profiles. Instead, for a drawn profile the shares
        of two ballots are shifted against each other until the profile lies on the sheet; given the
        rest of the profile, the density of that split is known exactly (a Beta distribution). So
        that sheets far from the poll are met too, the profiles are drawn not only from the belief:
        first also from wider ones (`widths`: the same poll with less precision), then, in `turns`,
        from beliefs of the same precision centred where the last turn found the most, for each
        sheet and pair of winners. Every draw is weighted back to the belief."""
        from scipy.special import gammaln, logsumexp
        from scipy.stats import beta
        self._sides()
        H, version = self._even, self.cells.version
        alpha = s * v + self.prior
        J = np.flatnonzero(alpha > 0)
        aJ, HJ, C = alpha[J], H[J], self.count.C
        full = np.zeros(len(self.count.X))

        def logdir(X, a):
            return gammaln(a.sum()) - gammaln(a).sum() + ((a - 1) * np.log(X)).sum(axis=1)

        drawn = [aJ / w for w in widths]                      # the beliefs the profiles are drawn from
        for turn in range(turns):
            each = max(samples // len(drawn), 50)
            P = np.concatenate([self.rng.dirichlet(a, size=each) for a in drawn])
            P = P[(P > 1e-300).all(axis=1)]
            mant, expo = np.zeros((H.shape[1], C)), np.full(H.shape[1], -np.inf)
            centres = {}
            for k in range(H.shape[1]):
                h = HJ[:, k]
                reach = (aJ[:, None] + aJ[None, :]) * np.abs(h[:, None] - h[None, :])
                i, j = np.unravel_index(reach.argmax(), reach.shape)    # the two ballots to shift
                if reach[i, j] <= 0:
                    continue
                c = P[:, i] + P[:, j]
                root = -(P @ h - h[i] * P[:, i] - h[j] * P[:, j] + h[j] * c) / (h[i] - h[j])
                ok = (root > 1e-12 * c) & (root < (1 - 1e-12) * c)
                if not ok.any():
                    continue
                Q, c, root = P[ok].copy(), c[ok], root[ok]
                merged = np.concatenate([np.delete(Q, [i, j], axis=1), c[:, None]], axis=1)   # all but the split
                fold = lambda a: np.append(np.delete(a, [i, j]), a[i] + a[j])    # noqa: E731
                weight = logdir(merged, fold(aJ)) - (logsumexp([logdir(merged, fold(a)) for a in drawn], axis=0)
                                                     - np.log(len(drawn)))
                weight += beta.logpdf(root / c, aJ[i], aJ[j]) - np.log(c) - np.log(abs(h[i] - h[j]))
                Q[:, i], Q[:, j] = root, c - root
                sides = Q @ HJ
                up, down = sides.copy(), sides.copy()
                up[:, k], down[:, k] = 1.0, -1.0
                step = 1e-4 * np.sign(h[i] - h[j])             # (well beyond what the sheets are measured to)

                def one(r, Q=Q, i=i, j=j, step=step):
                    W = full.copy()
                    W[self.allowed[J]] = Q[r % len(Q)]
                    move = step * Q[r % len(Q)].sum() * (1 if r < len(Q) else -1)
                    W[self.allowed[J[i]]] += move
                    W[self.allowed[J[j]]] -= move
                    return W

                clear = np.abs(np.delete(sides, k, axis=1)).min(axis=1) > 1e-3 * Q.sum(axis=1) if sides.shape[1] > 1 \
                    else np.ones(len(Q), bool)                           # no second sheet within reach of the step
                win = self.cells.lookup(np.concatenate([up, down]), one, np.concatenate([clear, clear]))
                plus, minus = win[:len(Q)], win[len(Q):]
                real = (plus != minus) & (plus >= 0) & (minus >= 0) & np.isfinite(weight)
                if not real.any():
                    continue
                top = weight[real].max()
                w = np.exp(weight[real] - top)
                mant[k] = (np.bincount(plus[real], weights=w, minlength=C)
                           - np.bincount(minus[real], weights=w, minlength=C)) / len(P)
                expo[k] = top
                for a_, b_ in set(zip(plus[real].tolist(), minus[real].tolist())):   # where most was found
                    here = np.flatnonzero(real & (plus == a_) & (minus == b_))
                    centres[(k, a_, b_)] = Q[here[weight[here].argmax()]]
            if self.cells.version != version:                  # a sheet was added on the way: once more
                return self.on_sheets(v, s, samples, widths, turns)
            drawn = [aJ] + [s * m / m.sum() + self.prior[J] + 1e-3 for m in centres.values()]
        return H, mant, expo

    def best_on_sheets(self, U, v, s, keys=None):
        """The ballot every voter casts at the poll v, with the values of on_sheets: exactly linear in
        what the ballot adds to the count. Sheets that differ by many orders of magnitude are compared
        in turn, the heaviest first, the lighter ones deciding only between ballots the heavier leave
        equal; what all leave equal goes to the most sincere ballot."""
        H, mant, expo = self.on_sheets(v, s)
        can = np.ones((len(U), H.shape[0]), bool)
        left = np.isfinite(expo)
        while left.any() and (can.sum(axis=1) > 1).any():
            top = expo[left].max()
            band = left & (expo > top - 30)
            V = (U @ (mant[band] * np.exp(expo[band] - top)[:, None]).T) @ H[:, band].T
            V = np.where(can, V, -np.inf)
            size = np.abs(np.where(can, V, 0)).max(axis=1, keepdims=True) + 1e-300
            can &= V >= V.max(axis=1, keepdims=True) - 1e-9 * size
            left &= ~band
        keys = self.keys(U) if keys is None else keys
        return np.where(can, keys, np.inf).argmin(axis=1)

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
        star        every pair with the leader is certified;  level  3 all pairs, 2 the star, else 1
    and the graded reading, per pair, as two means: over the pairs with the leader, and over the others
        misread     the share of voters in the minority on the pair among those with their count vector
                    (zero exactly when the pair is revealed)
        remainder   the root mean square of the voters' comparison (+1, -1) left by the best linear
                    reading of the count vectors (zero exactly when the pair is certified)"""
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
    misread, remainder = {True: [], False: []}, {True: [], False: []}
    for i, j in itertools.combinations(range(C), 2):
        prefers = np.where(U[:, i] > U[:, j], 1.0, -1.0)
        mean = np.bincount(group, weights=prefers, minlength=len(used)) / weight
        x = np.linalg.lstsq(M.T * np.sqrt(weight)[:, None], mean * np.sqrt(weight), rcond=None)[0]
        # what the best reading of the count vectors leaves of the voters' comparisons: the spread
        # inside the groups (1 - mean^2) and what the count's rows miss of the groups' means
        left = np.sqrt((weight * ((1 - mean ** 2) + (M.T @ x - mean) ** 2)).sum() / weight.sum())
        with_leader = leader in (i, j)
        misread[with_leader].append(float((weight * (1 - np.abs(mean)) / 2).sum() / weight.sum()))
        remainder[with_leader].append(float(left))
        if np.abs(np.abs(mean) - 1).max() < 1e-12:                       # every group agrees within itself
            revealed.append((i, j))
            if left < tol:
                certified.append((i, j))
    star = all((min(leader, c), max(leader, c)) in certified for c in range(C) if c != leader)
    level = 3 if len(certified) == C * (C - 1) // 2 else 2 if star else 1
    mean_of = lambda x: float(np.mean(x)) if x else float("nan")         # noqa: E731
    return dict(in_use=len(used), vertices=int(sum(is_vertex)), rank=rank, revealed=revealed,
                certified=certified, star=star, level=level,
                misread=(mean_of(misread[True]), mean_of(misread[False])),
                remainder=(mean_of(remainder[True]), mean_of(remainder[False])))


def opposite(replies, U, v, s, leader):
    """Every voter gets an opposite, with the utilities negated, who replies to the same poll (valued
    with the same samples, so that what is a gain to one is the same loss to the other). On this
    doubled electorate, on which the three numbers of the notes' Proposition 4 (Bounds from Criteria)
    can be compared: at_poll (its rank and certified pairs), and
        e       the rank of the sums of the two count vectors over the pairs, beyond a constant vector:
                how many of the count's numbers go to what neither target depends on
        apart   the share of the pairs whose sum differs from the most common sum (e is 0 exactly
                when this is 0, and jumps as soon as one pair departs)
    Returns these and the ballots of the voters themselves."""
    pts = replies.count.points()[replies.allowed]
    both = replies.best(np.concatenate([U, -U]), v, s)
    b, other = both[:len(U)], both[len(U):]
    sums = pts[b] + pts[other]
    out = at_poll(replies, np.concatenate([U, -U]), both, leader)
    out["e"] = int(np.linalg.matrix_rank(sums - sums.mean(axis=0), tol=1e-6))
    n = np.unique(np.round(sums, 6), axis=0, return_counts=True)[1]
    out["apart"] = float(1 - n.max() / len(sums))
    return out, b


def reader_error(polls, winners, labels, groups, C, feature, permute=None, folds=5, seed=0):
    """The error of a fitted reader of the count: a multinomial logistic regression from the count at a
    resting poll (`feature(polls)`: the count per voter) to the Condorcet winner, tested on profiles
    (groups) not used for fitting. The reader is also told the method's own winner at the poll, so that
    it differs from the method's rule only where the count has more to say (without it, a linear reader
    says little about rules that are not linear in the count). `permute`, if given, lists for every renaming of the candidates how the polls and the candidates change; the
    fit then uses every renaming of its data, as a neutral rule would."""
    from scipy.optimize import minimize
    polls, winners, labels, groups = np.asarray(polls, float), np.asarray(winners), np.asarray(labels), np.asarray(groups)
    if len(set(groups.tolist())) < folds or len(polls) < 4 * folds:
        return None

    def raw(V, w):
        return np.concatenate([feature(V), np.eye(C)[w]], axis=1)

    features = raw(polls, winners)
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
            F = np.concatenate([raw(move(polls[~test]), rename[winners[~test]]) for move, rename in permute])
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
