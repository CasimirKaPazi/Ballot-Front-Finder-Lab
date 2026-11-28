"""The count of a method: the coarsest additive summary of ballots that determines the outcome, found
by looking. A method's features are an additive summary that determines the outcome, but they can
hold more than it ever depends on. So boundaries between outcomes are searched in large random
profiles and the normal of each is measured (by how much each of a set of ballots moves the outcome
across); the normals found span what the outcome depends on. A test then tries changes of ballots that
no normal sees and takes in what it finds. Both steps are random: every normal kept is real, a boundary
that random profiles rarely come near can be missed. tools/information.py says more."""
import time

import numpy as np

from .formats import ENUMERATE

VOTERS = 100000   # the size of the profiles in which boundaries are looked for
DELTA = 1e-3      # how far from a boundary the normal is measured (in ballots; far above the tallies' EPS)
REACH = 10.0      # how far a single direction is followed to find the boundary again (in ballots)
CHECK = 1e-5      # a normal is kept if it predicts the boundary in other directions this closely
TOL = 1e-4        # normals are measured to about 1e-6; count vectors closer than this are the same


class Count:
    """A method's count for C candidates: the ballots, what each adds to the features (with the size of
    the electorate as one more number), and a basis of the space these span."""

    def __init__(self, method, C):
        self.method, self.C = method, C
        self.X = ENUMERATE[method.ballot](C)
        F = method.features(self.X)
        self.F = np.concatenate([F, np.ones((len(F), 1))], axis=1)       # last column: one voter
        self.basis = _independent_rows(self.F)                           # ballots whose vectors span the rest
        self.E = self.F[self.basis]                                      # (D, d + 1)
        self.D = len(self.basis)
        self.coords = np.linalg.lstsq(self.E.T, self.F.T, rcond=None)[0].T   # each ballot in the basis: (k, D)
        self.size = np.ones(self.D)                                      # the size of the electorate on the basis
        self.normals = np.zeros((0, self.D))                             # an orthonormal basis of the normals found
        self.raw = []                                                    # every normal measured
        self.walls = []                                                  # the boundaries between two winners
        self._last = None
        self.cache = {}                                                  # for what is derived from the count

    def outcome(self, S):
        """The outcome at summed features S (with the size as last entry), as something to compare."""
        self.method._C = self.C
        return tuple(np.round(np.asarray(self.method.decide(self.method.unpack(S[:-1])), float), 6))

    def profile(self, rng, n=VOTERS):
        """A random profile of n voters as the number casting each ballot (not whole numbers); its summed
        features are profile @ self.F. The shares of the ballots are drawn in three
        ways, so that mixed, lopsided and nearly balanced profiles all occur: over all ballots, from
        even to uneven; over a few ballots only; and close to equal shares of every ballot, where
        everything is nearly tied and the boundaries of most rules meet."""
        k = len(self.F)
        w = 0.02 * rng.dirichlet(np.ones(k))                  # a little of everything: no exact ties
        mode = rng.integers(3)
        if mode == 0:
            w += 0.98 * rng.dirichlet(np.full(k, 10 ** rng.uniform(-2, 0.5)))
        elif mode == 1:
            some = rng.choice(k, size=min(k, int(rng.integers(2, 9))), replace=False)
            w[some] += 0.98 * rng.dirichlet(np.ones(len(some)))
        else:
            w = np.ones(k) + 10 ** rng.uniform(-3, 0) * rng.uniform(-1, 1, size=k)
            w /= w.sum()
        return n * w

    # ----- what the outcome depends on -----
    def normal(self, rng, W0=None, W1=None):
        """One boundary between two outcomes and how it lies: the normal as its values on the basis
        (a row of self.normals), or None if no clean boundary was found. Between two random profiles,
        or between the two given (as numbers of voters per ballot)."""
        if W0 is None:
            W0, W1 = self.profile(rng), self.profile(rng)
        S0, S1 = W0 @ self.F, W1 @ self.F
        a, b = self.outcome(S0), self.outcome(S1)
        if a == b:
            return None
        lo, hi = 0.0, 1.0
        for _ in range(60):                                   # two outcomes that meet on the way from S0 to S1
            mid = (lo + hi) / 2
            o = self.outcome(S0 + mid * (S1 - S0))
            if o == a:
                lo = mid
            else:
                hi = mid
        w = (S1 - S0) / np.linalg.norm(S1 - S0)
        star = S0 + (lo + hi) / 2 * (S1 - S0)
        base = star - DELTA * w
        b = self.outcome(star + DELTA * w)                    # (at the boundary itself the tally sees a tie)
        if self.outcome(base) != a or b == a:
            return None
        nv = np.zeros(self.D)
        for k in range(self.D):                               # follow each basis ballot until the boundary
            t = self._crossing(base, self.E[k], a, b)
            if t is None:
                return None
            nv[k] = 0.0 if t == 0 else DELTA / t
        for _ in range(6):                                    # the boundary is flat here: other directions agree
            v = rng.normal(size=self.D)
            slope = nv @ v
            if abs(slope) * REACH < 2 * DELTA:
                continue
            t = DELTA / slope
            d = v @ self.E
            if self.outcome(base + (1 - CHECK) * t * d) != a or self.outcome(base + (1 + CHECK) * t * d) != b:
                return None
        if not nv.any():
            return None
        nv = nv / np.linalg.norm(nv)
        if max(a) == 1 and max(b) == 1:                       # a boundary between two winners: kept for
            step = (lo + hi) / 2 - DELTA / np.linalg.norm(S1 - S0)
            self._last = Wall(int(np.argmax(a)), int(np.argmax(b)), nv, base, w, W0 + step * (W1 - W0))
        else:
            self._last = None
        return nv

    def _crossing(self, base, d, a, b):
        """Where base + t d passes from outcome a to b within REACH: t, 0 for nowhere, None for unclear."""
        up, down = self.outcome(base + REACH * d), self.outcome(base - REACH * d)
        if up == a and down == a:
            return 0
        if (up == b) == (down == b) or {up, down} - {a, b}:
            return None
        sign = 1.0 if up == b else -1.0
        lo, hi = 0.0, REACH
        for _ in range(40):
            mid = (lo + hi) / 2
            if self.outcome(base + sign * mid * d) == a:
                lo = mid
            else:
                hi = mid
        return sign * (lo + hi) / 2

    def search(self, rng, points=300, patience=150, until=np.inf):
        """Collect normals until the rank reaches what the features allow, or `patience` boundaries in a
        row add nothing, or `points` boundaries were looked at, or the time `until` has come."""
        quiet = found = 0
        for _ in range(20 * points):
            if found >= points or quiet >= patience or self.dim() >= self.D or time.time() > until:
                break
            nv = self.normal(rng)
            if nv is None:
                continue
            found += 1
            quiet = 0 if self.add(nv) else quiet + 1
        return found

    def add(self, nv):
        """Take in a measured normal; True if it lies outside the span of those found before."""
        self.raw.append(nv)
        if self._last is not None and self._last.normal is nv:
            self.walls.append(self._last)
        rest = nv - self.normals.T @ (self.normals @ nv)
        new = np.linalg.norm(rest) > 1e-3
        if new:
            self.normals = np.vstack([self.normals, rest / np.linalg.norm(rest)])
        return new

    def more_walls(self, rng, n, until=np.inf):
        """Measure boundaries until there are n between two winners (for the criteria), or time is up."""
        for _ in range(40 * n):
            if len(self.walls) >= n or time.time() > until:
                break
            nv = self.normal(rng)
            if nv is not None:
                self.add(nv)

    def settle(self):
        """The basis of the normals from all those measured together (their errors average out)."""
        if self.raw:
            self.normals = np.linalg.svd(np.array(self.raw), full_matrices=False)[2][:self.dim()]

    def dim(self):
        return len(self.normals)

    def refute(self, rng, trials=2000, until=np.inf):
        """Test that nothing else matters: a change of ballots on which every normal found vanishes should
        never change the outcome. Such changes are drawn at random (so many voters casting some ballots
        instead of others) and applied to random profiles, small and large. Where the outcome differs,
        the boundary in between is measured: a normal outside those found is taken in ("new"); one
        inside them means the change was not quite blind to them (rounding), which is no finding.
        Returns "new", "clean" (nothing found), or "unclear" (differences whose boundary could not be
        measured, or out of time)."""
        if self.dim() >= self.D:
            return "clean"
        null = np.linalg.svd(self.normals, full_matrices=True)[2][self.dim():] if self.dim() else np.eye(self.D)
        unclear = 0
        for _ in range(trials):
            if time.time() > until:
                return "unclear"
            c = rng.normal(size=len(null)) @ null             # a change the normals found do not see
            W = self.profile(rng)
            for share in (0.01, 0.3, 3.0):
                t = share * VOTERS / np.abs(c).sum()
                Wp, Wm = W.copy(), W.copy()
                Wp[self.basis] += t * np.clip(c, 0, None)
                Wm[self.basis] += t * np.clip(-c, 0, None)
                a, b = self.outcome(Wp @ self.F), self.outcome(Wm @ self.F)
                if a == b or max(a) < 1 or max(b) < 1:        # (a tie is no difference to measure)
                    continue
                nv = self.normal(rng, Wp, Wm)
                if nv is None:
                    unclear += 1
                elif self.add(nv):
                    return "new"
        return "unclear" if unclear > 2 else "clean"

    def complete(self, rng, trials=2000, until=np.inf):
        """Test and take in what the test finds, in turn, until it finds nothing more (True); False if
        it ends unclear (the count found may then be too small)."""
        for _ in range(4 * self.D):
            self.settle()
            result = self.refute(rng, trials, until)
            if result != "new":
                return result == "clean"
        return False

    # ----- results -----
    def rank(self):
        """The rank of the count found, not counting the size of the electorate, and the most the
        features allow."""
        with_size = _row_space(np.vstack([self.normals, self.size / np.sqrt(self.D)]))
        return len(with_size) - 1, self.D - 1

    def points(self):
        """What each ballot adds to the count found: (k, rank found)."""
        return self.coords @ self.normals.T


class Wall:
    """A boundary between the winners a and b: its normal (on the basis, towards b), a profile just on
    a's side of it (summed features, and as voters per ballot) and the direction across."""
    def __init__(self, a, b, normal, base, w, weights):
        self.a, self.b, self.normal, self.base, self.w, self.weights = a, b, normal, base, w, weights


def _independent_rows(F):
    """Indices of rows of F that are linearly independent and span all rows (greedy, in order)."""
    out, Q = [], np.zeros((0, F.shape[1]))
    for i, f in enumerate(F):
        r = f - Q.T @ (Q @ f)
        if np.linalg.norm(r) > 1e-8 * max(1.0, np.linalg.norm(f)):
            Q = np.vstack([Q, r / np.linalg.norm(r)])
            out.append(i)
            if len(out) == F.shape[1]:
                break
    return out


def _row_space(M, tol=1e-3):
    """An orthonormal basis of the rows of M (rows are unit vectors measured to about 1e-5)."""
    if not len(M):
        return M
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[s > tol]


def lottery(count, rng, tries=20):
    """True if the method's outcome is a lottery at ordinary profiles (no boundaries to look for)."""
    outs = [count.outcome(count.profile(rng) @ count.F) for _ in range(tries)]
    return sum(max(o) < 1 - 1e-6 for o in outs) > tries / 2
