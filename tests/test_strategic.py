"""Tests of properties/strategic.py and properties/cells.py (what the count holds when voters reply to
a poll), against the corner cases of the notes on strategic information, where the replies are known.
Run from the lab's folder:
python tests/test_strategic.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import METHODS  # noqa: E402
from properties import strategic  # noqa: E402
from properties.count import Count  # noqa: E402


def replies(name, ballots="format", C=3):
    count = Count(METHODS[name], C)
    rng = np.random.default_rng(0)
    count.search(rng)
    assert count.complete(rng)
    count.settle()
    count.more_walls(rng, 200)
    return strategic.Replies(count, rng, ballots=ballots)


def cast(R, ballots):
    index = {tuple(x): i for i, x in enumerate(R.X)}
    return np.array([index[tuple(b)] for b in ballots])


U = np.random.default_rng(3).random((2000, 3))
L, RU = 0, 1                                                   # the poll's leader and the runner-up

# Approval under the leader rule (approve everyone preferred to the leader, and the leader if preferred
# to the runner-up): 2^(m-1) count vectors, strategic rank m - 1, the leader's row certified, no other pair
R = replies("Approval")
B = []
for u in U:
    b = (u > u[L]).astype(float)
    b[L] = float(u[L] > u[RU])
    B.append(b)
q = strategic.at_poll(R, U, cast(R, B), L)
assert (q["in_use"], q["vertices"], q["rank"], q["certified"], q["level"]) == (4, 4, 2, [(0, 1), (0, 2)], 2), q

# Plurality: the vote for the preferred front-runner certifies that pair and nothing else; sincere votes
# reveal nothing. Never the leader's row
R = replies("Plurality")
q = strategic.at_poll(R, U, cast(R, [np.eye(3)[L if u[L] > u[RU] else RU] for u in U]), L)
assert (q["in_use"], q["rank"], q["certified"], q["level"]) == (2, 1, [(0, 1)], 1), q
q = strategic.at_poll(R, U, cast(R, [np.eye(3)[u.argmax()] for u in U]), L)
assert (q["in_use"], q["rank"], q["certified"], q["level"]) == (3, 2, [], 1), q

# Borda with full rankings in the corner (the preferred front-runner first, the other last):
# strategic rank m - 2, the leader's row not certified
R = replies("Borda", "full")
assert len(R.allowed) == 6
B = []
for u in U:
    a, z = (L, RU) if u[L] > u[RU] else (RU, L)
    b = np.zeros(3)
    b[a], b[3 - a - z] = 2, 1
    B.append(b)
q = strategic.at_poll(R, U, cast(R, B), L)
assert (q["in_use"], q["rank"], q["star"]) == (2, 1, False), q

# A method that reads the margins, with sincere full rankings: every pair certified
R = replies("Minimax", "full")
q = strategic.at_poll(R, U, cast(R, [np.argsort(np.argsort(u)).astype(float) for u in U]), L)
assert (q["in_use"], q["rank"], q["level"]) == (6, 3, 3), q

# The cells give the method's own winners
rng = np.random.default_rng(5)
W = rng.dirichlet(np.ones(len(R.count.X)), size=400)
win = R.cells.lookup(R.cells.sides(W), lambda i: W[i])
assert all(R.cells.winner(w) in (-1, x) for w, x in zip(W, win)) and R.cells.wrong == 0

# One run of the model: Plurality comes to rest on two candidates
R = replies("Plurality")
V = strategic.profile("ic", 101, 3, np.random.default_rng(11))
with R.count.method.applied():
    rest, w, v = R.run(V, R.starts(V, np.random.default_rng(100))[0], 85)
assert rest and (v > 0.05).sum() == 2 and R.cells.wrong == 0, (rest, w, v)

# Values from the belief on the sheets are exactly linear in what a ballot adds to the count. So under
# Approval the opposite of a voter (the utilities negated) casts the complementary ballot, at any poll:
# the sums of the two count vectors are the same for every pair (the notes' e is 0)
R = replies("Approval")
R.values = "sheets"
with R.count.method.applied():
    poll = np.array([0.3, 0.1, 0.1, 0.1, 0.2, 0.2])
    q, b = strategic.opposite(R, V, poll, 85, R.winner(poll))
    assert q["e"] == 0 and q["apart"] == 0, q
    H, mant, expo = R.on_sheets(poll, 85)
    again = R.on_sheets(poll, 85)[2]
    assert np.isfinite(expo).all() and np.abs(expo - again).max() < 1.0, (expo, again)   # the same twice, nearly
    assert (b == R.best(V, poll, 85)).mean() > 0.9

# The graded reading: nothing misread and nothing left where a pair is certified, something where it is not
R = replies("Plurality")
q = strategic.at_poll(R, U, cast(R, [np.eye(3)[L if u[L] > u[RU] else RU] for u in U]), L)
assert q["misread"][0] > 0.1 and q["misread"][1] > 0.2 and q["remainder"][1] > 0.5, q   # (0,1) certified, (0,2) and (1,2) not
R = replies("Minimax", "full")
q = strategic.at_poll(R, U, cast(R, [np.argsort(np.argsort(u)).astype(float) for u in U]), L)
assert max(q["misread"]) == 0 and max(q["remainder"]) < 1e-6, q

print("ok")
