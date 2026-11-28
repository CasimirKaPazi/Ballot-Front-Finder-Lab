"""Criteria that are conditions on a boundary between two winners: a change of ballots of some kind must
never carry the profile across it the wrong way. The normal of a boundary says for every ballot, and
every change of one ballot, which way it moves the outcome there, so one boundary tests a criterion
against all ballots at once. tools/information.py gives the readings."""
import numpy as np

from . import formats
from .count import DELTA

CRITERIA = (("monotone", "mono"), ("participation", "part"), ("later_no_harm", "LNHarm"),
            ("later_no_help", "LNHelp"), ("consistent", "cons"))


def flips(count, wall, start, add, drop=None):
    """A witness in whole numbers: from the profile at the wall, rounded to whole voters, is there a
    profile where `start` wins alone and one more voter casting ballot `add` (instead of ballot
    `drop`, if given) ends that, for a tie with the other winner of the wall or for their win? Returns the number of voters of that
    profile, or 0. The change is applied (or taken back) voter by voter until the wall is met."""
    other = wall.b if start == wall.a else wall.a
    N = np.rint(100 * wall.weights)                       # (a hundredfold: enough of every ballot)
    S, change = N @ count.F, count.F[add] - (0 if drop is None else count.F[drop])
    at = lambda t: count.outcome(S + t * change)           # noqa: E731
    for reach in (4, 32, 256, 2048):                      # the wall is near: look near first
        lo = -int(min(N[add], reach))                     # taking the change back needs such ballots
        hi = int(reach if drop is None else min(N[drop], reach))
        if lo < hi and at(lo)[start] == 1 and at(hi)[other] == 1:
            break
    else:
        return 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if at(mid)[start] == 1:
            lo = mid
        else:
            hi = mid
    return int(N.sum() + (lo if drop is None else 0))     # at lo `start` wins alone, at lo + 1 no longer

def at_walls(count):
    """Criteria as conditions on every boundary between two winners: a change of the right kind must
    not carry the profile across it the wrong way. Per criterion True (no violation at the
    boundaries looked at), a witness (a violation, confirmed in whole numbers: a profile of so many
    voters in which one voter's change does it), or None (the criterion is not defined for the format).
        monotone        raising the winner on a ballot makes them lose
        participation   adding a ballot elects one it ranks below the winner without it
        later_no_harm   adding a later preference makes one ranked before lose
        later_no_help   adding a later preference makes one ranked before win"""
    P = formats.preferences(count.method.ballot, count.X)
    out = {"monotone": None if _raises(count, 0) is None else True, "participation": True,
           "later_no_harm": None if _laters(count) is None else True,
           "later_no_help": None if _laters(count) is None else True}
    for wall in count.walls:
        g = count.coords @ wall.normal                     # per ballot: towards wall.b (+) or wall.a (-)
        tol = 1e-4 * np.abs(g).max()
        sides = ((wall.a, 1.0), (wall.b, -1.0))           # (the winner, the sign that makes them lose)
        if out["participation"] is True:
            for win, sign in sides:
                lose = wall.b if win == wall.a else wall.a
                bad = np.flatnonzero((sign * g > tol) & (P[:, win] > P[:, lose]))
                for i in bad[np.argsort(-np.abs(g[bad]))][:3]:
                    n = flips(count, wall, win, i)
                    if n:
                        out["participation"] = dict(winner=win, then=lose, ballot=count.X[i], voters=n)
                        break
        if out["monotone"] is True:
            for win, sign in sides:
                I, J = _raises(count, win)
                d = sign * (g[J] - g[I])
                for k in np.argsort(-d)[:3]:
                    n = flips(count, wall, win, J[k], I[k]) if d[k] > tol else 0
                    if n:
                        out["monotone"] = dict(winner=win, then=wall.b if win == wall.a else wall.a,
                                               ballot=count.X[I[k]], changed=count.X[J[k]], voters=n)
                        break
        if out["later_no_harm"] is True or out["later_no_help"] is True:
            I, J, ranked = _laters(count)
            d = g[J] - g[I]
            for win, sign in sides:
                lose = wall.b if win == wall.a else wall.a
                for name, cand, start in (("later_no_harm", win, win), ("later_no_help", lose, win)):
                    if out[name] is not True:
                        continue
                    # harm: one ranked before was winning and loses; help: one ranked before wins
                    ok = np.flatnonzero((sign * d > tol) & ranked[:, cand])
                    for k in ok[np.argsort(-np.abs(d[ok]))][:3]:
                        n = flips(count, wall, start, J[k], I[k])
                        if n:
                            out[name] = dict(winner=win, then=lose, ballot=count.X[I[k]], changed=count.X[J[k]],
                                             voters=n)
                            break
    return out

def consistent(count, rng, pairs=6000):
    """Reinforcement: two profiles with the same winner, joined in any proportion, keep that winner
    (each winner's region is convex). Tried on random profiles and on the profiles at the
    boundaries found, where a region that is not convex shows first. True if no violation in
    `pairs` pairs, else a witness."""
    S = [count.profile(rng) @ count.F for _ in range(300)]
    for wall in count.walls:
        S += [wall.base, wall.base + 2 * DELTA * wall.w]
    by = {}
    for i, x in enumerate(S):
        o = count.outcome(x)
        if max(o) == 1:
            by.setdefault(int(np.argmax(o)), []).append(i)
    groups = [(c, v) for c, v in by.items() if len(v) > 1]
    if not groups:
        return True
    for _ in range(pairs):
        c, v = groups[rng.integers(len(groups))]
        i, j = rng.choice(v, 2, replace=False)
        o = count.outcome(S[i] + rng.uniform(0.05, 0.95) * (S[j] - S[i]))
        if o[c] == 0:
            return dict(winner=c, then=int(np.argmax(o)))
    return True


def _raises(count, c):
    """formats.raises for the count's ballots, kept."""
    key = ("raise", c)
    if key not in count.cache:
        count.cache[key] = formats.raises(count.method.ballot, count.X, c)
    return count.cache[key]


def _laters(count):
    """formats.laters for the count's ballots, kept."""
    if "later" not in count.cache:
        count.cache["later"] = formats.laters(count.method.ballot, count.X)
    return count.cache["later"]
