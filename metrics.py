"""Per-election quantities and scenario-level axes.

Both axes are efficiencies with the same two reference points, as ratios of sums over elections:
    E = sum(X_method - X_rb) / sum(X_best - X_rb)
0 = random ballot (the winner is a random voter's favourite), 100% = the best candidate of each
election. Values above 100% cannot be reached; values below 0 are worse than random ballot.

VSE (voter satisfaction efficiency): X = total utility of the winner, U(c) = sum over voters of
u_v(c); best = the candidate with the highest total utility. The usual VSE puts the zero at a
random candidate; here it is the random ballot, which needs no assumption about who stands.
With candidates drawn like voters, the two differ only in scale.

WME (worst-margin efficiency), reported alongside (the majority axis until 2026-12-25): X = the winner's worst margin, its
smallest head-to-head margin against any other candidate, by sincere preferences, as a share of
voters (positive: the Condorcet winner, by that much; negative: a majority prefers some rival).
Best = the candidate with the best worst margin (the Minimax winner, by construction), so with
honest ballots Minimax reaches 100%, as Condorcet methods do on CE.

SLE (smooth lottery efficiency), the majority axis: X = the winner's margin against the smooth lottery, i.e.
by how much the voters prefer the winner to a lottery that gives most weight to the candidates who do well
against it (smooth_lottery: the smooth form of the maximal lottery). About 0 for a clear Condorcet winner,
negative for everyone the lottery beats, by the size of that majority. Best = the candidate who does best
against the lottery.

Condorcet efficiency (CE), reported alongside: among elections with a sincere Condorcet winner,
the average probability that the method elects it.
"""
import numpy as np
from ballots import BALLOTS
from outcomes import value

def worst_margins(u):
    """m[c]: candidate c's smallest pairwise margin against any other, as a share of voters."""
    M = margins(u)
    np.fill_diagonal(M, np.inf)
    return M.min(axis=1)


def margins(u):
    """M[a, b]: voters preferring a to b minus the reverse, as a share of voters."""
    gt = (u[:, :, None] > u[:, None, :]).sum(axis=0)
    return (gt - gt.T) / len(u)


SMOOTH_SCALE = 1.7      # the constant with which the logistic curve comes closest to the normal one


def smooth_lottery(M, voters):
    """The smooth form of the maximal lottery for margins M (M[a, b]: a's margin over b as a share of voters;
    C x C, or K x C x C for many at once): the lottery p with
        p[x] proportional to exp(sharpness * margin of x against p),   sharpness = 1.7 * sqrt(voters),
    the logit (quantal response) equilibrium of the majority game (McKelvey & Palfrey 1995). Sharpness 0 gives
    every candidate the same weight, infinite sharpness the maximal lottery. With two candidates, a leads b
    by m: p[a] = 1 / (1 + exp(-sharpness * m)), about the chance that a would lead again if as many voters
    were drawn anew from these (with replacement; their margin then varies by about 1 / sqrt(voters)). Other
    sharpnesses can be justified too (docs/analysis.md, SLE). p changes smoothly with the margins, where the maximal lottery jumps when a
    pair changes sides. voters: a number, or one per matrix.

    Solved for z = sharpness * M p by Newton's method, raising the sharpness step by step. The equation is
    z = sharpness * M softmax(z); its derivative, 1 - sharpness * M S with S symmetric and M antisymmetric,
    has only eigenvalues 1 + i*y, so it can always be inverted and there is exactly one solution."""
    M = np.asarray(M, float)
    one = M.ndim == 2
    if one:
        M = M[None]
    K, C, _ = M.shape
    full = np.broadcast_to(SMOOTH_SCALE * np.sqrt(np.asarray(voters, float)), (K,))

    def softmax(z):
        q = np.exp(z - z.max(axis=1, keepdims=True))
        return q / q.sum(axis=1, keepdims=True)

    def miss(z, s):                                  # how far z is from solving the equation
        return z - s[:, None] * np.einsum("kab,kb->ka", M, softmax(z))
    z = np.zeros((K, C))
    steps = max(1, int(np.ceil(np.log2(full.max()))))          # sharpness doubling up to its value
    for part in 0.5 ** np.arange(steps - 1, -1, -1.0):
        s = part * full
        F = miss(z, s)
        for _ in range(100):
            size = np.abs(F).max(axis=1)
            if (size < 1e-10 * np.maximum(1.0, s)).all():
                break
            p = softmax(z)
            S = p[:, :, None] * np.eye(C) - p[:, :, None] * p[:, None, :]
            step = np.linalg.solve(np.eye(C) - s[:, None, None] * (M @ S), F[:, :, None])[:, :, 0]
            t = np.ones(K)
            for _ in range(40):                      # halve the steps that do not bring z closer
                F_new = miss(z - t[:, None] * step, s)
                worse = np.linalg.norm(F_new, axis=1) > (1 - 0.1 * t) * np.linalg.norm(F, axis=1) + 1e-13 * s
                if not worse.any():
                    break
                t[worse] /= 2
            z, F = z - t[:, None] * step, F_new
        else:
            raise ValueError("the smooth lottery did not converge")
    p = softmax(z)
    return p[0] if one else p


def lottery_margins(u):
    """v[c]: candidate c's margin against the smooth lottery, as a share of voters (the measure of SLE)."""
    M = margins(u)
    return M @ smooth_lottery(M, len(u))


def electorate_stats(u):
    """Properties of the electorate itself (the same for all methods):
    cw_is_util  1 if the sincere Condorcet winner also has the highest total utility, 0 if not,
                empty if there is no Condorcet winner
    U_cw        total utility of the Condorcet winner (empty if none)
    fav_ratio   median over voters of u(favourite) / u(least liked): how steep preferences are (only
                for positive utilities, --utility exp; empty for linear)"""
    n, C = u.shape
    gt = (u[:, :, None] > u[:, None, :]).sum(axis=0)
    cw = np.flatnonzero((gt > gt.T).sum(axis=1) == C - 1)
    U = u.sum(axis=0)
    has = len(cw) == 1
    return {"cw_is_util": int(cw[0] == U.argmax()) if has else "",
            "U_cw": float(U[cw[0]]) if has else "",
            "fav_ratio": float(np.median(u.max(axis=1) / u.min(axis=1))) if u.min() > 0 else ""}


def maximal_lottery(M, tol=1e-9):
    """The maximal lottery for pairwise margins M (M[a, b]: voters preferring a to b minus the reverse):
    a lottery p over the candidates that no candidate beats in expectation (p @ M >= 0 in every column),
    the optimal mixed strategy of the symmetric zero-sum game M (Fishburn 1984). With a Condorcet
    winner it elects that candidate; in a cycle it mixes the candidates of the cycle. Found by support
    enumeration (smallest supports first): on the support S the lottery makes every candidate of S
    tie with it (M[S, S]^T p = 0, sum 1), and no candidate outside beats it. With an odd number of voters
    and strict preferences it is unique; with tied margins the first one found is used."""
    from itertools import combinations
    C = len(M)
    for k in range(1, C + 1):
        for S in combinations(range(C), k):
            S = list(S)
            A = np.vstack([M[np.ix_(S, S)].T, np.ones(k)])
            b = np.r_[np.zeros(k), 1.0]
            q, *_ = np.linalg.lstsq(A, b, rcond=None)
            if np.abs(A @ q - b).max() > 1e-7 or q.min() < -tol:
                continue
            p = np.zeros(C)
            p[S] = np.clip(q, 0, None)
            p /= p.sum()
            if (p @ M).min() >= -1e-7 * max(1.0, np.abs(M).max()):
                return p
    raise ValueError("no maximal lottery found")      # cannot happen: a symmetric zero-sum game has a solution


# Reference points of the VSE/SLE plane besides the random ballot, a random candidate and the maximal
# lottery (columns U_<key>, SL_<key>; since 2026-10-27): rules that see the positions, as benchmarks,
# not proposals
REF_POINTS = {"median": "nearest the median voter",
              "mean": "nearest the mean voter"}


def _geometric_median(X, steps=100, tol=1e-9):
    """The point with the smallest total distance to the rows of X (Weiszfeld, from the mean)."""
    x = X.mean(axis=0)
    for _ in range(steps):
        d = np.maximum(np.linalg.norm(X - x, axis=1), 1e-12)
        nx = (X / d[:, None]).sum(axis=0) / (1 / d).sum()
        if np.abs(nx - x).max() < tol:
            return nx
        x = nx
    return x


def reference_points(u, v, voters, cands, vw=None):
    """Per election, for each REF_POINTS key: the expected total utility (U_<key>) and margin against the
    smooth lottery (SL_<key>) of its winner lottery. u: utilities; v: lottery_margins(u); voters, cands:
    positions; vw: the voters' dimension weights (ks models; their mean scales the space, as in
    show_electorates), or None.
      median  the candidate nearest the voters' geometric median (the median voter, in several dimensions)
      mean    the candidate nearest the voters' mean (the utility winner under quadratic utility)"""
    U = u.sum(axis=0)
    w = vw.mean(axis=0) if vw is not None else np.ones(voters.shape[1])
    V, K = voters * w, cands * w

    def nearest(x):
        d = np.linalg.norm(K - x, axis=1)
        p = (d <= d.min() + 1e-12).astype(float)
        return p / p.sum()
    lots = {"median": nearest(_geometric_median(V)), "mean": nearest(V.mean(axis=0))}
    out = {}
    for k, p in lots.items():
        out[f"U_{k}"], out[f"SL_{k}"] = float(p @ U), float(p @ v)
    return out


# random juries (analyze.py, jury sizes): k voters drawn at random decide with their honest normalized
# ballots, ideally for each trade-off weight; the sizes, the weights and the draws per size
# (smaller than the electorate; the whole electorate is added as the largest jury); the weights lam spaced
# evenly in log(lam / (1 - lam)), with both ends
JURY_SIZES = [2, 3, 5, 9, 17, 33, 46, 65, 81, 129]
JURY_WEIGHTS = np.concatenate([[0.0], (lambda r: r / (1 + r))(np.logspace(-2, 2, 17)), [1.0]])
JURY_DRAWS = 24


def juries(u, v, rng, sizes=JURY_SIZES, weights=JURY_WEIGHTS, draws=JURY_DRAWS):
    """What random juries reach in one election. For each size k (at most the number of voters) and each
    weight lam, k voters drawn without replacement elect the candidate with the highest
    lam * (their mean normalized utility, each juror stretched between least and most liked, as ballots
    see it) + (1 - lam) * (its margin among the jurors against their smooth lottery); ties split evenly, at
    lam = 0 and 1 the other term breaks them. The winner is judged on the whole electorate: the expected
    total utility and margin against the smooth lottery (v: lottery_margins(u), of everyone) over the draws. The rule a whole electorate would follow is the frontier of
    normalized ballots (analyze.normalized_frontier, which scales the terms over all elections at once);
    a jury of one elects its favourite, the random ballot. Returns {k: (U (L), SL (L))}."""
    n, C = u.shape
    mn, mx = u.min(axis=1, keepdims=True), u.max(axis=1, keepdims=True)
    un = (u - mn) / np.where(mx - mn > 1e-12, mx - mn, 1)
    U = u.sum(axis=0)
    prefers = np.sign(u[:, :, None] - u[:, None, :])       # per voter: a over b 1, b over a -1
    lam = np.asarray(weights, float)[:, None]
    out = {}
    for k in [k for k in sizes if k < n] + [n]:
        T = draws if k < n else 1                          # the whole electorate: one draw
        J = np.stack([rng.choice(n, size=k, replace=False) for _ in range(T)])        # T x k
        nj = un[J].mean(axis=1)                            # T x C
        Mj = prefers[J].mean(axis=1)                       # T x C x C: the margins among the jurors
        sj = np.einsum("tab,tb->ta", Mj, smooth_lottery(Mj, k))
        x = lam * nj[:, None] + (1 - lam) * sj[:, None] + 1e-9 * (nj + sj)[:, None]   # T x L x C
        win = x >= x.max(axis=2, keepdims=True) - 1e-12
        p = (win / win.sum(axis=2, keepdims=True)).mean(axis=0)                       # L x C
        out[k] = (p @ U, p @ v)
    return out


def jury_text(J):
    """The column 'jury': per size k:U values,SL values (by weight), sizes separated by '|'."""
    return "|".join(f"{k}:" + ",".join(f"{x:.6g}" for x in U) + ";" + ",".join(f"{x:.6g}" for x in W)
                    for k, (U, W) in J.items())


def parse_jury(text):
    out = {}
    for part in filter(None, (text or "").split("|")):
        k, rest = part.split(":")
        a, b = rest.split(";")
        out[int(k)] = (np.array(a.split(","), float), np.array(b.split(","), float))
    return out


def span(u, v):
    """The trade-off span of an election: the candidates no other candidate beats on both the total of
    normalized utilities (each voter stretched between least and most liked, as ballots see them) and
    the margin against the smooth lottery (v: lottery_margins(u)), i.e. at least as good on both and better
    on one. A candidate best on both is the only one (nearly always the case where the Condorcet winner also
    has the highest normalized total); else the span runs from the best against the lottery to the best
    normalized total, with whatever lies undominated between them. Returns a bool mask."""
    mn, mx = u.min(axis=1, keepdims=True), u.max(axis=1, keepdims=True)
    Un = ((u - mn) / np.where(mx - mn > 1e-12, mx - mn, 1)).sum(axis=0)
    ge = (Un[:, None] >= Un[None, :] - 1e-12) & (v[:, None] >= v[None, :] - 1e-12)
    gt = (Un[:, None] > Un[None, :] + 1e-12) | (v[:, None] > v[None, :] + 1e-12)
    dominated = (ge & gt).any(axis=0)                 # column j: some row i at least as good and better
    return ~dominated


def election_row(u, P, m, v):
    """Quantities for one election: u utilities, P method's winner probabilities,
    m worst margins (worst_margins), v margins against the smooth lottery (lottery_margins); u, m and v are
    the same for all methods."""
    U = u.sum(axis=0)
    n, C = u.shape
    rb = np.bincount(u.argmax(axis=1), minlength=C) / n          # random ballot lottery
    gt = (u[:, :, None] > u[:, None, :]).sum(axis=0)
    beats = gt > gt.T
    cw = np.flatnonzero(beats.sum(axis=1) == C - 1)
    return {
        "U_method": float(value(P, U)),
        "U_best": float(U.max()),
        "U_rb": float(value(rb, U)),
        "U_rand": float(U.mean()),                                 # random candidate (classical VSE zero)
        "has_cw": int(len(cw) == 1),
        "p_cw": float(P[cw[0]]) if len(cw) == 1 else float("nan"),
        "WM": float(value(P, m)),
        "WM_best": float(m.max()),
        "WM_rb": float(value(rb, m)),
        "SL": float(value(P, v)),
        "SL_best": float(v.max()),
        "SL_rb": float(value(rb, v)),
        "p_span": float(P[span(u, v)].sum()),                     # chance of electing from the trade-off span
    }




def condorcet_winner(gt):
    """Index of the Condorcet winner for pairwise counts gt[a, b] (voters putting a above b), or None."""
    C = gt.shape[0]
    cw = np.flatnonzero((gt > gt.T).sum(axis=1) == C - 1)
    return int(cw[0]) if len(cw) == 1 else None


def ballot_condorcet(method, B, u, back, P):
    """Does the Condorcet winner as the cast ballots show it match the real one (sincere preferences)?
    This is what a study of real ballot data sees. Pairwise counts come from the ballots themselves
    (a voter counts for a over b if the ballot puts a higher; equal = no preference), only for ballots
    that record an order (rankings, scores, grades; not plurality, approval, veto or two-round marks,
    whose pairwise counts mostly reflect the marks). For the Inverse-* methods the ballot expresses
    reversed preferences, so it is read reversed. Ballot candidates (nomination: the field) are mapped
    back to the original candidates. P: the method's winner lottery on the original field.
    bcw: same (the real Condorcet winner), false (another candidate), none (no Condorcet winner in the
    ballots although there is a real one), spurious (one in the ballots, none in reality), neither;
    empty for other ballot types. p_bcw: probability that the method elects the ballots' Condorcet
    winner (empty without one): its Condorcet efficiency as ballot data would show it."""
    if not BALLOTS[method.ballot].ordered:              # ballots that record an order (ballots.py)
        return {"bcw": "", "p_bcw": ""}
    X = -B if method.inverse else B
    gt_b = (X[:, :, None] > X[:, None, :]).sum(axis=0)
    cb = condorcet_winner(gt_b)
    if cb is not None:
        onehot = np.zeros(B.shape[1])
        onehot[cb] = 1
        cb = int(np.argmax(back(onehot)))          # clones count as their original
    cr = condorcet_winner((u[:, :, None] > u[:, None, :]).sum(axis=0))
    if cr is not None:
        kind = "same" if cb == cr else ("none" if cb is None else "false")
    else:
        kind = "neither" if cb is None else "spurious"
    return {"bcw": kind, "p_bcw": float(P[cb]) if cb is not None else ""}


def ties(method, B, P):
    """Ties in one result (columns since 2026-10-26):
    split         1 if the winner is drawn by lot among several candidates of the original field (the
                  method's result is a lottery: a tie broken at random, equal margins locked in every
                  order, or a method that draws, as Condorcet-random-drop), else 0
    zero_margins  share of candidate pairs that the cast ballots leave tied (as many voters put a above
                  b as b above a; pairwise counts as in ballot_condorcet, on the field the voters face);
                  only for ballots that record an order, else empty"""
    split = int(np.max(P) < 1 - 1e-9)
    if not BALLOTS[method.ballot].ordered:
        return {"split": split, "zero_margins": ""}
    gt = (B[:, :, None] > B[:, None, :]).sum(axis=0)
    iu = np.triu_indices(B.shape[1], 1)
    return {"split": split, "zero_margins": float(np.mean(gt[iu] == gt.T[iu]))}


def efficiency(rows, base):
    num = sum(r["U_method"] - r[base] for r in rows)
    den = sum(r["U_best"] - r[base] for r in rows)
    return num / den


def summarize(rows):
    cw = [r["p_cw"] for r in rows if r["has_cw"]]
    return {
        "VSE": efficiency(rows, "U_rb"),
        "SLE": sum(r["SL"] - r["SL_rb"] for r in rows) / sum(r["SL_best"] - r["SL_rb"] for r in rows),
        "WME": sum(r["WM"] - r["WM_rb"] for r in rows) / sum(r["WM_best"] - r["WM_rb"] for r in rows),
        "CE": float(np.mean(cw)) if cw else float("nan"),
        "elections_with_cw": len(cw),
    }


# Smallest difference that counts on each front axis (fractions, as the values): sincerity differences
# below 1 point are ties. They are measured precisely (the same elections for every method), but at
# 99.7 against 99.9 no voter is noticeably more honest; VSE* and SLE* count any difference.
FRONT_TOLERANCE = {"VSE*": 0.0, "SLE*": 0.0, "sincerity": 0.01}


def pareto(points, tol=0.0):
    """Indices of non-dominated points (all axes: higher is better). tol: per axis (or one number), the
    smallest difference that counts; smaller ones are ties."""
    pts = np.asarray(points)
    tol = np.broadcast_to(np.asarray(tol, float), pts.shape[1:])
    keep = []
    for i, p in enumerate(pts):
        dominated = any(np.all(q >= p - tol) and np.any(q > p + tol) for j, q in enumerate(pts) if j != i)
        if not dominated:
            keep.append(i)
    return keep


def convex_hull(points):
    """Convex hull of 2-D points (monotone chain): the corner indices, counter-clockwise; all points
    if fewer than three, or if they lie on a line (then its two ends)."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return list(range(len(P)))
    order = sorted(range(len(P)), key=lambda i: (P[i, 0], P[i, 1]))

    def cross(o, a, b):
        return (P[a, 0] - P[o, 0]) * (P[b, 1] - P[o, 1]) - (P[a, 1] - P[o, 1]) * (P[b, 0] - P[o, 0])
    lower, upper = [], []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
            lower.pop()
        lower.append(i)
    for i in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
            upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]


def hull_area(points, corners):
    """Area of the polygon through the corners (shoelace), in the points' units."""
    if len(corners) < 3:
        return 0.0
    P = np.asarray(points, float)[corners]
    x, y = P[:, 0], P[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)

