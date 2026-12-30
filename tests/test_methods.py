"""Hand-built checks. Run: python tests/test_methods.py"""
import os
import sys

import numpy as np

_LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_LAB, os.path.join(_LAB, "tools")]   # the lab's modules, and its tools (show_electorates)
from methods import METHODS
from metrics import election_row, worst_margins, lottery_margins
import methods as _methods_mod
_methods_mod.APPROVAL_DEFAULT = 0.0   # the hand-built checks below use the threshold at the voter's mean (draw 0)
_methods_mod.CAND_LINE = True         # hand-built profiles have no positions: candidates on a line (Asset, delegation)


def profile(groups):
    return np.array([u for n, u in groups for _ in range(n)], dtype=float)


def check(name, got, want):
    ok = np.allclose(got, want, atol=1e-9)
    print(f"{'ok ' if ok else 'FAIL'} {name}: {np.round(got, 3)}")
    assert ok


# 4 R>G>B>K, 3 B>G>R>K, 2 G>R>B>K: G is the Condorcet winner, R has most first choices
u = profile([(4, [0.50, 0.30, 0.15, 0.05]), (3, [0.15, 0.30, 0.50, 0.05]), (2, [0.30, 0.50, 0.15, 0.05])])
check("Plurality", METHODS["Plurality"].honest(u), [1, 0, 0, 0])
check("IRV (K out, G out, R wins)", METHODS["IRV"].honest(u), [1, 0, 0, 0])
check("Copeland", METHODS["Copeland"].honest(u), [0, 1, 0, 0])
check("BTR-score", METHODS["BTR-score"].honest(u), [0, 1, 0, 0])
check("MARS", METHODS["MARS"].honest(u), [0, 1, 0, 0])
check("ARA (3-5)", METHODS["ARA"].honest(u), [0, 1, 0, 0])
# BTR-score and BTR-Borda: a pairwise tie goes to the candidate higher in the order of totals (as Smith//Score decides by
# score among tied Smith members). A and B tie pairwise, both beat C; totals A 10 > B 8 > C 3: C-B, then
# B-A tied, A climbs out on top (before 2026-10-26 the tie was split evenly: [0.5, 0.5, 0])
_s = {"sum": np.array([10.0, 8.0, 3.0]), "gt": np.array([[0, 4, 6], [4, 0, 6], [1, 1, 0]])}
check("BTR (score and Borda), pairwise tie to the higher total", _methods_mod.d_btr(_s), [1, 0, 0])
check("Smith//Score, same profile", _methods_mod.d_smith_score(_s), [1, 0, 0])

# New methods on the same 4-3-2 profile
check("Random pair runoff", METHODS["Random pair runoff"].honest(u), [36 / 72, 30 / 72, 6 / 72, 0])
check("TTR (R vs B)", METHODS["TTR"].honest(u), [1, 0, 0, 0])
check("Approval runoff (G vs R)", METHODS["Approval runoff"].honest(u), [0, 1, 0, 0])
check("BTR-Borda", METHODS["BTR-Borda"].honest(u), [0, 1, 0, 0])
check("Minimax", METHODS["Minimax"].honest(u), [0, 1, 0, 0])
check("Baldwin (K out, B out, G beats R)", METHODS["Baldwin"].honest(u), [0, 1, 0, 0])
check("MJ (R and G median 3, R wins on removal)", METHODS["MJ"].honest(u), [1, 0, 0, 0])
# grade counts with a common total, and MJ's comparison, vectorized on 2026-10-26: the same as the loops before
def _ct_loop(g):
    g = np.clip(np.asarray(g, float), 0, None)
    if np.allclose(g, np.rint(g)) and len(set(np.rint(g).sum(axis=1))) == 1:
        return np.rint(g).astype(int)
    N = max(1, int(round(g.sum(axis=1).mean())))
    out = np.zeros(g.shape, int)
    for c, row in enumerate(g):
        x = row * N / row.sum() if row.sum() > 0 else np.full(len(row), N / len(row))
        f = np.floor(x).astype(int)
        f[np.argsort(-(x - f), kind="stable")[:N - f.sum()]] += 1
        out[c] = f
    return out
def _mj_loop(h):
    order = _methods_mod.mj_order(int(h[0].sum()))
    seqs = [tuple(np.repeat(np.arange(h.shape[1]), h[c])[order]) for c in range(len(h))]
    top = np.array([q == max(seqs) for q in seqs], dtype=float)
    return top / top.sum()
_rg = np.random.default_rng(3)
for _t in range(300):
    _g = _rg.integers(0, 6, (4, 6)).astype(float)
    if _t % 3:                                               # poll estimates: fractional, some negative or zero rows
        _g = _g * _rg.random() * 3 + _rg.normal(0, 0.4, _g.shape)
        _g[_rg.integers(4)] *= _t % 2
    assert np.array_equal(_methods_mod._common_total(_g), _ct_loop(_g)), _g
    _h = _ct_loop(_g)
    assert np.array_equal(_methods_mod.d_mj({"grades": _h}), _mj_loop(_h)), _h
# MAV: grades R 5,5,5,5,1,1,1,3,3; G 3x4, 3x3, 5x2. First majority at grade 3 (R 6, G 9 of 9);
# of those, the most votes at grade 4 or more: R 4, G 2 (Bucklin would elect G, the larger majority)
check("MAV (majorities at grade 3: R has more votes above)", METHODS["MAV"].honest(u), [1, 0, 0, 0])
check("MAV (a majority at the top grade: the largest wins)",
      METHODS["MAV"].honest(profile([(3, [1.0, 0.0, 0.5]), (2, [0.0, 1.0, 0.5])])), [1, 0, 0])
check("ARA-Top", METHODS["ARA-Top"].honest(u), [1, 0, 0, 0])

# More methods on the same 4-3-2 profile (G is the Condorcet winner)
check("Anti-plurality (everyone vetoes K: R, G, B tie)", METHODS["Anti-plurality"].honest(u), [1 / 3, 1 / 3, 1 / 3, 0])
check("Condorcet-random-drop", METHODS["Condorcet-random-drop"].honest(u), [0, 1, 0, 0])
check("SICT", METHODS["SICT"].honest(u), [0, 1, 0, 0])
check("MDDA (R and B dominated by G)", METHODS["MDDA"].honest(u), [0, 1, 0, 0])
check("BTR-IRV (K out vs G, B out vs G, G beats R)", METHODS["BTR-IRV"].honest(u), [0, 1, 0, 0])
check("Benham (Condorcet winner at once)", METHODS["Benham"].honest(u), [0, 1, 0, 0])


# More methods on the same 4-3-2 profile
check("Ranked pairs", METHODS["Ranked pairs"].honest(u), [0, 1, 0, 0])
check("Schulze", METHODS["Schulze"].honest(u), [0, 1, 0, 0])
check("Approval cond. runoff (G approved by all 9)", METHODS["Approval cond. runoff"].honest(u), [0, 1, 0, 0])
check("TRASH (runner-ups; B vs R/G/B: B always wins)", METHODS["TRASH"].honest(u), [0, 0, 1, 0])
check("Score+ (only K eliminated, G wins after renormalising)", METHODS["Score+"].honest(u), [0, 1, 0, 0])
p = METHODS["Reciprocal score"].honest(u)   # printed for inspection (no hand-computed expectation)
print("Reciprocal score on 4-3-2:", np.round(p, 3)); assert abs(p.sum() - 1) < 1e-9

# On the 4-3-2 profile: G is the Condorcet winner; R has most first choices and the best Dowdall
# score (6 against 5.5); in the supplementary vote the G voters' second choice R beats B 6:3. With three
# grades (good/OK/bad) G has most approvals (MCA) and, in 3-2-1, the fewest 'bad' ratings, then beats R 5:4.
for m, want in [("Black", [0, 1, 0, 0]), ("Copeland//Margins-ER", [0, 1, 0, 0]), ("Nanson", [0, 1, 0, 0]),
                ("321", [0, 1, 0, 0]), ("ER-IRV", [1, 0, 0, 0]), ("Dowdall", [1, 0, 0, 0]),
                ("Smith//Score", [0, 1, 0, 0]), ("Supplementary vote", [1, 0, 0, 0]), ("MCA", [0, 1, 0, 0]),
                ("MMPO", [0, 1, 0, 0]), ("MMWV", [0, 1, 0, 0])]:
    check(m, METHODS[m].honest(u), want)

# MMPOWV on the 4-3-2 profile: G has no defeat and largest opposition 4 of 9: 1 x 5/9; R is beaten 5:4:
# 4/9 x 4/9 -> G.
check("MMPOWV", METHODS["MMPOWV"].honest(u), [0, 1, 0, 0])
# With an equal ranking: 2 voters A > B > C, 2 voters B > A = C, 1 voter C > A > B. A beats B 3:2 and C 2:1
# (two voters tie A = C), B beats C 4:1. MMPOWV: A has no defeat, largest opposition 2 (B over A) -> 1 x 3/5;
# B: defeat 3, opposition 3 -> 2/5 x 2/5; C: defeat 4, opposition 4 -> 1/5 x 1/5. A wins.
mw = np.array([[2, 1, 0]] * 2 + [[1, 2, 1]] * 2 + [[1, 0, 2]], dtype=float)
check("MMPOWV with equal rankings", METHODS["MMPOWV"].tally(mw), [1, 0, 0])

# ER-IRV with an equal ranking: 3 voters rank A = B first, 2 voters C > B > A. First votes A 3, B 3, C 2;
# C is out, its voters go to B: B wins 5:3.
er = np.array([[2, 2, 0]] * 3 + [[0, 1, 2]] * 2, dtype=float)
check("ER-IRV with equal top ranks", METHODS["ER-IRV"].tally(er), [0, 1, 0])

# Copeland//Margins on the cycle R>G>B>K (4), G>B>K>R (3), B>R>K>G (2): R, G, B each win 2 pairs; margins among
# them R +3 -1 = 2, G -3 +5 = 2, B -5 +1 = -4, so R and G remain; against all candidates K adds R +3, G +5: G.
cy4 = profile([(4, [0.5, 0.3, 0.15, 0.05]), (3, [0.05, 0.5, 0.3, 0.15]), (2, [0.3, 0.05, 0.5, 0.15])])
check("Copeland//Margins tiebreak on a cycle", METHODS["Copeland//Margins-ER"].honest(cy4), [0, 1, 0, 0])

# Exact three-way tie: each method shares probability equally among R, G, B
t = profile([(3, [0.55, 0.17, 0.15, 0.13]), (3, [0.15, 0.55, 0.17, 0.13]), (3, [0.17, 0.15, 0.55, 0.13])])
for m in ["Plurality", "IRV", "Copeland", "Score", "STAR", "BTR-score", "MARS", "ARA", "ARA-Top", "MJ",
          "TTR", "Approval runoff", "BTR-Borda", "Minimax", "Baldwin", "Borda",
          "Anti-plurality", "SICT", "MDDA", "BTR-IRV", "Benham",
          "Ranked pairs", "Schulze", "Approval cond. runoff", "Reciprocal score", "Score+",
          "Black", "Copeland//Margins-ER", "Nanson", "321", "ER-IRV", "Dowdall", "Smith//Score", "Supplementary vote",
          "MCA", "MMPO", "MMWV", "MMPOWV"]:
    check(f"{m} three-way tie", METHODS[m].honest(t), [1 / 3, 1 / 3, 1 / 3, 0])

# Reference points: on the 4-3-2 profile the random ballot elects R, B, G with 4/9, 3/9, 2/9.
# Worst margins (share of 9): R -1/9 (loses to G 4:5), G +1/9 (beats R 5:4 and B 6:3), B -3/9, K -1.
r = election_row(u, np.array([0, 1, 0, 0.0]), worst_margins(u), lottery_margins(u))
check("random-ballot utility", np.array([r["U_rb"]]), [(4 * u[:, 0].sum() + 2 * u[:, 1].sum() + 3 * u[:, 2].sum()) / 9])
check("WM of G, best WM, random-ballot WM", np.array([r["WM"], r["WM_best"], r["WM_rb"]]),
      [1 / 9, 1 / 9, (4 * -1 / 9 + 2 * 1 / 9 + 3 * -3 / 9) / 9])

for m, fn in METHODS.items():
    p = fn.honest(u)
    assert abs(p.sum() - 1) < 1e-9, m
print("all probabilities sum to 1")

# Condorcet-random-drop on a cycle: R>G>B, G>B>R, B>R>G (3 each), K last for all.
# Dropping voters resolves the cycle; the result should be close to symmetric and never K.
cyc = profile([(3, [0.5, 0.3, 0.15, 0.05]), (3, [0.05, 0.5, 0.3, 0.15]), (3, [0.3, 0.05, 0.5, 0.15])])
p = METHODS["Condorcet-random-drop"].honest(cyc)
print("Condorcet-random-drop on a cycle:", np.round(p, 3))
assert abs(p.sum() - 1) < 1e-9 and p[3] == 0 and p[:3].min() > 0.15

# SICT: equal-first ranking by a compromising faction keeps the compromise unbeaten
w = np.array([[3, 3, 1, 0]] * 4 + [[1, 2, 3, 0]] * 3 + [[2, 3, 1, 0]] * 2, dtype=float)   # 4 voters rank R=G top
check("SICT with R and G ranked equal first by 4 voters (G stays the winner)", METHODS["SICT"].tally(w), [0, 1, 0, 0])

from methods import select
assert select(["star", "SICT"]) == ["SICT", "STAR"]            # in the order of METHODS
assert "Plurality" not in select(None, ["plurality"]) and len(select()) == len(METHODS)
from methods import GROUPS
assert all(m in METHODS for ms in GROUPS.values() for m in ms)
assert "Schulze" in select(["Condorcet", "STAR"]) and "Benham" in select(["condorcet-based"]) and "STAR" in select(["condorcet", "star"])
assert "TRASH" not in select(None, ["references"]) and "IRV" in select(["plurality-based"])
print("method selection ok")

# Ranked pairs and Schulze on a cycle: R>G>B (4), G>B>R (3), B>R>G (2). Margins R-G 3, G-B 5, B-R 1.
# Ranked pairs locks G>B, then R>G, skips B>R: R wins. Schulze agrees here.
cy = profile([(4, [0.5, 0.3, 0.15, 0.05]), (3, [0.05, 0.5, 0.3, 0.15]), (2, [0.3, 0.05, 0.5, 0.15])])
check("Ranked pairs on a cycle", METHODS["Ranked pairs"].honest(cy), [1, 0, 0, 0])
check("Schulze on a cycle", METHODS["Schulze"].honest(cy), [1, 0, 0, 0])

# Score+ protects a shared compromise: two factions rate each other high; a strong outsider only
# narrowly ahead in total is not a robust winner over the faction that shares support with it.
sp = np.array([[5, 4, 0, 0]] * 4 + [[4, 5, 0, 0]] * 3 + [[0, 0, 5, 0]] * 2, dtype=float)
print("Score+ chicken example:", np.round(METHODS["Score+"].tally(sp), 3))

# Feature sums give the same winners as the ballots they come from, also when built incrementally
for name, m in METHODS.items():
    if m.full is None:
        B = m.sincere(u)
        F = m.features(B)
        S = F.sum(axis=0)
        B2 = B.copy(); B2[:3] = B[-1]
        S2 = S + (m.features(B2[:3]) - F[:3]).sum(axis=0)
        assert np.allclose(m.decide_many(S2[None], B.shape[1])[0], m.tally(B2)), name
print("incremental feature sums ok")

# Counting many polls at once (many.py) gives what the methods' own decisions give, row by row: polls as
# voters imagine them (random weights on the ballots), and small whole counts, which are full of ties
import many as _many
_rm = np.random.default_rng(77)
_checked = 0
for name, m in METHODS.items():
    view = m.poll_view()
    if view.decide not in _many.ROWS:
        continue
    for voters, cands in ((25, 5), (9, 3), (12, 2)):
        _Um = _rm.random((voters, cands))
        _Fm = view.features(m.sincere(_Um))
        _weights = np.concatenate([_rm.dirichlet(np.ones(voters), 40) * voters,
                                   _rm.multinomial(voters, np.ones(voters) / voters, 40)])
        _Sm = _weights @ _Fm
        _one_by_one = np.array([view.decide_many(row[None], cands)[0] for row in _Sm])
        assert np.allclose(view.decide_many(_Sm, cands), _one_by_one, atol=1e-9), (name, voters, cands)
    _checked += 1
print("many polls at once ok:", _checked, "methods")

# Winner's worst margin: a 70:29 Condorcet winner has +41 points, the loser -41;
# in a 2:1 cycle every candidate's worst margin is -33 points
from metrics import worst_margins
clear = profile([(70, [0.9, 0.5, 0.1]), (29, [0.1, 0.5, 0.9])])
check("worst margins, clear winner", worst_margins(clear), [41 / 99, -41 / 99, -41 / 99])
cyc3 = profile([(33, [0.9, 0.5, 0.1]), (33, [0.1, 0.9, 0.5]), (33, [0.5, 0.1, 0.9])])
check("worst margins, 2:1 cycle", worst_margins(cyc3), [-1 / 3, -1 / 3, -1 / 3])

# Score range (set_max_score): sincere scores stretch to 0..max; ARA approves above the middle;
# feature sums stay exact; learning runs. Restored to the default afterwards.
import methods as _m
from strategy.groups import mutate
for S in (10, 100):
    _m.set_max_score(S)
    B = METHODS["Score"].sincere(u)
    assert B.min() == 0 and B.max() == S and np.all(B == np.rint(B)), S
    up = _m.FEATURES["upper"][0](np.array([[S / 2, S / 2 + 1, S]]))
    assert up.tolist() == [[False, True, True]], S
    for name, m in METHODS.items():
        if m.ballot == "score" and m.full is None:
            Bs = m.sincere(u); F = m.features(Bs); B2 = Bs.copy(); B2[:3] = Bs[-1]
            S2 = F.sum(axis=0) + (m.features(B2[:3]) - F[:3]).sum(axis=0)
            assert np.allclose(m.decide_many(S2[None], Bs.shape[1])[0], m.tally(B2)), (name, S)
            assert abs(m.tally(Bs).sum() - 1) < 1e-9, (name, S)
    r = np.random.default_rng(5)
    vals = {mutate(np.full(4, S // 2 + 1.0), "score", r)[0] for _ in range(4000)}
    assert vals <= set(range(S + 1)) and {0, S} <= vals, S
_m.set_max_score(5)
check("Score+ chicken example, default range again", METHODS["Score+"].tally(sp), [1, 0, 0, 0])
print("score range 0..10 and 0..100 ok")

# Strategic nomination (nomination.py)
from nomination import nominate, clone_setup, utilities, to_original, moves, Field
from scenario import Scenario, electorate_positions


def spatial(vpos, cpos, width=1.5, seed=0):
    vp, cp = np.array(vpos, float)[:, None], np.array(cpos, float)[:, None]
    u = np.exp(-np.abs(vp - cp.T) / width)
    return (u, *clone_setup(vp, cp, width, np.random.default_rng(seed)))


# Vote splitting: A (0.0) and B (0.1) share the left, C (1.0) has the right. Plurality elects C;
# B (or A) withdraws, and the other one of the two wins.
u, uc, cu = spatial([-0.1, -0.05, 0.0, 0.08, 0.12, 0.2, 0.9, 1.0, 1.0, 1.1], [0.0, 0.1, 1.0])
P0 = METHODS["Plurality"].honest(u)
f, st = nominate(METHODS["Plurality"], u, uc, cu, np.random.default_rng(1), exits=1)
P1 = to_original(METHODS["Plurality"].honest(utilities(f.entries(), u, uc)), f.entries(), 3)
check("Plurality before nomination", P0, [0, 0, 1])
assert P1[2] == 0 and st["nom_exits"] == 1 and st["nom_settled"] == 1, (P1, st)
print("nomination: vote splitting resolved by an exit", np.round(P1, 3))

# A clone is ranked next to its original by every voter
u, uc, cu = spatial(np.linspace(-1, 2, 21), [0.0, 0.5, 1.0])
g = Field(3); g.clones[1] = 0
uf = utilities(g.entries(), u, uc)
assert np.all(np.abs(np.argsort(-uf, axis=1).argsort(axis=1)[:, 1] - np.argsort(-uf, axis=1).argsort(axis=1)[:, 3]) == 1)
print("nomination: clones ranked next to their originals ok")

# Settled fields are equilibria: no candidate has a strictly improving move
sc = Scenario(n_voters=31, n_cands=5)
for name in ["Plurality", "Borda", "IRV", "Minimax", "Score"]:
    m = METHODS[name]
    for e in range(4):
        u, vp, cp = electorate_positions(sc, np.random.default_rng([7, e]))
        uc, cu = clone_setup(vp, cp, sc.width, np.random.default_rng([7, e, 1]))
        f, st = nominate(m, u, uc, cu, np.random.default_rng(e), exits=1, clones=2)
        if not st["nom_settled"]:
            continue
        def val(i, g):
            ents = g.entries(); P = m.honest(utilities(ents, u, uc))
            return to_original(P, ents, 5) @ cu[i]
        for i in range(5):
            assert all(val(i, g) <= val(i, f) + 1e-12 for g in moves(f, i, 1, 2)), (name, e, i)
        assert f.inn.sum() >= 2 and len(f.clones) <= 2
print("nomination: settled fields are equilibria ok")


# Poll rounds work on fields of 2 candidates (strategic exits can leave only two)
from strategy import respond as _respond2
for name, m in METHODS.items():
    _respond2(m, np.random.default_rng(1).random((15, 2)), np.random.default_rng(2), rounds=2, samples=2, search=2)
print("poll rounds on 2 candidates ok")

# Poll rounds (strategy.respond)
from strategy import respond, default_poll_size
assert (default_poll_size(100), default_poll_size(99), default_poll_size(200)) == (51, 49, 101)
P_ = METHODS["Plurality"]
# 4 voters A>C>B, 3 voters B>A>C, 5 voters C>A>B: C wins honestly. With an exact poll (poll size = all
# voters), only B's voters can do better: they compromise on A, and A wins. A's voters gain nothing
# by moving (B is their last choice), C's voters are winning.
u = profile([(4, [0.6, 0.0, 0.3, 0.0]), (3, [0.4, 0.6, 0.0, 0.0]), (5, [0.3, 0.0, 0.6, 0.0])])
u = u[:, :3] + 0.01                                     # three candidates
B, st, _ = respond(P_, u, np.random.default_rng(0), rounds=1, samples=3, poll_size=len(u), search=20)
check("Plurality after one poll round (B's voters compromise)", P_.tally(B), [1, 0, 0])
B0, st0, s0 = respond(P_, u, np.random.default_rng(0), rounds=0)
assert np.array_equal(B0, P_.sincere(u)) and st0 and s0 == 1.0
mask = np.zeros(len(u), bool); mask[:4] = True          # only A's voters strategic: nothing changes
B, st, _ = respond(P_, u, np.random.default_rng(0), rounds=2, samples=3, poll_size=len(u), search=20, strategic=mask)
assert np.array_equal(B, P_.sincere(u)) and st
print("poll rounds ok")

# Leader rule emerges (poll rounds): A leads B clearly; voters who approve both drop the leader they
# like less, on both sides, although the gap is large; nobody approves both front-runners any more.
Ap = METHODS["Approval"]
u = profile([(10, [0.9, 0.7, 0.0]), (6, [0.7, 0.9, 0.0]), (4, [0.9, 0.0, 0.2]), (3, [0.0, 0.2, 0.9])]) + 0.01
Bs = Ap.sincere(u)
assert list(Bs.sum(axis=0)) == [20, 16, 3], Bs.sum(axis=0)
B, _, _ = respond(Ap, u, np.random.default_rng(1), rounds=1, samples=30, poll_size=0, search=30)
assert (B[:10, 1] == 0).all() and (B[10:16, 0] == 0).all(), B[:16]
print("leader rule on both sides ok")

# Aggressive vs kind strategic voters (poll rounds): A leads by far under Borda; burying A cannot
# change the result. Aggressive voters do it anyway (it cannot hurt), kind ones stay sincere.
Bo = METHODS["Borda"]
u = profile([(30, [0.9, 0.5, 0.1]), (4, [0.5, 0.9, 0.1]), (3, [0.1, 0.5, 0.9])]) + 0.01
for aggr, expect_buried in ((True, True), (False, False)):
    B, _, _ = respond(Bo, u, np.random.default_rng(2), rounds=1, aggressive=np.full(len(u), aggr))
    buried = bool((B[30:34, 0] < B[30:34, 2]).all())       # B's voters put A below C
    assert buried == expect_buried, (aggr, B[30:34])
    assert Bo.tally(B)[0] == 1
print("aggressive vs kind ok")

# Poll rounds on 2 candidates (strategic exits can leave only two): every ballot type runs
u2 = r.random((21, 2))
for name, m in METHODS.items():
    B, _, _ = respond(m, u2, np.random.default_rng(1), rounds=2)
    assert abs(m.tally(B).sum() - 1) < 1e-9, name
print("poll rounds on 2 candidates ok")

# Several round counts from one run (report=...) equal separate runs with the same random stream
ur = r.random((31, 4))
for name in ["Approval", "IRV", "Borda", "STAR", "TTR"]:
    m = METHODS[name]
    rep = respond(m, ur, np.random.default_rng(4), report=[1, 2, 3])
    for k, (B, st, sn) in zip([1, 2, 3], rep):
        B1, st1, sn1 = respond(m, ur, np.random.default_rng(4), rounds=k)
        assert np.array_equal(B, B1) and st == st1 and abs(sn - sn1) < 1e-12, (name, k)
print("reused rounds = separate runs ok")

u = profile([(6, [0.9, 0.3, 0.1]), (5, [0.3, 0.9, 0.1])]) + 0.01
B, st, _ = respond(METHODS["Plurality"], u, np.random.default_rng(0), rounds=1)
assert np.array_equal(B, METHODS["Plurality"].sincere(u)) and st
print("settled ok")

# Adaptive voters (per round, by their stake in the leading race): personal thresholds above 1 never
# act (= only the always-strategic voters), below 0 always act once there is a runner-up (= all of them
# strategic); thresholds in between give a share between; a voter indifferent between the leaders never acts
_ua = np.random.default_rng(12).random((41, 4))
_d = np.random.default_rng(13).random(41)
_s, _band = _d < 0.2, (_d >= 0.2) & (_d < 0.8)
for name in ["Approval", "Score", "IRV", "Minimax"]:
    m = METHODS[name]
    run_ = lambda strat, q=None, act=None: respond(m, _ua, np.random.default_rng(5), report=[1, 2, 3],
                                                   strategic=strat, adaptive=q, activated=act)
    _act = {}
    for (B, *_), (B0, *_) in zip(run_(_s, np.where(_band, 1.01, np.nan), _act), run_(_s)):
        assert np.array_equal(B, B0), name
    assert all(v == 0 for v in _act.values()), (name, _act)
    _act = {}
    for (B, *_), (B1, *_) in zip(run_(_s, np.where(_band, -0.01, np.nan), _act), run_(_s | _band)):
        assert np.array_equal(B, B1), name
    assert _act[0] == 0 and all(_act[k] == 1 for k in (1, 2, 3)), (name, _act)
    _act = {}
    run_(_s, np.where(_band, (_d - 0.2) / 0.6, np.nan), _act)
    assert all(0 < _act[k] < 1 for k in (1, 2, 3)), (name, _act)
_ui = np.array([[1.0, 0.0, 0.5]] * 10 + [[0.0, 1.0, 0.5]] * 9 + [[0.5, 0.5, 1.0]] * 6)   # leaders 0 and 1
_act = {}
respond(METHODS["Plurality"], _ui, np.random.default_rng(3), rounds=1, strategic=np.zeros(25, bool),
        adaptive=np.zeros(25), activated=_act)
assert abs(_act[1] - 19 / 25) < 1e-12, _act        # the last six are indifferent between the leaders
print("adaptive voters ok")

# Manipulation test: 4 A>B>C, 3 B>C>A, 2 C>B>A. Plurality elects A; the 5 voters preferring B (or C) to A
# win by voting for it, and A's 4 supporters cannot stop that. Minimax elects the Condorcet winner B: A's
# supporters burying B make C the Condorcet winner (worse for them), C's supporters cannot move B
from manipulation import manipulation
_um = profile([(4, [1.0, 0.5, 0.0]), (3, [0.0, 1.0, 0.5]), (2, [0.0, 0.5, 1.0])])
_r = manipulation(METHODS["Plurality"], METHODS["Plurality"].sincere(_um), _um, _um, lambda P: P)
assert _r["manip1"] == 1 and _r["manip2"] == 1 and _r["U_manip1"] < _um.sum(axis=0)[0] + 1e-9, _r
_r = manipulation(METHODS["Minimax"], METHODS["Minimax"].sincere(_um), _um, _um, lambda P: P)
assert _r["manip1"] == 0 and _r["manip2"] == 0 and abs(_r["U_manip1"] - _um.sum(axis=0)[1]) < 1e-9, _r
# the defence tries every exaggeration of its ballot type: with a sincere Condorcet winner, no Condorcet
# method is manipulable two-sided, whether on strict rankings (Minimax) or rankings with ties (MMWV, whose
# first exaggeration is a weak defence; using only that one let MMWV fail in about a fifth of elections)
import models as _mdm
from scenario import Scenario as _Sc
_rg = np.random.default_rng(5)
_n_cw = 0
for _k in range(25):
    _ue = _mdm.draw_electorate(_Sc(n_voters=31, n_cands=4, model="noise"), _rg).u
    _wins = ((_ue[:, :, None] > _ue[:, None, :]).sum(0) > len(_ue) / 2)
    if not (_wins.sum(1) == 3).any():
        continue
    _n_cw += 1
    for _mn in ("Minimax", "MMWV"):
        _m = METHODS[_mn]
        assert manipulation(_m, _m.sincere(_ue), _ue, _ue, lambda P: P)["manip2"] == 0, _mn
assert _n_cw >= 15
print("manipulation ok")

# Equal-ranking variants equal their strict versions on sincere (strict) ballots
r = np.random.default_rng(11)
pairs = [("Borda", "Borda-ER"), ("Baldwin", "Baldwin-ER"), ("Minimax", "Minimax-ER"),
         ("Schulze", "Schulze-ER"), ("Copeland//Margins-ER", "Copeland//Margins"), ("Minimax", "MMWV")]
for _ in range(100):
    uu = r.random((int(r.integers(5, 40)), int(r.integers(3, 7))))
    for a_, b_ in pairs:
        assert np.allclose(METHODS[a_].honest(uu), METHODS[b_].honest(uu)), (a_, b_)
print("ER variants = strict versions on strict ballots ok")

# IC-MARS: 3 voters A5 B4, 2 voters A3 B5, 4 voters A5 B5 (C 0). A beats B 3:2, but the 4 voters
# rating both at the top could reverse that, so the margin counts 0 and B's higher score (42 > 41)
# wins the final; MARS gives A the margin (1 - 1/5 > 0) and elects A.
sc = np.array([[5, 4, 0]] * 3 + [[3, 5, 0]] * 2 + [[5, 5, 0]] * 4, dtype=float)
check("MARS on the tied-at-top example", METHODS["MARS"].tally(sc), [1, 0, 0])
check("IC-MARS on the tied-at-top example", METHODS["IC-MARS"].tally(sc), [0, 1, 0])
# MARS-T scales the margin by the share of ballots scoring A and B differently (5/9): 5/9 - 1/5 > 0 -> A.
# With the 2 B voters rating A 2 instead of 3 (A 39, B 42, a gap of 3 points): MARS 1 - 3/5 > 0 -> A,
# MARS-T 5/9 - 3/5 < 0 -> B.
check("MARS-T on the tied-at-top example", METHODS["MARS-T"].tally(sc), [1, 0, 0])
sc2 = np.array([[5, 4, 0]] * 3 + [[2, 5, 0]] * 2 + [[5, 5, 0]] * 4, dtype=float)
check("MARS, score gap 3", METHODS["MARS"].tally(sc2), [1, 0, 0])
check("MARS-T, score gap 3", METHODS["MARS-T"].tally(sc2), [0, 1, 0])
# MMWV+Score and MMWVxScore: an undefeated candidate with the highest score wins
sc2 = np.array([[5, 3, 0]] * 5 + [[2, 5, 0]] * 3 + [[4, 0, 5]] * 1, dtype=float)
check("MMWV+Score", METHODS["MMWV+Score"].tally(sc2), [1, 0, 0])
check("MMWVxScore", METHODS["MMWVxScore"].tally(sc2), [1, 0, 0])

# Kemeny-Young = brute force over all rankings (winner set = heads of optimal rankings)
from itertools import permutations as _perms
for _ in range(60):
    uu = r.random((int(r.integers(5, 30)), int(r.integers(3, 6))))
    B = METHODS["Borda"].sincere(uu)
    gt = (B[:, :, None] > B[:, None, :]).sum(axis=0)
    C = gt.shape[0]
    sc = {o: sum(gt[o[i], o[j]] for i in range(C) for j in range(i + 1, C)) for o in _perms(range(C))}
    top = max(sc.values())
    heads = sorted({o[0] for o, v in sc.items() if v == top})
    P = METHODS["Kemeny-Young"].tally(B)
    assert sorted(np.flatnonzero(P > 0)) == heads, (P, heads)
print("Kemeny-Young = brute force ok")

# Coombs: 4 A>B>C, 3 C>B>A, 2 B>C>A. No first-choice majority (4 of 9); A has most last places
# (5) and goes; then B vs C: B first on 4+2 = 6 > 4.5, B wins. IRV instead drops B (fewest first
# choices); B's voters go to C, and C beats A 5:4.
co = profile([(4, [0.6, 0.3, 0.1]), (3, [0.1, 0.3, 0.6]), (2, [0.1, 0.6, 0.3])])
check("Coombs (A most last places, then B)", METHODS["Coombs"].honest(co), [0, 1, 0])
check("IRV on the same profile (B out, then C beats A)", METHODS["IRV"].honest(co), [0, 0, 1])

# IRV-3 equals IRV when 3 rankings cover everyone; with more candidates exhausted ballots stop counting
for _ in range(50):
    uu = r.random((int(r.integers(5, 30)), 3))
    assert np.allclose(METHODS["IRV-3"].honest(uu), METHODS["IRV"].honest(uu))
t3 = METHODS["IRV-3"].sincere(r.random((4, 6)))
assert (np.sort(t3, axis=1)[:, ::-1][:, :4] == [3, 2, 1, 0]).all()
# 5 candidates: 3 voters rank A>B>C, 3 voters rank D>E>A, 4 voters rank C>D>B (others unranked).
# IRV-3: firsts A3 D3 C4 (B, E 0 -> out one at a time); then A3 D3 C4: A and D tie for last, ...
ex = np.array([[3, 2, 1, 0, 0]] * 3 + [[1, 0, 0, 3, 2]] * 3 + [[0, 1, 3, 2, 0]] * 4, dtype=float)
P = METHODS["IRV-3"].tally(ex)
assert abs(P.sum() - 1) < 1e-9 and P[4] == 0 and P[1] == 0
print("IRV-3 ok", np.round(P, 3))

# Methods that agree on every field must agree with nomination on too: the candidates' order of moves
# is the same for every method (it once was keyed by method name, so such pairs differed honestly).
from run import one_election


def _p(**change):
    """Run parameters for one_election in the tests (the keys of run.PARAMS)."""
    return {"seed": 3, "samples": 5, "strategic": 0.5, "max_score": 5, "exits": 0, "clones": 0,
            "poll_size": 0, "poll_error": 2.0, "search": 2, "aggressive": 0.5, "start": "honest",
            "lazy": 0.0, **change}


rows = []
for e in range(6):
    rows += one_election({"sc": Scenario(n_voters=31, n_cands=5), "p": _p(exits=1, clones=2), "e": e, "rounds": [1],
                          "names": ["Borda", "Borda-ER", "IRV", "ER-IRV"]})
hon = {}
for row in rows:
    if row["ballots"] == "sincere":
        hon.setdefault(row["method"], []).append(row["U_method"])
assert np.allclose(hon["Borda"], hon["Borda-ER"]) and np.allclose(hon["IRV"], hon["ER-IRV"]), hon
print("ER pairs: same honest result with nomination ok")

# Nomination in the race (nomination.Race, carry; --race-cost)
from nomination import carry, Race
# carry: a new clone takes its original's place on every ballot, and each voter puts the one of the two
# they prefer just above the other; a candidate who left is dropped
u, uc, cu = spatial(np.linspace(-1, 2, 21), [0.0, 0.5, 1.0])
mP = METHODS["Plurality"]
B = mP.sincere(u)
g = Field(3); g.clones[0] = 1
Bg = carry(mP, B, Field(3).entries(), g.entries(), u, uc)
assert np.allclose(Bg[:, 1:3], B[:, 1:3]) and np.allclose(Bg[:, 0] + Bg[:, 3], B[:, 0])
assert np.array_equal(Bg[:, 3] > 0, (uc[:, 0] > u[:, 0]) & (B[:, 0] > 0))
h = Field(3); h.inn[1] = False
Bh = carry(METHODS["Borda"], METHODS["Borda"].sincere(u), Field(3).entries(), h.entries(), u, uc)
assert np.array_equal(Bh, METHODS["Borda"].sincere(u[:, [0, 2]]))
# Race: vote splitting on the polls makes B withdraw (as before the race); with a cost above every
# gain, nobody moves
u, uc, cu = spatial([-0.1, -0.05, 0.0, 0.08, 0.12, 0.2, 0.9, 1.0, 1.0, 1.1], [0.0, 0.1, 1.0])
polls = np.array([np.arange(10)] * 3)
rc = Race(mP, u, uc, cu, Field(3), 1, 0, 0.05, np.random.default_rng(1))
assert rc.step(mP.sincere(u), polls) and rc.f.inn.sum() == 2 and rc.f.inn[2] and rc.moves == 1
rc = Race(mP, u, uc, cu, Field(3), 1, 0, 1.0, np.random.default_rng(1))
assert not rc.step(mP.sincere(u), polls) and rc.f.inn.all()
# in the race nobody re-enters
f = Field(3); f.inn[1] = False
assert not any(g.inn[1] for g in moves(f, 1, 1, 1, reentry=False))
# one_election: without strategic voters the ballots stay sincere on every field; an infinite cost
# gives the results before the race; with the race the rows carry its moves and the original field
for st_share in (0.0, 0.5):
    kw = dict(sc=Scenario(n_voters=31, n_cands=5), e=2, rounds=[1, 3], names=["Plurality", "Borda"])
    off = one_election({**kw, "p": _p(exits=1, clones=2, strategic=st_share, adaptive=0.0, race_cost=float("inf"))})
    base = one_election({**kw, "p": _p(exits=1, clones=2, strategic=st_share, adaptive=0.0)})
    on = one_election({**kw, "p": _p(exits=1, clones=2, strategic=st_share, adaptive=0.0, race_cost=0.0)})
    assert [r["U_method"] for r in off] == [r["U_method"] for r in base]
    for row in on:
        assert row["U_orig"] != "" if row["ballots"] == "sincere" else True
        if row["rounds"] == 1:                     # round 1: before any move in the race
            assert row["nom_race"] == 0
    if st_share == 0.0:
        for r0, r1 in zip(on[0::2], on[1::2]):     # sincere and learned rows: the same (honest) result
            assert np.isclose(r0["U_method"], r1["U_method"]), (r0["method"], r0["rounds"])
print("nomination in the race ok")

# Two-round elections: the runoff is a separate vote, read from the fixed sincere ranking, so
# strategy changes only the round-1 marks. Honestly TTR = top two by first choices, then the majority
# runoff on the same rankings (the contingent vote).
from methods import Method, d_top_two
contingent = Method("rank", d_top_two, ("first", "gt"))
for _ in range(100):
    uu = r.random((int(r.integers(5, 40)), int(r.integers(3, 7))))
    assert np.allclose(METHODS["TTR"].honest(uu), contingent.honest(uu))
# 4 A>B>C, 3 B>A>C, 2 C>B>A. Honestly A 4, B 3, C 2: A and B go on, B wins the runoff 5:4.
tr = profile([(4, [0.9, 0.5, 0.1]), (3, [0.5, 0.9, 0.1]), (2, [0.1, 0.5, 0.9])])
Bt = METHODS["TTR"].sincere(tr)
check("TTR honest (A, B in the runoff, B wins 5:4)", METHODS["TTR"].tally(Bt), [0, 1, 0])
Bt[7:, :] = Bt[7:, :] % 3 + 3 * np.eye(3)[0]          # the C voters mark A: A 6 of 9 wins outright,
check("TTR: round-1 majority wins outright", METHODS["TTR"].tally(Bt), [1, 0, 0])   # though B beats A
# Marks decide the finalists, the sincere rankings the runoff: 4 A>B>C, 4 C>B>A, 3 B>A>C; two A voters
# mark B (A 2, B 5, C 4, no majority of 11): B and C go on, B wins the runoff 7:4.
tr2 = profile([(4, [0.9, 0.5, 0.1]), (4, [0.1, 0.5, 0.9]), (3, [0.5, 0.9, 0.1])])
B2 = METHODS["TTR"].sincere(tr2)
check("TTR honest (A, C in the runoff, A wins 7:4)", METHODS["TTR"].tally(B2), [1, 0, 0])
B2[:2, :] = B2[:2, :] % 3 + 3 * np.eye(3)[1]
check("TTR: finalists by marks, runoff by rankings", METHODS["TTR"].tally(B2), [0, 1, 0])
from strategy.groups import mutate as _mut
bb = METHODS["Approval runoff"].sincere(r.random((1, 5)))[0]
for _ in range(50):
    nb = _mut(bb, "app_run", r)
    assert np.array_equal(nb % 5, bb % 5) and 0 < (nb >= 5).sum() < 5
    nb = _mut(METHODS["TTR"].sincere(r.random((1, 5)))[0], "fav_run", r)
    assert (nb >= 5).sum() == 1
bs = METHODS["Score runoff"].sincere(r.random((1, 5)))[0]
for _ in range(50):
    nb = _mut(bs, "score_run", r)
    assert np.array_equal(nb % 5, bs % 5) and 0 <= (nb // 5).min() and (nb // 5).max() <= _methods_mod.MAXS
print("two-round elections: strategy changes only round-1 marks ok")

# Score runoff: top two by score, then the separate runoff by the sincere rankings. 2 voters A5 B5 C0
# (A > B), 1 A0 B5 C4, 1 A2 B0 C5: totals A12 B15 C9, B and A go on. The runoff rankings give A 3:1;
# STAR's runoff reads the scores, where the first two voters rate A and B equally: 1:1, B by score.
sr = profile([(2, [1.0, 0.97, 0.0]), (1, [0.0, 1.0, 0.9]), (1, [0.4, 0.0, 1.0])])
Bs = METHODS["Score runoff"].sincere(sr)
assert np.array_equal(Bs // 3, METHODS["Score"].sincere(sr)) and np.array_equal(Bs % 3, METHODS["Borda"].sincere(sr))
check("Score runoff (runoff by rankings: A)", METHODS["Score runoff"].tally(Bs), [1, 0, 0])
check("STAR on the same ballots (equal scores: B)", METHODS["STAR"].honest(sr), [0, 1, 0])

# DMS: 4 x A5 B4 C0, 4 x C5 B4 A0, 1 x A5 C4 B0. Score elects B (32, though nobody's favourite);
# DMS: B has 0 at depth 1; A is above C at every depth (lowest values A 1.67, C 1.6): A.
Bd = np.array([[5, 4, 0]] * 4 + [[0, 4, 5]] * 4 + [[5, 0, 4]], dtype=float)
check("Score on the dark-horse profile", METHODS["Score"].tally(Bd), [0, 1, 0])
check("DMS on the dark-horse profile", METHODS["DMS"].tally(Bd), [1, 0, 0])
# ESR: points from the top k levels, per depth (columns A, B, C): A5 B5 C1, A2 B1 C4, A3 B5 C4,
# A5 B5 C5, A0 B0 C2, A2 B5 C4, A2 B3 C3. B has the most points at every depth (20, 20, 23, 23, 24):
# B alone in the set, B wins. With voters instead of points (the Buck-set) A, B and C would all
# enter and the stretched runoff would elect C.
Be = np.array([[5, 5, 1], [2, 1, 4], [3, 5, 4], [5, 5, 5], [0, 0, 2], [2, 5, 4], [2, 3, 3]], dtype=float)
check("ESR: one candidate most supported at every depth", METHODS["ESR"].tally(Be), [0, 1, 0])
# a set of two: 2 x A5 B4 C0, 1 x B5 A0 C3. Points at depth 1: A 10, B 5; depth 2: A 10, B 13; the
# set is A, B; stretched over it: A5 B0 twice, B5 A0 -> A 10, B 5: A, where Score elects B (13 > 10)
Be2 = np.array([[5, 4, 0], [5, 4, 0], [0, 5, 3]], dtype=float)
check("ESR: stretched runoff of the set", METHODS["ESR"].tally(Be2), [1, 0, 0])
check("Score on the same ballots", METHODS["Score"].tally(Be2), [0, 1, 0])

# Participation (participation.py). Feature subtraction equals tallying without the absent ballots;
# Score and Approval never fail participation with sincere ballots; IRV and Minimax sometimes do.
import participation as part
ident = lambda P: P
def brute(m, B, u):
    P0 = m.tally(B)
    for g in part._groups(B, u):
        for k in sorted({1, (len(g) + 1) // 2, len(g)}):
            keep = np.ones(len(B), bool); keep[g[:k]] = False
            if ((m.tally(B[keep]) - P0) @ u[g[:k]].T).sum() > part.TOL:
                return 1
    return 0
r = np.random.default_rng(5)
fails = {k: 0 for k in ("Score", "Approval", "IRV", "Minimax", "TTR", "Borda")}
for _ in range(150):
    uu = r.random((int(r.integers(7, 25)), 4)) ** 2
    for name in fails:
        m = METHODS[name]
        B = m.sincere(uu)
        x = part.no_show(m, B, uu, uu, ident)
        assert x["noshow"] == brute(m, B, uu), name
        fails[name] += x["noshow"]
assert fails["Score"] == 0 and fails["Approval"] == 0 and fails["IRV"] > 0, fails
print("participation check ok; no-show cases in 150 small elections:", fails)

# Every method is in exactly one group (asserted in methods.py as well)
from methods import GROUPS, group_of
assert all(group_of(m) != "other" for m in METHODS) and sum(map(len, GROUPS.values())) == len(METHODS)
print("groups: every method in exactly one ok")

# Inverse-* methods: the sincere ballot expresses reversed preferences; reversing it back gives the
# original method. On the 4-3-2 profile K is last for everyone (Condorcet loser, least liked by all).
from strategy import sincerity
u = profile([(4, [0.50, 0.30, 0.15, 0.05]), (3, [0.15, 0.30, 0.50, 0.05]), (2, [0.30, 0.50, 0.15, 0.05])])
for inv, orig in [("Inverse-Plurality", "Plurality"), ("Inverse-Approval", "Approval"), ("Inverse-Minimax", "Minimax"),
                  ("Inverse-IRV", "IRV"), ("Inverse-ER-IRV", "ER-IRV"), ("Inverse-Borda", "Borda"),
                  ("Inverse-Score", "Score")]:
    mi, mo = METHODS[inv], METHODS[orig]
    assert np.allclose(mi.tally(mo.sincere(u)), mo.honest(u))          # original's sincere ballots, same count
    assert sincerity(mi, mi.sincere(u), u).min() == 1                    # honest = sincere for its own ballot
    assert np.allclose(sincerity(mi, mo.sincere(u), u), 0)              # the original's honest ballot: as far against them as it gets here
check("Inverse-Minimax elects the Condorcet loser", METHODS["Inverse-Minimax"].honest(u), [0, 0, 0, 1])
check("Inverse-Plurality elects the most often least liked", METHODS["Inverse-Plurality"].honest(u), [0, 0, 0, 1])
# Inverse-TTR: marking the favourite in round 1 gives TTR (the runoff reads the reversed ranking back)
Bt = METHODS["Inverse-TTR"].sincere(u)
assert sincerity(METHODS["Inverse-TTR"], Bt, u).min() == 1
Bt = Bt % 4 + 4 * METHODS["Plurality"].sincere(u)                         # marks: favourites
assert np.allclose(METHODS["Inverse-TTR"].tally(Bt), METHODS["TTR"].honest(u))
for _ in range(50):
    uu = r.random((int(r.integers(5, 30)), int(r.integers(3, 6))))
    C = uu.shape[1]
    Bt = METHODS["Inverse-TTR"].sincere(uu) % C + C * METHODS["Plurality"].sincere(uu)
    assert np.allclose(METHODS["Inverse-TTR"].tally(Bt), METHODS["TTR"].honest(uu))
print("inverse methods ok")

# Candidate dispersion and shift change only the candidates; voters are the same draws
from scenario import electorate_positions as _ep
a = _ep(Scenario(n_voters=31, n_cands=5, cands_vote=0), np.random.default_rng(9))      # candidates apart: moved
b = _ep(Scenario(n_voters=31, n_cands=5, cand_dispersion=0.5, cand_shift=1.0, cands_vote=0), np.random.default_rng(9))
assert np.array_equal(a[1], b[1])
c0 = a[1].mean(axis=0)
want = c0 + 0.5 * (a[2] - c0); want[:, 0] += 1.0 * a[1][:, 0].std()
assert np.allclose(b[2], want)
print("candidate dispersion and shift ok")

# DSC and DAC. Benham's example: 46 A (B, C tied below), 44 B>C, 10 C (A, B tied below).
# DSC: {A} is the strongest solid coalition (46) -> A. DAC: {A,C} acquiesced by 56, then {B,C} by 54 -> C.
bx = np.array([[2, 0, 0]] * 46 + [[0, 2, 1]] * 44 + [[0, 0, 2]] * 10, dtype=float)
check("DSC on Benham's example", METHODS["DSC"].tally(bx), [1, 0, 0])
check("DAC on Benham's example", METHODS["DAC"].tally(bx), [0, 0, 1])
for _ in range(100):                          # strict rankings: DSC = DAC (solid = acquiescing sets)
    uu = r.random((int(r.integers(5, 30)), int(r.integers(3, 6))))
    assert np.allclose(METHODS["DSC"].honest(uu), METHODS["DAC"].honest(uu))
    assert abs(METHODS["DSC"].honest(uu).sum() - 1) < 1e-9

# STLR: A totals 3x5+2x1 = 17, B 3x4+2x5 = 22, C 0: A and B go on. Levelled: the first 3 voters give
# A 5, B 4; the other 2 give A 1, B 5: A 15 + 2 = 17, B 12 + 10 = 22 -> B. With 0..5 scores 2 and 1 on
# one ballot the levelled scores are 5 and 2.5 (electowiki's example).
st = np.array([[5, 4, 0]] * 3 + [[1, 5, 0]] * 2, dtype=float)
check("STLR", METHODS["STLR"].tally(st), [0, 1, 0])
L = FEATURES_ = __import__("methods").FEATURES["levelled"][0](np.array([[2.0, 1.0, 0.0]])).reshape(3, 3)
assert abs(L[0, 1] - 5) < 1e-9 and abs(L[1, 0] - 2.5) < 1e-9 and L[2, 0] == 0

# INS (iterated normalized score): 2 voters A5 B4 C0, 2 voters C5 B4 A0, 1 voter B5 A0 C0. Totals A10 B13
# C10: A and C tie for last (split). Without A: the C voters' ballots stretch to C5 B0... see below.
ins = np.array([[5, 4, 0]] * 2 + [[0, 4, 5]] * 2 + [[0, 5, 0]], dtype=float)
p = METHODS["INS"].tally(ins)
# A out: ballots over {B,C}: A-voters B5 C0, C-voters B0 C5, B-voter B5 C0 -> B 15, C 10 -> B.
# C out: over {A,B}: A-voters A5 B0, C-voters A0 B5, B-voter A0 B5 -> B 15 -> B.
check("INS", p, [0, 1, 0])
# MAMPO: 4 voters A>B (A, B approved), 3 voters B>C, 2 voters C (truncated). Approvals A 4, B 7, C 5 of
# 9: B and C have a majority. Largest opposition: B 4 (A over B), C 7 (B over C: 4 + 3) -> B.
# Without a majority approval the most approved wins.
mp = np.array([[2, 1, 0]] * 4 + [[0, 2, 1]] * 3 + [[0, 0, 1]] * 2, dtype=float)
check("MAMPO", METHODS["MAMPO"].tally(mp), [0, 1, 0])
mp2 = np.array([[1, 0, 0]] * 4 + [[0, 1, 0]] * 3 + [[0, 0, 1]] * 2, dtype=float)
check("MAMPO without majority approval (most approved)", METHODS["MAMPO"].tally(mp2), [1, 0, 0])


# Soft Minimax: with clipping at 1 point on integer 0..5 scores, a soft margin is the majority margin,
# so Soft Minimax is Minimax on the score ballots; Soft Minimax-40 counts 1-point differences as half
from methods import d_minimax, Method
mm_on_scores = Method("score", d_minimax, ("gt",))
for _ in range(100):
    uu = r.random((int(r.integers(5, 30)), int(r.integers(3, 6))))
    assert np.allclose(METHODS["Soft Minimax"].honest(uu), mm_on_scores.honest(uu))
sm = np.array([[5, 4, 0]] * 3 + [[3, 5, 0]] * 2, dtype=float)
# A over B: 3 voters by 1 point (half each) = 1.5, 2 voters by 2 (full) the other way: soft margin -0.5 -> B
check("Soft Minimax-40 (1-point differences count half)", METHODS["Soft Minimax-40"].tally(sm), [0, 1, 0])
check("Soft Minimax (= Minimax on scores: A beats B 3:2)", METHODS["Soft Minimax"].tally(sm), [1, 0, 0])

# Soft Minimax-L and -D. 3 voters A5 B4 C0, 2 voters A3 B5 C0: A averages 4.2, B 4.4, clip 4.3 for A-B
# under -L: A over B: 3 x 1/4.3 - 2 x 2/4.3 < 0 -> B (like Score). Under -D the clip is 1 + 0.2 = 1.2:
# A over B 3 x 1/1.2 - 2 x 1 > 0 -> A (close averages: nearly a majority vote).
check("Soft Minimax-L (clip = mean average score of the pair)", METHODS["Soft Minimax-L"].tally(sm), [0, 1, 0])
check("Soft Minimax-D (clip = 1 + difference of the averages)", METHODS["Soft Minimax-D"].tally(sm), [1, 0, 0])

# Geometric median: on 2 candidates with ballots (5,0) x3 and (0,5) x2 it is the majority's ballot (3 > 2,
# the median sits at a data point), unlike the mean (Score would also pick A here); exaggeration test:
# a 1-ballot minority moving further away does not move the median.
gm = np.array([[5, 0, 2]] * 3 + [[0, 5, 2]] * 2, dtype=float)
check("Geometric median (majority ballot)", METHODS["Geometric median"].tally(gm), [1, 0, 0])
x1 = METHODS["Geometric median"].full(np.array([[3, 2, 0]] * 4 + [[2, 3, 0]] * 3 + [[0, 3, 5]], dtype=float))
x2 = METHODS["Geometric median"].full(np.array([[3, 2, 0]] * 4 + [[2, 3, 0]] * 3 + [[0, 5, 5]], dtype=float))
assert np.allclose(x1, x2)
print("geometric median ok")

# Combining runs (analyze.combine) relies on each method's result depending only on the election,
# not on which other methods ran: a method alone gives the same rows as in company.
def _run(names):
    out = []
    for e in range(3):
        out += one_election({"sc": Scenario(n_voters=31, n_cands=4), "p": _p(seed=5, search=3), "e": e,
                             "rounds": [1, 2], "names": names})
    return {(r["election"], r["rounds"], r["ballots"]): (r["U_method"], r["sincerity"]) for r in out if r["method"] == "STAR"}
assert _run(["STAR"]) == _run(["Plurality", "STAR", "Minimax"])
print("method results independent of the other methods ok")

import analyze as _an
def _rows(f, methods, elections, u=1.0):
    base = {k: "1" for k in _an.PARAMS}
    return [{**base, "seed": "1", "election": str(e), "method": m, "ballots": b, "_file": f, "U_best": str(u + e),
             "U_rb": "0", "SL_best": "1", "SL_rb": "0", "WM_best": "1", "WM_rb": "0", "U_method": str(len(m)), "SL": "0", "WM": "0", "sincerity": "1"}
            for e in elections for m in methods for b in ("sincere", "learned")]
rs, notes, cover = _an.combine(_rows("a", ["X", "Y"], range(4)) + _rows("b", ["Y", "Z"], range(3)))
assert {r["method"] for r in rs} == {"X", "Y", "Z"} and {r["election"] for r in rs} == {"0", "1", "2"}
assert all(r["_file"] == "b" for r in rs if r["method"] == "Y") and len(notes) == 1 and len(cover) == 1
try:
    _an.combine(_rows("a", ["X"], range(2)) + _rows("b", ["Y"], range(2), u=2.0))
    raise AssertionError("different electorates were combined")
except SystemExit:
    pass
print("combine ok")

# Sincerity (reversals within the format) and fidelity: utilities 0.5 / 0.3 / 0.15 / 0.05 (docs/analysis.md, Sincerity and temptation)
from strategy import sincerity, fidelity
from ballots import _max_separated
from methods import sincerity_defined
from itertools import product as _prod
u1 = np.array([[0.5, 0.3, 0.15, 0.05]])
# fidelity against the honest ballots given here (approval: this voter approves only the favourite)
_H = {"Plurality": [1, 0, 0, 0], "Borda": [3, 2, 1, 0], "Score": [5, 3, 1, 0], "Approval": [1, 0, 0, 0],
      "TTR": [3 + 4, 2, 1, 0]}
for name, B, sin, fid in [("Plurality", [1, 0, 0, 0], 1.0, 1.0), ("Plurality", [0, 1, 0, 0], 0.75, 0.4),
                          ("Plurality", [0, 0, 0, 1], 0.0, 0.1), ("Borda", [2, 3, 1, 0], 0.867, 0.867),
                          ("Borda", [0, 1, 2, 3], 0.0, 0.0), ("Score", [5, 3, 1, 0], 1.0, 1.0),
                          ("Score", [5, 5, 0, 0], 1.0, 0.9), ("Approval", [1, 1, 0, 0], 1.0, 0.9),
                          ("Approval", [0, 0, 1, 1], 0.0, -0.1),
                          ("TTR", [3, 2 + 4, 1, 0], 0.75, 0.4)]:   # TTR: round-1 mark on the 2nd choice = plurality
    X = np.array([B], float)
    got = (float(sincerity(METHODS[name], X, u1)[0]),
           float(fidelity(METHODS[name], X, u1, np.array([_H[name]], float))[0]))
    assert abs(got[0] - sin) < 1e-3 and abs(got[1] - fid) < 2e-3, (name, B, got, sin, fid)
for name in METHODS:                                               # sincere ballots never reverse a preference
    m = METHODS[name]
    uu = r.random((20, 5))
    assert np.allclose(sincerity(m, m.sincere(uu), uu), 1), name
    if sincerity_defined(name):                                    # and keep all they say: fidelity 1
        assert np.allclose(fidelity(m, m.sincere(uu), uu), 1), name
# the worst ballot with k levels (dynamic programme) = brute force over all ballots with k levels
for k in (2, 3):
    for _ in range(10):
        Pk = r.random((1, 5))
        w = np.clip(Pk[:, :, None] - Pk[:, None, :], 0, None)
        best = max((w * (np.array([X])[:, None, :] > np.array([X])[:, :, None])).sum()
                   for X in _prod(range(k), repeat=5))
        assert abs(best - _max_separated(Pk, k)[0]) < 1e-9
from methods import sincerity_defined
assert not sincerity_defined("TRASH") and not sincerity_defined("Inverse-Plurality") and sincerity_defined("STAR")
# expression: the utility-weighted pairs shown minus those reversed, whatever the format can say
from strategy import expression, temptation
for name, B, val in [("Borda", [3, 2, 1, 0], 1.0), ("Borda", [0, 1, 2, 3], -1.0), ("Score", [5, 5, 5, 5], 0.0),
                     ("Plurality", [1, 0, 0, 0], 1.0 / 1.5)]:   # the favourite's pairs: 1.0 of 1.5 in all
    assert np.isclose(expression(METHODS[name], np.array([B], float), u1)[0], val), (name, B)
print("sincerity, expression and fidelity ok")

# Condorcet winner in the cast ballots: a sincere ranking shows the real one; burying it behind
# a rival in enough ballots makes the ballots show a false one
from metrics import ballot_condorcet
u2 = profile([(4, [0.5, 0.3, 0.15, 0.05]), (3, [0.15, 0.3, 0.5, 0.05]), (2, [0.3, 0.5, 0.15, 0.05])])
Bor = METHODS["Borda"]
d = ballot_condorcet(Bor, Bor.sincere(u2), u2, lambda P: P, Bor.honest(u2))
assert d["bcw"] == "same", d
Bb = Bor.sincere(u2).copy()
Bb[:4] = [3, 1, 2, 0]                                  # the 4 A-voters put C above B (the real CW is B)
assert ballot_condorcet(Bor, Bb, u2, lambda P: P, Bor.tally(Bb))["bcw"] in ("false", "none")
assert ballot_condorcet(METHODS["Plurality"], METHODS["Plurality"].sincere(u2), u2, lambda P: P, np.ones(4) / 4)["bcw"] == ""
print("ballot Condorcet winner ok")

# Ties (metrics.ties): a split result, and the share of candidate pairs the cast ballots leave tied
from metrics import ties
_Sc = np.array([[5, 3, 0], [0, 3, 5]], dtype=float)                # A-B and B-C 1:1 each, A-C 1:1
assert ties(METHODS["Score"], _Sc, np.array([0.0, 1.0, 0.0])) == {"split": 0, "zero_margins": 1.0}
_Sc = np.array([[5, 3, 0], [3, 5, 0], [0, 5, 3]], dtype=float)    # B > A 2:1, B > C 3:0, A > C 2:1: none tied
assert ties(METHODS["Score"], _Sc, np.array([0.5, 0.5, 0.0])) == {"split": 1, "zero_margins": 0.0}
assert ties(METHODS["Plurality"], METHODS["Plurality"].sincere(u2), np.ones(4) / 4) == {"split": 1, "zero_margins": ""}
print("ties ok")

# Campaigns (docs/campaigns.md; strategy._move_ballots, _campaigns, _answer with promises)
from strategy import groups as _stc
_methods_mod.set_voter_lazy(None); _methods_mod.set_voter_approval(None)
# the move "W above X" for a voter A 1.0, B 0.7, X 0.3, W 0.0 on 0..5 scores: W lifted to just above X,
# which rounds to a tie at the bottom (half a vote less for X over W)
_mv = _stc._move_ballots(METHODS["Score"], np.array([[1.0, 0.7, 0.3, 0.0]]), 3, 2)
assert _mv[0].tolist() == [5, 3, 0, 0], _mv
# rankings: X just above Y; the Inverse-* ballot too (read the ordinary way)
_ur = np.array([[0.9, 0.6, 0.3, 0.1]])
_r = _stc._move_ballots(METHODS["Borda"], _ur, 3, 1)[0]
assert _r[3] > _r[1] and _r[0] > _r[3], _r
_ri = _stc._move_ballots(METHODS["Inverse-Borda"], _ur, 0, 3)[0]
assert _ri[0] > _ri[3], _ri
# two-round ballots: only the round-1 marks follow the campaign, the runoff ranking stays sincere
_sr = METHODS["Score runoff"]
assert np.array_equal(np.mod(_stc._move_ballots(_sr, _ur, 3, 1), 4), np.mod(_sr.sincere(_ur), 4))
# a Condorcet loser winning (CL else Score winner): the Score winner A recommends a move that, with
# half their audience following, removes the loser's defeat, so A wins
_uc = np.array([[1, .6, .3, 0]] * 3 + [[.2, 1, .5, 0]] * 2 + [[.3, .5, 1, 0]] + [[.5, .2, 0, .1]] * 3, float)
_mc = METHODS["CL else Score winner"]
_Bc = _mc.sincere(_uc)
check("CL else Score winner, toy profile: the loser D wins", _mc.tally(_Bc), [0, 0, 0, 1])
_Fc = _mc.features(_Bc)
_Tc = np.repeat(_Fc.sum(axis=0)[None], 5, axis=0)
_cu = np.array([[1, .5, .3, .1], [.5, 1, .4, .1], [.3, .4, 1, .1], [.1, .1, .1, 1]])
_rc = {c: (mv, P) for c, mv, P in _stc._campaigns(_mc, _mc.poll_view(), _uc, _Bc, _Fc, _Tc, np.zeros((5, 9), int),
                                                     _mc.decide_many(_Tc, 4), 3, 0, 0.5, _cu)}
assert 0 in _rc and np.allclose(_rc[0][1].mean(axis=0), [1, 0, 0, 0]), _rc
# the choice: careful voters ignore promises; bold voters take a costless recommendation over an
# exaggeration that gains as little, and accept a small loss within their tolerance
_g = {0: 0.0, 1: 0.0, 2: -0.05}
_gain = lambda b: _g[int(b[0])]
_c3 = [np.array([0.0]), np.array([1.0]), np.array([2.0])]
_rng0 = np.random.default_rng(0)
assert _stc._answer(_gain, "fav", np.array([9.0]), _c3, 0, _rng0, eager=False, promises=[None, 0.3, 0.5]) is None
assert _stc._answer(_gain, "fav", np.array([9.0]), _c3, 0, _rng0, eager=True, promises=[None, 0.3, None])[0] == 1
assert _stc._answer(_gain, "fav", np.array([9.0]), _c3[2:], 0, _rng0, eager=True, promises=[0.5]) is None
assert _stc._answer(_gain, "fav", np.array([9.0]), _c3[2:], 0, _rng0, eager=True, tol=0.1, promises=[0.5])[0] == 2
print("campaigns ok")
# Moves (strategy/moves.py): the naive exaggerations and push-over of the ranking-group model, written as
# moves, render to today's ballots (for the leader the voter prefers; one voter, no laziness, 5 candidates)
from strategy import moves as _mvm
from ballots import BALLOTS as _BL
_rep = {}
for _n, _m in METHODS.items():
    if not _m.inverse and _m.ballot in ("fav", "fav_run", "approval", "app_run", "score", "grade3", "score_run",
                                         "strict", "rank", "weak", "trunc", "trunc3", "veto") and _m.ballot not in _rep:
        _rep[_m.ballot] = _m
_rg = np.random.default_rng(4)
_order = lambda x: tuple(np.sign(np.subtract.outer(x, x)).ravel())
for _t in range(60):
    _u = _rg.random((1, 5))
    _A, _Bo, _X = (int(x) for x in _rg.choice(5, 3, replace=False))
    if _u[0, _A] < _u[0, _Bo]:
        _A, _Bo = _Bo, _A
    for _bn, _m in _rep.items():
        _b = _BL[_bn]
        _sin = _m.sincere(_u, 0.0, 0.5)
        _key = _order if _bn == "weak" else (lambda x: tuple(np.round(x, 9)))
        _fix = (lambda x: np.floor_divide(x, 5) * 5 + np.mod(_sin[0], 5)) if _b.marks is not None else (lambda x: x)
        _today = {_key(_fix(x)) for x in _b.exaggerate(_u[0], _A, _Bo)}
        _new = {_key(_mvm.render(_m, _u, mv, _sin, 0.0, 0.5)[0]) for mv in _mvm._naive(_bn, _A, _Bo)}
        assert _today <= _new, (_bn, _u, _A, _Bo)
        # the group model's push-over is one of the two forms (not on score ballots, where the moves put X
        # one level above A and its supporters, the group model ties X with them)
        if _b.pushover is not None and _bn not in ("score", "grade3"):
            assert _key(_fix(_b.pushover(_u[0], _A, _Bo, _X))) in {
                _key(_mvm.render(_m, _u, _p, _sin, 0.0, 0.5)[0]) for _p in _mvm._push(_bn, _A, _Bo, _X)}, (_bn, "push")
# rated ballots keep the voter's own intensities: same ranking, different scores
_us = np.array([[1.0, 0.8, 0.3, 0.0], [1.0, 0.4, 0.2, 0.0]])
_xs = _mvm.render(METHODS["Score"], _us, (("upto", 0), ("downfrom", 3)), METHODS["Score"].sincere(_us, 0.0), 0.0, 0.5)
assert _xs[0, 1] != _xs[1, 1] and _xs[0, 0] == _xs[1, 0] == METHODS["Score"].sincere(_us, 0.0)[0, 0]
# approval: nothing below A; burial takes the approval away
_ua2 = np.array([[1.0, 0.9, 0.5, 0.1]])
_ap = METHODS["Approval"]
assert _mvm.render(_ap, _ua2, (("upto", 2), ("below", 2)), _ap.sincere(_ua2, 0.0, 0.5), 0.0, 0.5).tolist() == [[1, 1, 1, 0]]
assert _mvm.render(_ap, _ua2, (("bottom", 1),), _ap.sincere(_ua2, 0.0, 0.0), 0.0, 0.0)[0, 1] == 0
print("moves and their ballots ok")
# What a poll shows (Method.poll_view; docs/model.md, What a poll shows): methods counted from poll-like totals
# count polls as they count elections; the IRV family uses first preferences and transfers, which give
# exactly the method's result with three candidates
from methods import poll_like as _pl
assert METHODS["Schulze"].poll_view() is METHODS["Schulze"] and METHODS["Score"].poll_view() is METHODS["Score"]
assert not _pl("firsts") and _pl("gt") and _pl("transfer")
for _n in ("IRV", "IRV-3", "ER-IRV", "BTR-IRV", "Benham", "Coombs", "Inverse-IRV"):
    _m = METHODS[_n]
    _pv = _m.poll_view()
    assert _pv is not _m and all(_pl(f) for f in _pv.feats), _n
    for _t in range(20):
        _u3 = np.random.default_rng([7, _t]).random((25, 3))
        _B3 = _m.sincere(_u3, np.random.default_rng([8, _t]).random(25) * 0.6, 0.5)
        assert np.allclose(_pv.decide_many(_pv.features(_B3).sum(axis=0)[None], 3)[0], _m.tally(_B3)), (_n, _t)
_ud = np.array([[1.0, 0.6, 0.3, 0.0]] * 3 + [[0.0, 1.0, 0.6, 0.3]] * 2)
assert np.allclose(METHODS["DSC"].poll_view().tally(METHODS["DSC"].sincere(_ud, 0.0)), [1, 0, 0, 0])   # first preferences
assert METHODS["Geometric median"].poll_view().full is None
print("poll views ok")
# Individual voters reading one poll (strategy/individual.py, --engine arithmetic): closeness is the number of voters
# switching from the poll winner that makes a candidate win; for Plurality half the gap in first preferences
from strategy import individual as _ind
_pl = METHODS["Plurality"]
_T = np.array([40.0, 30.0, 20.0, 9.0])
_rd = _ind.Reading(_pl.poll_view(), "fav", _T, 4, 99, 49, 2.0)
assert _rd.A == 0 and _rd.B == 1 and _rd.T == 2
assert abs(_rd.k[1] - 5.0) < 0.01 and abs(_rd.k[2] - 10.0) < 0.01, _rd.k
assert 0 < _rd.P[1] < _rd.P[0] and abs(_rd.P.sum() - 1) < 1e-9
assert abs(_rd.cross(1, 2, 4.0) - 3.0) < 0.05  # Plurality: 4 voters leaving A for T bring B 2 closer (no push-over)
# a switching ballot changes only the two candidates, in every format
for _bn in ("fav", "approval", "score", "grade3", "rank", "strict", "weak", "trunc", "trunc3", "veto",
            "fav_run", "app_run", "score_run"):
    _b1, _b2 = _ind.switch_pair(_bn, 5, 1, 3)
    assert not np.array_equal(_b1, _b2), _bn
# the engine runs for every method, also on 2 candidates, and gives the same ballots with the same stream
_ui = np.random.default_rng(9).random((30, 5))
for _n, _m in METHODS.items():
    _r1 = respond(_m, _ui, np.random.default_rng(1), rounds=2, search=1, engine="arithmetic", coordination=0.0)[0]
    _r2 = respond(_m, _ui, np.random.default_rng(1), rounds=2, search=1, engine="arithmetic", coordination=0.0)[0]
    assert np.array_equal(_r1, _r2), _n
    respond(_m, _ui[:, :2], np.random.default_rng(1), rounds=2, search=1, engine="arithmetic", coordination=0.0)
# feedback (individual.judge): a move that backfired loses trust in what it aims at, a kept promise keeps it
class _Rd:
    P = np.array([0.2, 0.8, 0.0])
_mem = {"last": {0: ((("top", 0),), 0.1, 0.5), 1: ((("top", 1),), 0.1, 0.5)}, "trust": {}}
_uj = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])            # voter 0: worse off (0.2 < 0.5), voter 1: better
_ind.judge(_uj, _Rd(), _mem)
assert _ind.trust(_mem, 0, (("top", 0), ("bottom", 1))) < 0 < _ind.trust(_mem, 1, (("top", 1),)) == 1.0
assert _mem["last"] == {} and _ind.trust(_mem, 0, (("bottom", 2),)) == 1.0     # other aims untouched
assert _ind.aims((("top", 1), ("campaign", 1))) == (("campaign", 1), ("up", 1))
# campaigns (individual.plan): Plurality, first preferences A 36, B 32, T 22, W 9; T's supporters prefer
# B to A. A quarter of B's audience (all who prefer B to A: B's and T's supporters) compromising for B
# brings B close to A, so B recommends compromise for B
_uc = np.array([[1.0, 0.5, 0.3, 0.0]] * 36 + [[0.0, 1.0, 0.5, 0.3]] * 32 + [[0.0, 0.6, 1.0, 0.3]] * 22
               + [[0.3, 0.0, 0.5, 1.0]] * 9)
_sc = _pl.sincere(_uc)
_Fc = _pl.poll_view().features(_sc)
_rc = _ind.Reading(_pl.poll_view(), "fav", _Fc.sum(axis=0), 4, 99, 245, 2.0)
_cu = np.array([[1.0, 0.5, 0.3, 0.0], [0.0, 1.0, 0.5, 0.3], [0.0, 0.6, 1.0, 0.3], [0.3, 0.0, 0.5, 1.0]])
_strat = [_ind.obvious("fav", c, 0) for c in (0, 1, 2)]
_recs, _bal = _ind.plan(_pl, _pl.poll_view(), _uc, _sc, _Fc, _rc, _strat, 0.25, _cu)
assert _recs[1][0] == (("top", 1),) and _recs[1][1][1] > 0, _recs             # B's chance rises
assert (_bal[(("top", 1),)][36:90].argmax(axis=1) == 1).all()       # B's and T's supporters: B
# one rule (individual.answer): a move is made if its value, the gain in expected outcome as a share of the
# voter's range, exceeds the voter's cost; a voter expects a share of their camp to do the same (bloc)
_ua = np.array([[1.0, 0.3, 0.2, 0.0]] * 40 + [[0.0, 1.0, 0.4, 0.2]] * 30 + [[0.0, 0.8, 1.0, 0.2]] * 20
               + [[0.2, 0.0, 0.4, 1.0]] * 9)
assert np.allclose(_ind.bloc(_ua, 0.25)[[0, 40, 70, 90]], [1 + 0.25 * 39, 1 + 0.25 * 29, 1 + 0.25 * 19, 1 + 0.25 * 8])
_sa = _pl.sincere(_ua)
_ra = _ind.Reading(_pl.poll_view(), "fav", _pl.poll_view().features(_sa).sum(axis=0), 4, 99, 245, 2.0)
assert (_ra.A, _ra.B, _ra.T) == (0, 1, 2)
_na, _act = _ind.answer(_pl, _pl.poll_view(), _ua, _sa.copy(), _sa, _ra, threshold=np.zeros(99), followers=0.25)
assert (_na[70:90].argmax(axis=1) == 1).all() and _act[70:90].all()      # T's camp compromises for B
assert (_na[:70] == _sa[:70]).all() and not _act[:70].any()               # A's and B's camps stay
_nb, _ = _ind.answer(_pl, _pl.poll_view(), _ua, _sa.copy(), _sa, _ra, threshold=np.full(99, 0.99), followers=0.25)
assert (_nb == _sa).all()                                                 # a high cost: nobody moves
# chances can be projected past an even race: a candidate whose closeness goes below 0 leads
assert _ind._chances(np.array([-10.0]), np.array([np.inf]), 5.0)[1][0] > 0.9
print("individual voters ok")
# --start previous on another field (run.carry_over): the previous ballots, relabelled, cast again on this
# election's field; a candidate who was not in the previous election (a new clone) gets nothing
import run as _run
_Xc = _run.carry_over(METHODS["Score"], np.array([[5.0, 2.0, 0.0], [0.0, 5.0, 3.0]]),
                      [(0, 0), (1, 0), (2, 0)], [(1, 0), (0, 0), (0, 1)], np.array([0, 1, 2]))
assert _Xc.tolist() == [[2, 5, 0], [5, 0, 0]], _Xc            # B, A, A's clone; C left the race
print("previous field ok")
# Compositions (compose.py, docs/compositions.md): written as compositions, Smith//Score, ESR, MMWV+Score
# and Minimax give exactly the hand-written methods, their polls included
import compose as _cp
_methods_before_compose = set(METHODS)                # restored after the composition tests
_composed_group_before = _methods_mod.COMPOSED_GROUP in _methods_mod.GROUPS
import re as _re
_src = open(_methods_mod.__file__).read().split("\n")         # the "# composed: ..." comments in methods.py
_comps = {}
for _a, _b in zip(_src, _src[1:]):
    _mc, _mm = _re.match(r'\s*# composed: (.+)$', _a), _re.match(r'\s*"([^"]+)": M_\(', _b)
    if _mc and _mm:
        _comps[_mm.group(1)] = _mc.group(1)
assert len(_comps) >= 17, _comps
if "SCR" in METHODS:                               # the add-on, if present: two spellings
    _comps["SCR"] = "(top(1, score) | challenger(top(1, score), margins)) >> runoff(score)"
    _comps["SCR "] = '("Score" | challenger("Score", margins)) >> runoff(score)'   # methods as sets
# built-in methods whose polls are read by another count (methods.POLL): their compositions are polled by
# their own counts, so only the election count is the same
_POLLED_OTHERWISE = {"Soft Minimax-D"}
_rgc = np.random.default_rng(31)
_rgp = np.random.default_rng(32)                                # candidates' positions: their own stream
for _nm, _tx in _comps.items():
    _h, _c = METHODS[_nm.strip()], _cp.composed(_cp.parse(_tx))
    assert _c.ballot == _h.ballot, _nm
    for _t in range(150):
        _C, _nv = int(_rgc.integers(2, 7)), int(_rgc.integers(3, 25))
        _cpos = _rgp.normal(size=(_C, 2))                       # candidates' own preferences (Asset, delegation)
        _methods_mod.set_candidates(_methods_mod.candidate_utilities(
            np.exp(-np.sqrt(((_cpos[:, None] - _cpos[None]) ** 2).sum(-1))), [(i, 0) for i in range(_C)]))
        if _h.ballot == "score":                                                    # many ties
            _Bc = _rgc.integers(0, _methods_mod.MAXS + 1, (_nv, _C)).astype(float)
        elif _h.ballot == "score_run":                                              # round-1 scores, runoff ranking
            _Bc = (_rgc.integers(0, _methods_mod.MAXS + 1, (_nv, _C)) * _C
                   + np.argsort(np.argsort(_rgc.random((_nv, _C)), axis=1), axis=1)).astype(float)
        else:
            _Bc = _h.sincere(_rgc.random((_nv, _C)), _rgc.random(_nv) * 0.5)   # some laziness (truncation)
        assert np.allclose(_h.tally(_Bc), _c.tally(_Bc)), (_nm, _Bc.tolist())
        if _nm not in _POLLED_OTHERWISE:
            assert np.allclose(_h.poll_view().tally(_Bc), _c.poll_view().tally(_Bc)), (_nm, "poll", _Bc.tolist())
_methods_mod.set_candidates(None)
# the canonical spelling: the same composition always has the same name, and reads back as itself
assert _cp.canonical('buck(points)>>normalize>>"score"') == 'buck(points) >> normalize >> "Score"'
for _tx in ['(best(score) | smith) >> "Score"', "best(score - (score - 1))", "best(-(share(score) + 1))",
            'smith >> top(2, score) >> "Score"', "best(score) | smith & top(2, score)"]:
    assert _cp.canonical(_cp.canonical(_tx)) == _cp.canonical(_tx), _tx
# mistakes are caught with the parts' kinds named, and nothing outside the notation runs
for _tx, _msg in [("top(2, smith)", "top needs values, smith is a set"),
                  ('ballots("score") >> top(2, score) >> runoff', "needs two-round ballots"), ("challenger(smith, score)", "challenger needs pairs"),
                  ("best(approvals(0))", "at least 1"), ("best(soft(1.5))", "at most 1"),
                  ("repeat(score)", "repeat takes sets"), ("drop(margins)", "drop needs values"),
                  ('ballots("veto") >> best(firsts)', "firsts needs rankings or rated ballots"),
                  ('normalize >> best(levels)', "best needs values"),
                  ('normalize >> "MJ"', "not available after normalize"),
                  ('max_top >> best(median)', "not available after max_top"),
                  ('ballots("rank") >> zero_bottom >> "Borda"', "zero_bottom needs score ballots"),
                  ("smith >> score", "a composition ends in"),
                  ('__import__("os")', "unknown part"), ('smith >> "Nope"', "unknown method")]:
    try:
        _cp.composed(_cp.parse(_tx))
        raise AssertionError(f"accepted: {_tx}")
    except _cp.CompositionError as _e:
        assert _msg in str(_e), (_tx, str(_e))
# a quoted method after a set reads its totals on the narrower field: Smith//Score's Smith set of two
_Bs = np.array([[5, 4, 0], [5, 4, 0], [0, 5, 4], [4, 0, 5], [4, 5, 0]], float)
assert np.allclose(_cp.composed(_cp.parse('smith >> "Score"')).tally(_Bs), METHODS["Smith//Score"].tally(_Bs))
# the exact fallback: a reading that depends on the field, after a set, from the ballots restricted to the
# field (here Borda among the Smith set, on the induced rankings); the result is counted from the ballots
_cb = _cp.composed(_cp.parse('ballots("rank") >> smith >> "Borda"'))
assert _cb.full is not None
for _t in range(60):
    _C, _nv = int(_rgc.integers(3, 7)), int(_rgc.integers(3, 25))
    _Bb = METHODS["Borda"].sincere(_rgc.random((_nv, _C)), 0.0)
    _g = (_Bb[:, :, None] > _Bb[:, None, :]).sum(axis=0)
    _sm = list(_methods_mod.smith_set(_g - _g.T))
    _Pb = np.zeros(_C)
    _Pb[_sm] = METHODS["Borda"].tally(np.argsort(np.argsort(_Bb[:, _sm], axis=1), axis=1).astype(float))
    assert np.allclose(_cb.tally(_Bb), _Pb), _Bb.tolist()
# ... and the totals and the exact fallback agree wherever both exist
for _tx in ['smith >> "Score"', "top(2, score) >> runoff(score)", 'ballots("rank") >> top(3, score) >> "IRV"',
            'buck(points) >> normalize >> "Score"', 'top(3, score) >> normalize >> top(2, score) >> "STAR"',
            'ballots("rank") >> repeat(drop(firsts))', "repeat(normalize >> drop(score))",
            "btr(score, margins, score)", 'smith >> btr(score, margins + n * diff(share(score)))',
            'ballots("rank") >> repeat(bottom_two(firsts, margins))']:
    _c = _cp.composed(_cp.parse(_tx))
    for _t in range(40):
        _C, _nv = int(_rgc.integers(3, 7)), int(_rgc.integers(3, 25))
        if _c.ballot == "score":
            _Bx = _rgc.integers(0, _methods_mod.MAXS + 1, (_nv, _C)).astype(float)
        elif _c.ballot == "score_run":
            _Bx = (_rgc.integers(0, 6, (_nv, _C)) * _C + np.argsort(np.argsort(_rgc.random((_nv, _C)), 1), 1)).astype(float)
        else:
            _Bx = METHODS["IRV"].sincere(_rgc.random((_nv, _C)), 0.0)
        _sx = {f: _methods_mod.FEATURES[f][0](_Bx).reshape(_nv, -1).astype(float).sum(0).reshape(
            _methods_mod.FEATURES[f][1](_C)) for f in _c.feats}
        _sx = {k: (v if v.shape else float(v)) for k, v in _sx.items()}
        assert np.allclose(_cp.evaluate(_c.composition, _sx, _C, _c.ballot),
                           _cp.evaluate(_c.composition, _sx, _C, _c.ballot, B=_Bx, exact=True)), (_tx, _Bx.tolist())
# firsts and lasts with a tie rule (methods.ends_feature): totals and the exact fallback agree, also on
# score ballots and on rankings with ties; the rules differ where the ballots tie at the top
for _tx in ['btr(firsts, margins)', 'btr(firsts(ties="whole"), margins)', 'repeat(drop(firsts(ties="none")))',
            'ballots("weak") >> repeat(drop(firsts(ties="split")))', 'ballots("rank") >> repeat(drop(reverse(lasts)))',
            'ballots("weak") >> repeat(drop(reverse(lasts(ties="whole"))))']:
    _c = _cp.composed(_cp.parse(_tx))
    for _t in range(30):
        _C, _nv = int(_rgc.integers(3, 6)), int(_rgc.integers(3, 20))
        _Bx = (_rgc.integers(0, _methods_mod.MAXS + 1, (_nv, _C)) if _c.ballot == "score" else
               _rgc.integers(0, 3, (_nv, _C)) if _c.ballot == "weak" else
               np.argsort(np.argsort(_rgc.random((_nv, _C)), 1), 1)).astype(float)
        _sx = {f: _methods_mod.FEATURES[f][0](_Bx).reshape(_nv, -1).astype(float).sum(0).reshape(
            _methods_mod.FEATURES[f][1](_C)) for f in _c.feats}
        _sx = {k: (v if v.shape else float(v)) for k, v in _sx.items()}
        assert np.allclose(_cp.evaluate(_c.composition, _sx, _C, _c.ballot),
                           _cp.evaluate(_c.composition, _sx, _C, _c.ballot, B=_Bx, exact=True)), (_tx, _Bx.tolist())
_Bt3 = np.array([[5, 5, 0], [5, 0, 0], [0, 5, 0], [0, 0, 5]], float)       # score ballots, the first tied at the top
for _ties, _want in (("split", [1.5, 1.5, 1]), ("whole", [2, 2, 1]), ("none", [1, 1, 1])):
    _f = _methods_mod.ends_feature("top", _ties, "never")
    assert np.allclose(_methods_mod.FEATURES[_f][0](_Bt3).sum(0).reshape(8, 3)[7], _want), _ties
assert _methods_mod.ends_feature("top", "whole", "lone") == "firsts_eq"   # the built-in readings are the same function
# orders, sets and conversions: written as compositions, the built-in methods they amount to
_Br = METHODS["IRV"].sincere(_rgc.random((31, 5)), 0.0)
for _tx, _nm in (('ballots("rank") >> best(order(margins, "schulze"))', "Schulze"),
                 ('ballots("rank") >> best(order(margins, "minimax"))', "Minimax"),
                 ('ballots("rank") >> best(order(margins, "ranked pairs"))', "Ranked pairs"),
                 ('ballots("rank") >> best(wins(margins))', "Copeland"),
                 ('best(order(member(smith), score))', "Smith//Score"),
                 ('best(rank(score))', "Score")):
    _Bu = _Br if _tx.startswith("ballots") else _rgc.integers(0, 6, (31, 5)).astype(float)
    assert np.allclose(_cp.composed(_cp.parse(_tx)).tally(_Bu), METHODS[_nm].tally(_Bu)), _tx
_pc = np.array([[0, 3, -1], [-3, 0, 5], [1, -5, 0]], float)           # a cycle: A > B 3, B > C 5, C > A 1
assert np.allclose(_cp.PAIR_ORDERS["schulze"](_pc), [2, 1, 0]) and np.allclose(_cp.PAIR_ORDERS["ranked pairs"](_pc), [2, 1, 0])
assert np.allclose(_cp.PAIR_ORDERS["minimax"](_pc), [-1, -3, -5]) and np.allclose(_cp.PAIR_ORDERS["copeland"](_pc), [1, 1, 1])
assert np.allclose(_cp._lex([np.array([1, 1, 0.]), np.array([2, 3, 9.])]), [-1, 0, -2])
_Bs3 = np.array([[5, 4, 0], [0, 5, 4], [4, 0, 5], [5, 0, 0]], float)     # A wins on score, B and C tie
for _tx, _want in (('field - top(1, score)', [0, .5, .5]), ('~top(1, score)', [0, .5, .5]),
                   ('smith - top(1, score) | top(1, score)', [1 / 3] * 3), ('best(reverse(score))', [0, .5, .5])):
    assert np.allclose(_cp.composed(_cp.parse(_tx)).tally(_Bs3), _want), (_tx, _cp.composed(_cp.parse(_tx)).tally(_Bs3))
print("orders and sets ok")
# a method used as a set: the set of its winner; on two-round ballots a method of the first round's type
# counts the round-1 marks (here DMS and ESR on the round-1 scores, then a runoff)
_cq = _cp.composed(_cp.parse('("DMS" | "ESR") >> runoff(score)'))
assert _cq.ballot == "score_run" and "r1_levels" in _cq.feats
for _t in range(60):                               # against the two winners on the round-1 scores, then a runoff
    _C, _nv = int(_rgc.integers(2, 6)), int(_rgc.integers(3, 20))
    _Bq = (_rgc.integers(0, 6, (_nv, _C)) * _C + np.argsort(np.argsort(_rgc.random((_nv, _C)), 1), 1)).astype(float)
    _S1, _R = np.floor_divide(_Bq, _C), np.mod(_Bq, _C)
    _Mr = (_R[:, :, None] > _R[:, None, :]).sum(0) - (_R[:, :, None] > _R[:, None, :]).sum(0).T
    _Pq = np.zeros(_C)
    for _a, _wa in enumerate(METHODS["DMS"].tally(_S1)):
        for _b, _wb in enumerate(METHODS["ESR"].tally(_S1)):
            if _wa * _wb > 0:
                if _a == _b:
                    _Pq[_a] += _wa * _wb
                else:
                    _methods_mod.runoff(_Pq, _Mr, _a, _b, _wa * _wb, tiebreak=_S1.sum(0))
    assert np.allclose(_cq.tally(_Bq), _Pq), _Bq.tolist()
# Random ballot: a ballot drawn at random, a candidate in proportion to its scores; as a composition part it
# works on any ballot type, on rankings by first preferences among the field
_Brb = np.array([[5, 3, 0], [0, 5, 5], [2, 0, 0.0]])
assert np.allclose(METHODS["Random ballot"].tally(_Brb), np.array([1.625, 0.875, 0.5]) / 3)
assert np.allclose(_cp.composed(_cp.parse("random_ballot")).tally(_Brb), METHODS["Random ballot"].tally(_Brb))
assert np.allclose(_cp.composed(_cp.parse('buck(points) >> "Random ballot"')).tally(_Brb),
                   _cp.composed(_cp.parse("buck(points) >> random_ballot")).tally(_Brb))
_Rrb = np.array([[2, 1, 0], [0, 2, 1], [1, 0, 2], [2, 0, 1.0]])     # strict rankings, A beats B and C
_crb = _cp.composed(_cp.parse('ballots("rank") >> top(2, firsts) >> random_ballot'))
assert np.allclose(_crb.tally(_Rrb), [0.625, 0.125, 0.25]), _crb.tally(_Rrb)   # {A, B}: A 3/4; {A, C}: half each
# soft margins for any fraction: 0.2 and 0.4 are the lab's features, another gets its feature on first use
_c3 = _cp.composed(_cp.parse("best(-worst(soft(.3)))"))
assert _c3.feats == ("soft30",) and _cp.canonical("best(-worst(soft(.3)))") == "best(-worst(soft(0.3)))"
assert np.allclose(_c3.tally(np.array([[5, 3, 0], [0, 5, 4], [3, 0, 5.0]])), [0, 0, 1])
# top(k, ...) branches on a tie at the k-th place: A 10, B and C 5 each -> {A, B} or {A, C}, half each
_st = _cp.State({"sum": np.array([10.0, 5.0, 5.0])}, [0, 1, 2], None, 3, False, "score")
assert sorted(map(tuple, (f for _, f, _m in _cp.top(2, _cp.score).branches(_st, {})))) == [(0, 1), (0, 2)]
# selection: a composition named in --methods is registered under its canonical name, with a group and a
# safe file name
_sel = select(['smith>>"Score"', "Score"])
assert 'smith >> "Score"' in _sel and _methods_mod.group_of('smith >> "Score"') == "rated"
assert _methods_mod.group_of("best(share(score) - worst(wv) / n)") == "composed"
assert _methods_mod.file_name('smith >> "Score"').startswith("smith-Score-")
# in an add-on, a composition is a method like any other (a temporary add-on folder)
import tempfile as _tf, os as _os
with _tf.TemporaryDirectory() as _d:
    with open(_os.path.join(_d, "mine.py"), "w") as _f:
        _f.write('from compose import composed, smith\nMETHODS = {"My Smith//Score": composed(smith >> "Score")}\n')
    _methods_mod._load_addons(_d)
assert np.allclose(METHODS["My Smith//Score"].tally(_Bs), METHODS["Smith//Score"].tally(_Bs))
# the method list as before: only the methods these tests added go (not those of the add-ons in addons/)
for _k in [k for k in list(METHODS) if k not in _methods_before_compose]:
    METHODS.pop(_k); _methods_mod.ADDONS.pop(_k, None)
    for _g in _methods_mod.GROUPS.values():
        if _k in _g:
            _g.remove(_k)
if not _composed_group_before:
    _methods_mod.GROUPS.pop(_methods_mod.COMPOSED_GROUP, None)
print("compositions ok")
# Laziness in the runoff of two-round ballots: a lazy voter who cares only about A and B ranks just
# them in the runoff part, so a runoff between C and D gets no vote from them
from ballots import fav_run_ballots as _frb
_uz = np.array([[1.0, 0.9, 0.2, 0.1, 0.0]])
_bz = _frb(_uz, 0.5)
assert _bz.tolist() == [[9, 3, 0, 0, 0]], _bz
_Rz = np.mod(_bz, 5)
assert _Rz[0, 2] == _Rz[0, 3]                                       # C and D tied: no vote between them
# push-over for two-round ballots: support X in round 1 too, the runoff ranking sincere
from ballots import BALLOTS as _BLp
_ug = np.array([1.0, 0.6, 0.3, 0.0])
_pf = _BLp["fav_run"].pushover(_ug, 0, 1, 3)
assert (_pf >= 4).tolist() == [False, False, False, True] and np.mod(_pf, 4).tolist() == [3, 2, 1, 0]
assert (_BLp["app_run"].pushover(_ug, 1, 0, 3) >= 4).tolist() == [True, True, False, True]
assert _BLp["rank"].pushover(_ug, 1, 0, 3).tolist() == [0, 2, 1, 3]                 # X first, A second, Bo last
assert all(_b.pushover is not None for _n, _b in _BLp.items() if _n != "veto")      # every format but veto
print("lazy runoff ok")

# Maximal lottery (metrics.maximal_lottery): the Condorcet winner when there is one; in a cycle
# A>B by 1, B>C by 3, C>A by 5 the lottery (3, 5, 1) / 9, which no candidate beats in expectation
from metrics import maximal_lottery
assert np.allclose(maximal_lottery(np.array([[0, 2, 1], [-2, 0, 3], [-1, -3, 0]], float)), [1, 0, 0])
_Mc = np.array([[0, 1, -5], [-1, 0, 3], [5, -3, 0]], float)
assert np.allclose(maximal_lottery(_Mc), np.array([3, 5, 1]) / 9)
_rg = np.random.default_rng(8)
for _ in range(30):
    _ur = _rg.random((_rg.integers(4, 40), _rg.integers(2, 8)))
    _gt = (_ur[:, :, None] > _ur[:, None, :]).sum(0)
    _Mr = (_gt - _gt.T).astype(float)
    _pr = maximal_lottery(_Mr)
    assert abs(_pr.sum() - 1) < 1e-9 and _pr.min() >= 0 and (_pr @ _Mr).min() > -1e-7
print("maximal lottery ok")
# smooth lottery (metrics.smooth_lottery): two candidates follow the logistic curve; the solution satisfies its
# own equation, whatever the size; very sharp it is the maximal lottery; it never jumps
from metrics import smooth_lottery as _sl, lottery_margins as _lm, margins as _mar
_m2 = np.array([[0, 0.1], [-0.1, 0]])
assert np.allclose(_sl(_m2, 99), [1 / (1 + np.exp(-1.7 * np.sqrt(99) * 0.1)), 1 / (1 + np.exp(1.7 * np.sqrt(99) * 0.1))])
_rs = np.random.default_rng(12)
for _C in (3, 6, 10):
    for _n in (1, 9, 99, 10001):
        _Ms = _rs.uniform(-1, 1, (50, _C, _C))
        _Ms = (_Ms - _Ms.transpose(0, 2, 1)) / 2
        _ps = _sl(_Ms, _n)
        _zs = 1.7 * np.sqrt(_n) * np.einsum("kab,kb->ka", _Ms, _ps)
        _qs = np.exp(_zs - _zs.max(1, keepdims=True))
        assert np.allclose(_ps, _qs / _qs.sum(1, keepdims=True), atol=1e-7)
        assert np.allclose(_ps[7], _sl(_Ms[7], _n), atol=1e-7)                  # many at once or one: the same
_Mc = np.array([[0, 0.20, -0.04], [-0.20, 0, 0.10], [0.04, -0.10, 0]])            # a cycle
assert np.allclose(_sl(_Mc, 1e8), maximal_lottery(_Mc), atol=1e-3)
_path = []                                             # C's lead over A falls from 4 to -4 points: A becomes
for _x in np.linspace(0.04, -0.04, 81):                # the Condorcet winner halfway
    _Mx = _Mc.copy()
    _Mx[2, 0], _Mx[0, 2] = _x, -_x
    _v = _Mx @ _sl(_Mx, 99)
    _path.append(_v.max() - _v)
assert np.abs(np.diff(_path, axis=0)).max() < 0.003    # a tenth of a point of margin moves no value by more
_wide = np.array([[1.0, 0.5, 0.0]] * 80 + [[0.0, 1.0, 0.5]] * 20)                  # A beats both by 60
assert np.allclose(_lm(_wide), _mar(_wide)[:, 0], atol=1e-3)       # a clear winner: everyone's margin against them
print("smooth lottery ok")
# Further reference points (metrics.reference_points): the candidate nearest the centre of the voters
from metrics import reference_points
_u3 = np.array([[1.0, 0.5, 0.0]] * 3 + [[0.0, 1.0, 0.5]] * 2, float)
_m3 = lottery_margins(_u3)
_pos = np.array([[0.0], [0.0], [0.0], [1.0], [1.0]])
_cpos = np.array([[0.0], [1.0], [2.0]])
_rp = reference_points(_u3, _m3, _pos, _cpos)
_U3 = _u3.sum(axis=0)
assert abs(_rp["U_median"] - _U3[0]) < 1e-12 and abs(_rp["U_mean"] - _U3[0]) < 1e-12      # centre at 0.4: nearest A
print("reference points ok")
# CW else Score loser and CL else Score winner (references, tests of the measures): A beats B and C,
# C loses to both; in a cycle A>B>C>A there is neither, so the Score loser C or the Score winner A
_s = {"sum": np.array([10.0, 8.0, 3.0]), "gt": np.array([[0, 3, 4], [2, 0, 5], [1, 0, 0]])}
check("CW else Score loser, with a Condorcet winner", _methods_mod.d_cw_else_score_loser(_s), [1, 0, 0])
check("CL else Score winner, with a Condorcet loser", _methods_mod.d_cl_else_score_winner(_s), [0, 0, 1])
_s["gt"] = np.array([[0, 3, 1], [2, 0, 4], [4, 1, 0]])
check("CW else Score loser, in a cycle", _methods_mod.d_cw_else_score_loser(_s), [0, 0, 1])
check("CL else Score winner, in a cycle", _methods_mod.d_cl_else_score_winner(_s), [1, 0, 0])

# Truncated rankings (unranked = 0, tied last) and laziness
import methods as _mm
from strategy.groups import mutate as _mutate
Bt = np.array([[0, 0, 2]] * 3 + [[2, 1, 0]] * 4 + [[1, 2, 0]] * 4, dtype=float)   # 3 bullet votes for C
check("IRV: bullet ballots are exhausted once their candidate is out", METHODS["IRV"].tally(Bt), [0.5, 0.5, 0])
check("ER-IRV: the same with level-0 ties", METHODS["ER-IRV"].tally(Bt), [0.5, 0.5, 0])
assert np.allclose(METHODS["Borda"].features(np.array([[3., 0, 0, 0]])), [[3, 0, 0, 0]])   # unranked: 0 points
assert np.allclose(_mm.FEATURES["dowdall"][0](np.array([[3., 0, 0, 0], [3., 2, 1, 0]])),
                   [[12, 0, 0, 0], [12, 6, 4, 3]])                                          # unranked: 0 (lcm 12)
L = _mm.FEATURES["lasts"][0](np.array([[3., 0, 0, 0]])).reshape(16, 4)
assert np.allclose(L[15], [0, 1 / 3, 1 / 3, 1 / 3])                                         # Coombs: last place shared
FS = _mm.FEATURES["firstsecond"][0](np.array([[3., 0, 0, 0], [3., 2, 0, 0]])).reshape(2, 4, 4)
assert FS[0, 0, 0] == 1 and FS[1, 0, 1] == 1                                                 # bullet: no second preference
import ballots as _bl
ul = np.array([[1.0, 0.6, 0.3, 0.0]])
assert np.allclose(_bl.lazy_rank_ballots(ul, 0.0), [[3, 2, 1, 0]])
assert np.allclose(_bl.lazy_rank_ballots(ul, 0.5), [[3, 2, 0, 0]])
assert np.allclose(_bl.lazy_rank_ballots(ul, 1.0), [[3, 0, 0, 0]])
assert np.allclose(_bl.lazy_rank_ballots(ul, 0.3), [[3, 2, 1, 0]])                           # all but one = full ranking
_mm.set_lazy(1.0)
assert np.allclose(METHODS["IRV"].sincere(ul), [[3, 0, 0, 0]])
assert np.allclose(METHODS["MDDA"].sincere(ul), [[1, 0, 0, 0]])                                # trunc: lazy cuts further
assert np.allclose(METHODS["Inverse-IRV"].sincere(ul), [[0, 1, 2, 3]])                         # inverse: never lazy
assert np.allclose(METHODS["Approval"].sincere(ul), [[1, 0, 0, 0]])                            # bullet approval
assert np.allclose(METHODS["Score"].sincere(ul), [[5, 0, 0, 0]])                               # others blank = 0
assert np.allclose(METHODS["MCA"].sincere(ul), [[2, 0, 0, 0]])
assert np.allclose(METHODS["Inverse-Approval"].sincere(ul), [[0, 0, 1, 1]])                   # inverse: never lazy
for name in METHODS:                                                                           # lazy honest ballots never reverse
    m = METHODS[name]
    uu = r.random((20, 5))
    if sincerity_defined(name):
        assert np.allclose(sincerity(m, m.sincere(uu), uu), 1), name
_mm.set_lazy(0.0)
rg = np.random.default_rng(3)
b = np.array([4., 3, 2, 1, 0])
for _ in range(300):                                                                           # mutations stay valid rankings
    b = _mutate(b, "rank", rg)
    pos = np.sort(b[b > 0])[::-1]
    assert np.allclose(pos, np.arange(4, 4 - len(pos), -1)) and 1 <= len(pos) <= 4
# per-voter laziness: each row with its own cut, the same as that row alone with that cut
_ul = np.random.default_rng(14).random((6, 5))
_cuts = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
from ballots import BALLOTS as _BL
for _bt, _b in _BL.items():
    if _b.lazy:
        _all = _b.sincere(_ul, _cuts)
        for _i, _c in enumerate(_cuts):
            assert np.array_equal(_all[_i], _b.sincere(_ul[_i:_i + 1], _c)[0]), (_bt, _i)
_mm.set_voter_lazy(_cuts)
assert np.array_equal(METHODS["IRV"].sincere(_ul), _BL["rank"].sincere(_ul, _cuts))
try:
    METHODS["IRV"].sincere(_ul[:2])
    raise AssertionError("per-voter laziness with the wrong number of rows must fail")
except ValueError:
    pass
assert abs(_mm.lazy_of(np.array([1, 2])) - 0.3) < 1e-12
_mm.set_voter_lazy(None)
print("truncated rankings and laziness ok")

# Ballot types (ballots.py, also those from add-ons): every entry is complete and consistent
from ballots import BALLOTS as _BT
from strategy import worst_reversal as _wr, implied_values as _iv
from strategy.groups import exaggerations as _ex
_rb = np.random.default_rng(11)
for _name, _b in _BT.items():
    for C in (2, 3, 5):
        _u = _rb.random((30, C))
        _m = Method(_name, d_minimax)                       # any decide: only the ballot type matters here
        _B = _m.sincere(_u)
        assert _B.shape == _u.shape, _name
        _v = _iv(_m, _B)
        assert _v.min() >= -1e-9 and _v.max() <= 1 + 1e-9, _name                 # implied values on 0..1
        assert (_wr(_m, _u) >= -1e-9).all(), _name
        for _row in _B[:5]:
            _x = _b.mutate(_row.copy(), _rb)
            assert _x.shape == _row.shape, _name
        for _x in _ex(_name, _u[:4].sum(axis=0), 0, 1):
            assert _x.shape == (C,), _name
print(f"ballot types ok: {', '.join(_BT)}")

# Method settings (methods.SETTINGS): a method may fix the score range for itself (named Name-X);
# every other method follows the run's range (--max-score)
_u = np.random.default_rng(5).random((40, 4))
for _g in (5, 10):
    _mm.set_max_score(_g)
    for _n, _m in METHODS.items():
        if _m.ballot == "score" and not _m.settings and not _m.inverse:
            assert _m.sincere(_u).max() == _g, _n                         # base methods: the run's range
    for _n, _m in METHODS.items():
        if (_m.settings or {}).get("max_score") is not None:
            assert _n.endswith(f"-{_m.settings['max_score']}"), f"{_n}: a fixed range is named Name-X"
_mm.set_max_score(5)
METHODS["Score-10"] = Method("score", _mm.d_sum, ("sum",), settings={"max_score": 10})
assert METHODS["Score-10"].sincere(_u).max() == 10 and _mm.MAXS == 5           # own range, then back
_jp = _p(seed=4, search=3)
_fixed = one_election({"sc": Scenario(n_voters=21, n_cands=4), "p": {**_jp, "max_score": 5}, "e": 0, "rounds": [1, 2],
                       "names": ["Score-10", "STAR"]})
_glob = one_election({"sc": Scenario(n_voters=21, n_cands=4), "p": {**_jp, "max_score": 10}, "e": 0, "rounds": [1, 2],
                      "names": ["Score"]})
_strip = lambda rows, n: [{k: v for k, v in r.items() if k not in ("method", "Ur_cands")} for r in rows if r["method"] == n]   # Ur_cands: rounded to the run's range
assert _strip(_fixed, "Score-10") == _strip(_glob, "Score")      # Score-10 at --max-score 5 = Score at --max-score 10
_mm.set_max_score(5)                                             # one_election sets the run's range
del METHODS["Score-10"]
print("method settings ok")

# The max-score set (COMPARISONS): exactly the methods whose sincere ballots change with the range
_by = {}
for _g in (5, 9):
    _mm.set_max_score(_g)
    _by[_g] = {_n: _m.sincere(_u) for _n, _m in METHODS.items()}
_mm.set_max_score(5)
_moves = sorted(_n for _n in METHODS if not np.array_equal(_by[5][_n], _by[9][_n]))
assert _moves == sorted(_mm.COMPARISONS["max-score"]), \
    f"max-score set and range dependence differ: {set(_moves) ^ set(_mm.COMPARISONS['max-score'])}"
assert {"Score", "STAR", "Score runoff", "BTR-score"} <= set(_moves) and not {"MCA", "321", "IRV", "Approval"} & set(_moves)
print(f"max-score set ok ({len(_moves)} methods)")

# Electorate models (models.py)
import models as _md
_sk = Scenario(n_voters=51, n_cands=5, model="ks")
for _e in range(20):
    _el = _md.draw_electorate(_sk, np.random.default_rng([3, _e]))
    assert _el.u.shape == (51, 5) and (_el.u > 0).all() and (_el.u <= 1).all()
    assert np.allclose(np.linalg.norm(_el.voter_weights, axis=1), 1)            # weights normalised per person
    assert _el.voters.shape[1] == _el.voter_weights.shape[1] == _el.cands.shape[1]
# nested electorates: the first 49 voters of 199 are the electorate of 49, and the candidates do not depend on
# the number of voters (nor, except in the ks models, the voters on the number of candidates)
for _mn in ("noise", "clusters", "field", "ks", "ks-quinn"):
    _x = _md.draw_electorate(Scenario(n_voters=49, n_cands=6, model=_mn), np.random.default_rng([5, 1]))
    _y = _md.draw_electorate(Scenario(n_voters=199, n_cands=6, model=_mn), np.random.default_rng([5, 1]))
    _z = _md.draw_electorate(Scenario(n_voters=49, n_cands=9, model=_mn), np.random.default_rng([5, 1]))
    assert np.allclose(_x.voters, _y.voters[:49]) and np.allclose(_x.cands, _y.cands), _mn
    assert np.allclose(_x.cands, _z.cands[:6]), _mn
    assert _mn.startswith("ks") or np.allclose(_x.voters, _z.voters), _mn
# candidates who vote (--cands-vote 1): the candidates are the first voters, and the voters depend on neither
# count of candidates; a candidate's preferences are their own row as a voter (nomination.cand_prefs)
from nomination import cand_prefs as _cpf
for _mn in ("noise", "clusters", "field", "ks", "ks-quinn"):
    _x = _md.draw_electorate(Scenario(n_voters=49, n_cands=5, model=_mn, cands_vote=1), np.random.default_rng([5, 1]))
    _y = _md.draw_electorate(Scenario(n_voters=99, n_cands=10, model=_mn, cands_vote=1), np.random.default_rng([5, 1]))
    assert np.allclose(_x.voters, _y.voters[:49]) and np.allclose(_x.cands, _y.cands[:5]), _mn
    assert np.allclose(_y.cands, _y.voters[:10]) and np.allclose(_y.u[np.arange(10), np.arange(10)], 1), _mn
    assert np.allclose(_cpf(_y.cands, 0.7, _y.cand_weights), _y.u[:10]), _mn
try:
    _md.draw_electorate(Scenario(cands_vote=1, n_voters=3, n_cands=4), np.random.default_rng(1))
    raise AssertionError("accepted more candidates than voters")
except ValueError:
    pass
# bias by who stands (models.standing): on a Gaussian electorate the exponential tilt gives candidates
# shifted by `shift` SDs and scaled by `dispersion`; nested in the number of candidates
_G = np.random.default_rng(8).normal(size=(200000, 3))
_dr = np.random.default_rng(9).random(len(_G))
for _s, _d in ((1.0, 0.5), (1.0, -1.0), (0.6, 0.0), (0.6, 0.4)):
    _i = _md.standing(_G, 3000, _s, _d, _dr)
    assert len(_i) == 3000 and len(set(_i.tolist())) == 3000
    assert abs(_G[_i, 0].mean() - _d) < 0.06, (_s, _d, _G[_i, 0].mean())
    assert abs(_G[_i, 1].std() - _s) < 0.06 * _s, (_s, _d, _G[_i, 1].std())
    assert np.array_equal(_md.standing(_G, 2000, _s, _d, _dr), _i[:2000])
# spreading out is cut off at STAND_SPREAD SDs: wider than the voters, but less than asked
_w = [_G[_md.standing(_G, 3000, _s, 0.0, _dr), 1].std() for _s in (1.5, 2.0)]
assert 1.2 < _w[0] < _w[1] < 2.0, _w
assert np.array_equal(_md.standing(_G[:50], 6, 1.0, 0.0, _dr[:50]), np.arange(6))       # unbiased: the first voters
_f = _md.standing(_G[:20], 6, 0.3, 0.0, _dr[:20])                                       # too few stand: filled
assert len(_f) == 6 and len(set(_f.tolist())) == 6
_a = _md.draw_electorate(_sk, np.random.default_rng([3, 0])).u
assert np.array_equal(_a, _md.draw_electorate(_sk, np.random.default_rng([3, 0])).u)   # reproducible
# ks parameters do not touch the clusters model
_c1 = _md.draw_electorate(Scenario(n_voters=21, n_cands=4, model="clusters"), np.random.default_rng(9)).u
_c2 = _md.draw_electorate(Scenario(n_voters=21, n_cands=4, model="clusters", ks_alpha=5.0, ks_cut=0.5),
                          np.random.default_rng(9)).u
assert np.array_equal(_c1, _c2)
# faction alpha: tiny -> (almost) one faction, every person close to it; huge -> everyone on their own
def _spread(alpha):
    el = _md.draw_electorate(Scenario(n_voters=201, n_cands=3, model="ks", ks_alpha=alpha), np.random.default_rng(4))
    return el.voters.std(axis=0).mean()
assert _spread(1e-6) < _spread(1e6)
# ks_shared: the same factions in every bundle; without it, factions differ between bundles
for _sh in (0, 1):
    _f = []
    for _e in range(10):
        _f += [_md._ks_structure(Scenario(n_voters=51, n_cands=4, model="ks", ks_shared=_sh), np.random.default_rng([6, _e]))[2]]
    _same = [all(np.array_equal(fs[0], x) for x in fs[1:]) for fs in _f if len(fs) > 1]
    assert _same and (all(_same) if _sh else not all(_same)), _sh
# ks-quinn: one offset per person and bundle, so two members of a faction differ by the same amount on
# every dimension of that bundle; in ks they do not
for _q, _expect in ((True, True), (False, False)):
    _hits = []
    for _e in range(30):
        _pos, _, _facs, _bund = _md._ks_structure(Scenario(n_voters=51, n_cands=4, model="ks"),
                                                  np.random.default_rng([8, _e]), quinn=_q)
        _start = 0
        for _fac, _k in zip(_facs, _bund):
            if _k >= 2:
                _i, _j = np.flatnonzero(_fac == np.bincount(_fac).argmax())[:2]
                _d = _pos[_i, _start:_start + _k] - _pos[_j, _start:_start + _k]
                _hits.append(bool(np.allclose(_d, _d[0])))
            _start += _k
    assert _hits and all(_h == _expect for _h in _hits), _q
print("electorate models ok")

# Sweep order of parameter values (analyze.param_order): numbers by value, words in their listed order
from analyze import param_order as _po
assert sorted(["ks", "clusters"], key=lambda v: _po("model", v)) == ["clusters", "ks"]
assert sorted(["10", "5", "1"], key=lambda v: _po("search", v)) == ["1", "5", "10"]
assert sorted(["previous", "honest"], key=lambda v: _po("start", v)) == ["honest", "previous"]
print("parameter order ok")

# Space from approval ballots (show_electorates.sav_space): candidates on a line give one dominant
# dimension; candidates on a circle give two equal ones
import show_electorates as _se
_r = np.random.default_rng(12)
_x = _r.normal(0, 1, (4000, 1))
_line = np.linspace(-1.5, 1.5, 7)[None, :]
_A = (_r.random((4000, 7)) < np.exp(-0.5 * (_x - _line) ** 2)).astype(float)
_sh, _npos, _zero = _se.sav_space(_A)
assert _sh[0] > 0.6 and _zero == 0, _sh
_ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
_cand = np.c_[np.cos(_ang), np.sin(_ang)]
_v = _r.normal(0, 1, (6000, 2))
_d2 = ((_v[:, None, :] - _cand[None]) ** 2).sum(axis=2)
_sh, _, _ = _se.sav_space((_r.random(_d2.shape) < np.exp(-0.7 * _d2)).astype(float))
assert abs(_sh[0] - _sh[1]) < 0.1 and _sh[:2].sum() > 0.6, _sh
print("space from approval ballots ok")
# show_electorates.stats with negative utilities (--utility linear): no favourite ÷ least liked ratio,
# the utilities stretched per voter instead (0..1, one 0 and one 1 per voter)
_st = _se.stats(_se.draw_electorate(Scenario(n_voters=21, n_cands=4, utility="linear"), np.random.default_rng([1, 0])))
assert _st["fav_ratio"] is None and _st["stretched"].min() == 0 and abs(_st["stretched"].max() - 1) < 1e-12
assert _se.stats(_se.draw_electorate(Scenario(n_voters=21, n_cands=4), np.random.default_rng([1, 0])))["fav_ratio"] is not None
print("electorate summary, linear utility ok")

# clusters model options: salience per cluster leaves positions unchanged and adds weights (mean square 1,
# shared within a cluster); fixed total variance scales positions by one factor
_b = Scenario(n_voters=41, n_cands=4, model="clusters", dims=6, n_clusters=3, zipf=0, salience="none",
              salience_exponent=1.0, fixed_variance=0)
_e0 = _md.draw_electorate(_b, np.random.default_rng(21))
_e1 = _md.draw_electorate(Scenario(**{**_b.__dict__, "salience": "cluster"}), np.random.default_rng(21))
assert np.array_equal(_e0.voters, _e1.voters) and _e0.voter_weights is None
assert np.allclose((_e1.voter_weights ** 2).mean(axis=1), 1)
assert len({tuple(np.round(w, 9)) for w in _e1.voter_weights}) <= 3                    # one weighting per cluster
assert sorted(np.round(_e1.voter_weights[0] / _e1.voter_weights[0].max(), 6)) == sorted(np.round(1 / np.arange(1, 7), 6))
_e2 = _md.draw_electorate(Scenario(**{**_b.__dict__, "fixed_variance": 1}), np.random.default_rng(21))
assert np.allclose(_e2.voters, _e0.voters * np.sqrt(np.pi ** 2 / 6 / 6))
_e3 = _md.draw_electorate(Scenario(**{**_b.__dict__, "salience": "cluster", "salience_exponent": 0.0}),
                          np.random.default_rng(21))
assert np.allclose(_e3.voter_weights, 1) and np.allclose(_e3.u, _e0.u)            # exponent 0: all alike = none
print("clusters options ok")

# field model: reproducible, positive utilities, fixed total variance; large saturation pushes each issue
# towards two camps; the salience field gives per-person weights with mean square 1
_sf = Scenario(n_voters=301, n_cands=5, dims=8, model="field")
_f1 = _md.draw_electorate(_sf, np.random.default_rng(31))
assert np.array_equal(_f1.u, _md.draw_electorate(_sf, np.random.default_rng(31)).u)
assert (_f1.u > 0).all() and _f1.voter_weights is None
assert abs((_f1.voters ** 2).mean() * 8 - np.pi ** 2 / 6) < 0.15
def _bimodal(k):
    v = _md.draw_electorate(Scenario(**{**_sf.__dict__, "field_kappa": k}), np.random.default_rng(31)).voters
    v = v / np.abs(v).max()
    return np.mean(np.abs(v) > 0.8)
assert _bimodal(20.0) > 0.8 > 0.3 > _bimodal(0.3)
_f2 = _md.draw_electorate(Scenario(**{**_sf.__dict__, "field_salience": 1.0}), np.random.default_rng(31))
assert np.allclose((_f2.voter_weights ** 2).mean(axis=1), 1)
print("field model ok")

# noise model: reproducible, positive utilities, distinct people, total variance pi^2/6; strength 0 is a
# Gaussian blob (variance spread evenly over the dimensions), a high strength concentrates it on fewer directions
_sn = Scenario(n_voters=301, n_cands=5, dims=6, model="noise", cands_vote=0)   # candidates apart: distinct people
_n1 = _md.draw_electorate(_sn, np.random.default_rng(41))
assert np.array_equal(_n1.u, _md.draw_electorate(_sn, np.random.default_rng(41)).u)
assert (_n1.u > 0).all() and _n1.voter_weights is None
_people = np.vstack([_n1.voters, _n1.cands])
assert len(np.unique(_people.round(9), axis=0)) >= len(_people) - 3
assert abs((_people ** 2).sum(axis=1).mean() - np.pi ** 2 / 6) < 0.4
def _pc2(strength):
    out = []
    for e in range(10):
        v = _md.draw_electorate(Scenario(**{**_sn.__dict__, "noise_strength": strength}), np.random.default_rng([42, e])).voters
        ev = np.sort(np.linalg.eigvalsh(np.cov(v.T)))[::-1]
        out.append(ev[:2].sum() / ev.sum())
    return np.median(out)
assert _pc2(0.0) < 0.5 < _pc2(8.0), (_pc2(0.0), _pc2(8.0))
print("noise model ok")

# Renamed methods and groups: old names lead to existing current ones, in selection and in analysis
for _old in _mm.RENAMED:
    assert _mm.current_name(_old) in METHODS, _old
    assert _mm.select([_old]) == [_mm.current_name(_old)], _old
for _old in _mm.RENAMED_GROUPS:
    assert _mm.select([_old]) == _mm.select([_mm.current_name(_old, _mm.RENAMED_GROUPS)]), _old
assert _mm.current_name("IRV") == "IRV"
import analyze as _an, csv as _csv, tempfile as _tf, os as _os
with open(_os.path.join(_LAB, "tools", "regression.csv"), newline="") as _f:
    _old_rows = [r for r in _csv.DictReader(_f) if r["method"] == "TTR"]
for r in _old_rows:
    r["method"] = "Top-two runoff"                                     # as a run from before 2026-10-07
    for _k in ("SL", "SL_best", "SL_rb", "SL_cands"):                  # a reference file from before the SLE axis
        r.setdefault(_k, r[_k.replace("SL", "WM")])
with _tf.TemporaryDirectory() as _d:
    _p = _os.path.join(_d, "elections.csv")
    with open(_p, "w", newline="") as _f:
        _w = _csv.DictWriter(_f, list(_old_rows[0]))
        _w.writeheader()
        _w.writerows(_old_rows)
    assert {r["method"] for r in _an.load([_p])} == {"TTR"}
    assert _an.RENAMED_SEEN == {"Top-two runoff": "TTR"}
# the standard set: existing methods, the default selection, overlapping the groups
from methods import COMPARISONS as _CMP, run_selection as _rs
assert all(m in METHODS for m in _CMP["standard"]) and _rs() == [m for m in METHODS if m in _CMP["standard"]]
assert _rs(exclude=["Plurality"]) == [m for m in _rs() if m != "Plurality"] and "Kemeny-Young" in _rs(["Kemeny-Young"])
# a run from before the SLE axis (2026-12-25) is refused, with the reason
with _tf.TemporaryDirectory() as _d:
    _p = _os.path.join(_d, "elections.csv")
    with open(_p, "w", newline="") as _f:
        _w = _csv.DictWriter(_f, [k for k in _old_rows[0] if not k.startswith("SL")], extrasaction="ignore")
        _w.writeheader()
        _w.writerows(_old_rows[:2])
    try:
        _an.load([_p]); raise AssertionError("a run without the SLE columns was accepted")
    except SystemExit as _e:
        assert "SLE" in str(_e)
print("renamed methods ok")
# Runs from before 2026-10-29: --campaign was the share campaigns planned with; read as campaigns on, with
# that share as --coordination
with _tf.TemporaryDirectory() as _d:
    _p = _os.path.join(_d, "elections.csv")
    _cols = [k for k in _old_rows[0] if k != "coordination"]
    with open(_p, "w", newline="") as _f:
        _w = _csv.DictWriter(_f, _cols, extrasaction="ignore")
        _w.writeheader()
        _w.writerows([{**r, "campaign": "0.5"} for r in _old_rows[:2]] + [{**r, "campaign": "0.0"} for r in _old_rows[2:4]])
    _ld = _an.load([_p])
    # (the ranking groups: without campaigns the coordination share has no effect and is blank)
    assert [(r["campaign"], r["coordination"]) for r in _ld] == [("1.0", "0.5")] * 2 + [("0.0", "")] * 2
print("older campaign runs ok")

# Honest approval: a personal threshold between the voter's mean and favourite (ballots.approves)
from ballots import approves as _apv
_ua = np.array([[1.0, 0.8, 0.5, 0.2, 0.0]])                          # stretched already; mean 0.5
assert _apv(_ua, 0.0).tolist() == [[True, True, True, False, False]]   # draw 0: down to the mean
assert _apv(_ua, 1.0).tolist() == [[True, False, False, False, False]] # draw 1: the favourite only
assert _apv(_ua, 0.5).tolist() == [[True, True, False, False, False]]  # halfway: threshold 0.75
_d = np.linspace(0, 1, 1001)                                        # chance rises linearly from mean to favourite
assert abs(_apv(np.repeat(_ua, len(_d), 0), _d)[:, 1].mean() - 0.6) < 0.01   # (0.8 - 0.5) / (1 - 0.5)
_methods_mod.set_voter_approval([0.0, 1.0])                         # per voter, through Method.sincere
_two = np.array([[0.9, 0.6, 0.3, 0.0], [0.9, 0.6, 0.3, 0.0]])
assert METHODS["Approval"].sincere(_two).tolist() == [[1, 1, 0, 0], [1, 0, 0, 0]]
assert METHODS["MDDA"].sincere(_two).tolist() == [[2, 1, 0, 0], [1, 0, 0, 0]]    # trunc: ranks the approval set
assert abs(_methods_mod.approval_of(np.array([0, 1])) - 0.5) < 1e-12
try:
    METHODS["Approval"].sincere(_two[:1]); raise AssertionError("row mismatch not caught")
except ValueError:
    pass
_methods_mod.set_voter_approval(None)
print("approval threshold ok")

# Add-ons (addons/*.py): each file's own test(), and the template as a check of the loader contract
import methods as _ma, importlib.util as _iu, os as _os
for _fn in sorted(set(_ma.ADDONS.values())):
    _mod = __import__("sys").modules["bffl_addon_" + _fn[:-3]]
    if hasattr(_mod, "test"):
        _mod.test()
    print(f"add-on {_fn} ok: {', '.join(k for k, v in _ma.ADDONS.items() if v == _fn)}")
_spec = _iu.spec_from_file_location("bffl_template", _os.path.join(_ma.ADDON_DIR, "_template.py"))
_tm = _iu.module_from_spec(_spec)
_spec.loader.exec_module(_tm)
_ma.FEATURES.update(_tm.FEATURES)
_tm.test()
del _ma.FEATURES["my_feature"]
print("add-on template ok")

# Utility of distance (--utility): linear gives the same positions and the same order of every voter's
# candidates as exp, only other utility differences; fav_ratio is left empty for it.
from scenario import Scenario as _Sc
from models import draw_electorate as _de
from metrics import electorate_stats as _es
for _e in range(5):
    _ex = _de(_Sc(), np.random.default_rng([3, _e]))
    _li = _de(_Sc(utility="linear"), np.random.default_rng([3, _e]))
    assert np.array_equal(np.argsort(-_ex.u, axis=1), np.argsort(-_li.u, axis=1))
    assert np.allclose(_li.u, np.log(_ex.u))                 # -d / width = log exp(-d / width)
    assert _es(_li.u)["fav_ratio"] == "" and _es(_ex.u)["fav_ratio"] != ""
    _qu = _de(_Sc(utility="quadratic"), np.random.default_rng([3, _e]))
    assert np.allclose(_qu.u, -_li.u ** 2)                           # -(d / width)^2
print("linear and quadratic utility ok")

# compare.py: across runs in a folder. Two tiny runs (defaults, linear utility) and a copy of the
# first with another version, which must stop the comparison unless --force-versions is given.
import os, tempfile, subprocess, csv as _csv, run as _run, sys as _sys
_tmp = tempfile.mkdtemp(prefix="bffl-compare-")
_base = {k: v for k, v in _run.default_params().items()}
_base.update(voters=25, rounds=1, samples=3)
_fp = _run.fingerprints(["Score", "Minimax", "STAR"], 0)          # 0: no worker processes (see run.simulate)
assert _fp["Score"] == _run.fingerprints(["Score"], 0)["Score"]          # independent of the other methods
assert len(set(_fp.values())) == 3
# the tie condition of the fingerprints: every method on ordered ballots meets a tied pair, and some
# results are split; so a change of a tie rule changes the fingerprint (BTR-Borda's of 2026-10-26)
_rt = _run.simulate(_run.FINGERPRINT_TIES, _run.FINGERPRINT_ELECTIONS, 0, _CMP["standard"], progress=False)
_zt = {}
for _r in _rt:
    if _r["zero_margins"] != "":
        _zt[_r["method"]] = _zt.get(_r["method"], False) or float(_r["zero_margins"]) > 0
assert _zt and all(_zt.values()), [k for k, v in _zt.items() if not v]
assert sum(int(_r["split"]) for _r in _rt) > 0
import dataclasses as _dc
_btr = ["BTR-score", "BTR-Borda"]
_saved = {_n: METHODS[_n] for _n in _btr}
_fp_btr = _run.fingerprints(_btr, 0)
def _even_split(s):                                  # the rule before 2026-10-26: a pairwise tie split evenly
    _M = _methods_mod.margins_of(s)
    return _methods_mod.bottom_two_runoff(s["sum"], lambda a, b: _M[a, b])
for _n in _btr:
    METHODS[_n] = _dc.replace(_saved[_n], decide=_even_split)
try:
    _fp_old = _run.fingerprints(_btr, 0)
    assert all(_fp_old[_n] != _fp_btr[_n] for _n in _btr), (_fp_old, _fp_btr)
finally:
    METHODS.update(_saved)
for _name, _ch in (("a", {}), ("b", {"utility": "linear"})):
    _rows = _run.simulate({**_base, **_ch}, 6, 0, ["Score", "Minimax", "STAR"], fingerprint=_fp)
    os.makedirs(os.path.join(_tmp, _name), exist_ok=True)
    with open(os.path.join(_tmp, _name, "elections.csv"), "w", newline="") as _f:
        _w = _csv.DictWriter(_f, fieldnames=list(_rows[0]))
        _w.writeheader()
        _w.writerows(_rows)
_cmp = lambda *args: subprocess.run([_sys.executable, os.path.join(_LAB, "compare.py"), _tmp, "--boot", "50", "--min-elections", "1", *args],
                                    capture_output=True, text=True)
_res = _cmp()
assert _res.returncode == 0, _res.stderr
_rep = open(os.path.join(_tmp, "comparison", "report.md")).read()
assert "2 distinct condition(s)" in _rep and "utility linear" in _rep and "| Minimax |" in _rep
with open(os.path.join(_tmp, "comparison", "methods.csv")) as _f:
    assert {r["method"]: r["conditions"] for r in _csv.DictReader(_f)} == {"Score": "2.000", "Minimax": "2.000", "STAR": "2.000"}
assert os.path.exists(os.path.join(_tmp, "comparison", "beatpath.csv")) and "## Clear dominance (beatpath)" in _rep
assert os.path.exists(os.path.join(_tmp, "comparison", "method-map.csv")) and "## Map of the methods" in _rep
# bootstrap draws depend only on the elections (and --seed): the same condition gets the same draws in
# analyze.py and compare.py, whatever else is analysed, and the order of the rows does not matter
import analyze as _an
_ids = [(1, 0), (1, 1), (1, 2), (1, 5)]
assert np.array_equal(_an.bootstrap_weights(_ids, 20, 0), _an.bootstrap_weights(list(_ids), 20, 0))
assert not np.array_equal(_an.bootstrap_weights(_ids, 20, 0), _an.bootstrap_weights(_ids[:3] + [(1, 6)], 20, 0))
assert not np.array_equal(_an.bootstrap_weights(_ids, 20, 0), _an.bootstrap_weights(_ids, 20, 1))
with open(os.path.join(_tmp, "a", "elections.csv")) as _f:
    _rows_a = list(_csv.DictReader(_f))
for _r in _rows_a:
    _r["_file"] = "a"
_dom = lambda rows: (lambda res: {m: sorted(map(str, d)) for m, d in zip(res["methods"], res["dominated_by"])})(
    _an.analyse_condition(rows, 50, 0))
assert _dom(_rows_a) == _dom(_rows_a[::-1])
# beatpath: arrows where A dominates B in at least the share, more often than the reverse; arrows implied
# by a chain are kept in the list but left out of the plot
import compare as _cp
_P = {}
for (_x, _y), _d in {("A", "B"): 8, ("B", "C"): 6, ("A", "C"): 9, ("C", "B"): 1, ("D", "A"): 5, ("A", "D"): 5}.items():
    _P[(_x, _y)] = {"shared": 10, "dom": _d}
for _x in "ABCD":
    for _y in "ABCD":
        _P.setdefault((_x, _y), {"shared": 10, "dom": 0})
_all, _kept = _cp.beat_edges(list("ABCD"), _P, 0.5)
assert {(e[0], e[1]) for e in _all} == {("A", "B"), ("B", "C"), ("A", "C")}       # D-A: a tie, no arrow
assert {(e[0], e[1]) for e in _kept} == {("A", "B"), ("B", "C")}
# units: parts of a condition that share elections are pooled, also when one has only some of the
# other's elections (a subset); parts without a shared election (another seed) stay replicates
class _FP:                                          # stand-in for compare.Part: units() reads only the elections
    def __init__(self, el):
        self.elections = frozenset(el)
_p1, _p2, _p3, _p4 = _FP(range(10)), _FP(range(5)), _FP(range(10)), _FP(range(100, 110))
assert [_ps for _, _ps in _cp.units([("k", _p1), ("k", _p2), ("k", _p4), ("k", _p3)])] == [[_p1, _p2, _p3], [_p4]]
# a pooled subset is compared on the elections every method has
_rg = np.random.default_rng(0)
_pa, _pb = _cp.Part("a"), _cp.Part("b")
for _part, _ms, _n in ((_pa, ["X", "Y"], 6), (_pb, ["Z"], 3)):
    for _e in range(_n):
        for _m in _ms:
            for _l in (0, 1):
                _part.add(1, _e, _m, _l, [_rg.random(), 0.0, 1.0, _rg.random(), 0.0, 1.0, 1.0])
    _part.finish()
_ua = _cp.analyse_unit(_cp.units([("k", _pa), ("k", _pb)])[0][1], 20)
assert _ua["elections"] == 3 and _ua["methods"] == ["X", "Y", "Z"] and "3 of 6" in _ua["cover"]
# another version in a third folder: stops, unless forced (then stated in the report)
os.makedirs(os.path.join(_tmp, "c"))
with open(os.path.join(_tmp, "a", "elections.csv")) as _f:
    _rows = list(_csv.DictReader(_f))
for _r in _rows:
    _r["version"] = "0.9.0"
with open(os.path.join(_tmp, "c", "elections.csv"), "w", newline="") as _f:
    _w = _csv.DictWriter(_f, fieldnames=list(_rows[0]))
    _w.writeheader()
    _w.writerows(_rows)
_res = _cmp()
assert _res.returncode != 0 and "different simulator versions" in _res.stderr
_res = _cmp("--force-versions")
assert _res.returncode == 0, _res.stderr
assert "Mixed simulator versions, compared anyway" in open(os.path.join(_tmp, "comparison", "report.md")).read()
# the same version but another fingerprint for Score (the code changed): refused unless forced
for _r in _rows:
    _r["version"] = _run.VERSION
    if _r["method"] == "Score":
        _r["fingerprint"] = "0000000000"
with open(os.path.join(_tmp, "c", "elections.csv"), "w", newline="") as _f:
    _w = _csv.DictWriter(_f, fieldnames=list(_rows[0]))
    _w.writeheader()
    _w.writerows(_rows)
_res = _cmp()
assert _res.returncode != 0 and "fingerprints differ" in _res.stderr and "Score" in _res.stderr
_res = _cmp("--force-versions")
assert _res.returncode == 0 and "Runs of different code, compared anyway" in open(
    os.path.join(_tmp, "comparison", "report.md")).read()
# precautions: a subfolder without run data stops the search; an --out holding other files is refused
os.makedirs(os.path.join(_tmp, "notes"))
_res = _cmp("--force-versions")
assert _res.returncode != 0 and "folders without run data" in _res.stderr and "notes" in _res.stderr
os.rmdir(os.path.join(_tmp, "notes"))
_other = tempfile.mkdtemp(prefix="bffl-other-")
open(os.path.join(_other, "keep.txt"), "w").close()
_res = _cmp("--force-versions", "--out", _other)
assert _res.returncode != 0 and "holds other files" in _res.stderr
assert os.listdir(_other) == ["keep.txt"]
# output folders of run.py / analyze.py: an existing folder with other files is refused (run.check_folder)
_ok = tempfile.mkdtemp(prefix="bffl-out-")
for _n in ("elections.csv", "command.txt", ".DS_Store"):
    open(os.path.join(_ok, _n), "w").close()
os.makedirs(os.path.join(_ok, "analysis"))
_run.check_folder(_ok, _run.RUN_FILES, _run.OWN_DIRS)          # only lab files (and hidden ones): accepted
try:
    _run.check_folder(_other, _run.RUN_FILES, _run.OWN_DIRS)    # keep.txt: refused
    raise AssertionError("check_folder accepted a folder with other files")
except SystemExit as _e:
    assert "keep.txt" in str(_e)
import shutil as _sh
for _d in (_tmp, _other, _ok):                                   # only the folders this test made
    _sh.rmtree(_d)
print("compare.py and output folders ok")

# Asset voting and delegation (docs/methods.md, Asset voting): candidates cast or fill in votes
import compose as _cpa
_mm.set_lazy(0.0)


def _line(xs):
    """Candidates' utilities for positions on a line (as nomination.cand_prefs, width 1)."""
    x = np.asarray(xs, float)
    return _mm.candidate_utilities(np.exp(-np.abs(x[:, None] - x[None])), [(i, 0) for i in range(len(x))])


def _firsts(counts):
    """Strict rankings with these first preferences (the rest of each ranking does not matter here)."""
    C = len(counts)
    return np.array([[C - 1 if j == c else 0 for j in range(C)] for c, k in enumerate(counts) for _ in range(k)], float)


with _mm.candidates(_line([0.6, 1.3, 2.8, 3.2])):
    _B = _firsts([27, 23, 15, 33])
    # weakest first, by the holder's own list: C (15) to D, B (23) to A, A 50 beats D 48
    check("Asset: C to D, B to A, A wins", METHODS["Asset"].tally(_B), [1, 0, 0, 0])
    # with foresight C sees that passing to D only lets A win, and passes to B instead: B 38, A out, B wins
    check("Asset-foresight: C passes to B", METHODS["Asset-foresight"].tally(_B), [0, 1, 0, 0])
    _ch = _cpa.composed(_cpa.parse('ballots("rank") >> repeat(proxy >> drop(firsts))'))
    check("Asset as a composition", _ch.tally(_B), [1, 0, 0, 0])
with _mm.candidates(_line([0.6, 1.5, 1.9, 2.8])):
    # a pile passed on twice: B (9) to C, then C (19) is out. By the holder's list (proxy inside the repeat)
    # C passes all 19 to D: D 39 beats A 38. By the original's list (proxy before the repeat) C's own 10
    # go to D, but B's 9 follow B's list to A: A 47 beats D 30
    _B = _firsts([38, 9, 10, 20])
    check("Asset: B to C, C's 19 to D, D wins", METHODS["Asset"].tally(_B), [0, 0, 0, 1])
    check("proxy before the repeat: B's votes by B's list, A wins",
          _cpa.composed(_cpa.parse('ballots("rank") >> proxy >> repeat(drop(firsts))')).tally(_B), [1, 0, 0, 0])
with _mm.candidates(_line([0.0, 3.0, 1.6])):
    # proxy >> a Condorcet method: the candidates' ballots weighted by their votes; C (between A and B,
    # closer to B) is everyone's second choice: C beats A 60:40 and B 65:35
    _B = _firsts([40, 35, 25])
    check("proxy >> Minimax: the weighted candidates' Condorcet winner",
          _cpa.composed(_cpa.parse('proxy >> "Minimax"')).tally(_B), [0, 0, 1])
    check("proxy >> Minimax in a poll",
          _cpa.composed(_cpa.parse('proxy >> "Minimax"')).poll_view().tally(_B), [0, 0, 1])
with _mm.candidates(_line([0.0, 0.5, 2.0, 2.4])):
    # D (10) to C: C 30; B (25) to A: A 60 wins. Before: proxy once, then IRV on the candidates' rankings
    _B = _firsts([35, 25, 20, 10])
    check("Asset, four candidates", METHODS["Asset"].tally(_B), [1, 0, 0, 0])
# delegation: a lazy voter's blanks from the favourite's own ballot, below what the voter marked
with _mm.candidates(_line([0.0, 1.0, 3.0])):
    _uv = np.array([[1.0, 0.5, 0.0]])                     # the voter likes A, then B
    _mm.set_lazy(1.0)                                     # marks only A
    assert np.allclose(METHODS["321"].sincere(_uv), [[2, 0, 0]])
    # A pre-rates (its own grade ballot): A good, B OK, C bad; filled at most OK: B OK, C bad
    assert np.allclose(METHODS["Delegated 321"].sincere(_uv), [[2, 1, 0]])
    _d = _cpa.composed(_cpa.parse('delegate >> "321"'))
    assert np.allclose(_d.sincere(_uv), [[2, 1, 0]]) and _d.delegate
    # rankings: the blanks ranked after the voter's own ranking, in the favourite's order
    _uv2 = np.array([[0.0, 1.0, 0.1]])                    # likes B; B's own order: B, A, C
    assert np.allclose(_cpa.composed(_cpa.parse('delegate >> "Borda"')).sincere(_uv2), [[1, 2, 0]])
    _mm.set_lazy(0.0)
    assert np.allclose(METHODS["Delegated 321"].sincere(_uv), METHODS["321"].sincere(_uv))   # no laziness: no change
for _tx, _msg in [('ballots("fav") >> proxy >> "Plurality"', "the candidates' ballots must order"),
                  ('ballots("veto") >> proxy >> "Minimax"', "proxy needs voters' ballots"),
                  ('ballots("fav") >> proxy("score") >> "Minimax"', "Minimax uses rank ballots"),
                  ("best(held)", "needs a proxy before it"),
                  ('delegate >> "Approval"', "delegate needs ballots"),
                  ('smith >> delegate >> "Score"', "delegate comes first")]:
    try:
        _cpa.composed(_cpa.parse(_tx))
        raise AssertionError(f"accepted: {_tx}")
    except _cpa.CompositionError as _e:
        assert _msg in str(_e), (_tx, str(_e))
assert _cpa.composed(_cpa.parse('ballots("grade3") >> delegate >> "321"')).delegate
# how a ballot divides its vote (methods.vote_shares): first choice, equal parts of approval, and
# scores by the Kotze-Pereira transformation (one approval ballot per score level, each 1/5)
assert np.allclose(_mm.vote_shares(np.array([[0, 1, 0.]]), "fav"), [[0, 1, 0]])
assert np.allclose(_mm.vote_shares(np.array([[1, 1, 0, 1.]]), "approval"), [[1 / 3, 1 / 3, 0, 1 / 3]])
assert np.allclose(_mm.vote_shares(np.array([[5, 3, 0.]]), "score"), [[3 / 10 + 2 / 5, 3 / 10, 0]])
assert np.allclose(_mm.vote_shares(np.array([[3, 0, 0.]]), "score"), [[3 / 5, 0, 0]])   # top 3 of 5: 3/5 of a vote
assert np.allclose(_mm.vote_shares(np.array([[2, 1, 0.]]), "grade3"), [[3 / 4, 1 / 4, 0]])
with _mm.candidates(_line([0.0, 1.0, 3.0])):
    # split votes, all at once: 4 voters approve A and C (2 votes each), 3 approve B alone; held A 2, B 3,
    # C 2; the candidates' rankings A>B>C, B>A>C, C>B>A: B is the weighted Condorcet winner
    _Ba = np.array([[1, 0, 1.]] * 4 + [[0, 1, 0.]] * 3)
    check("approval split, proxy >> Minimax", _cpa.composed(_cpa.parse('ballots("approval") >> proxy >> "Minimax"')).tally(_Ba), [0, 1, 0])
    # weakest first by what each holds: A and C tie at 2; either passes to B (A's and C's second): B wins
    check("approval split, weakest first",
          _cpa.composed(_cpa.parse('ballots("approval") >> repeat(proxy >> drop(held))')).tally(_Ba), [0, 1, 0])
    # candidates passing on with score ballots split by Kotze-Pereira as well: the result is a lottery
    _Pk = _cpa.composed(_cpa.parse('ballots("approval") >> repeat(proxy("score") >> drop(held))')).tally(_Ba)
    assert abs(_Pk.sum() - 1) < 1e-9
print("asset voting and delegation ok")
# strategy types: the order a delegated ballot fills in from the favourite is not counted as burial
from strategy import strategy_types as _stt
with _mm.candidates(_line([0.0, 1.0, 3.0, 4.0])):
    _mm.set_lazy(0.6)
    _ud = np.array([[1.0, 0.0, 0.3, 0.2]])                # likes A, then C, D, B; A's own order: A, B, C, D
    _Sd = _cpa.composed(_cpa.parse('delegate >> "Borda"')).sincere(_ud)
    assert np.allclose(_Sd, [[3, 2, 1, 0]])                # B, C, D filled in A's order: two reversals
    assert _stt(_Sd, _ud, None, _Sd)["burial"] == 0 and _stt(_Sd, _ud)["burial"] == 1
    _mm.set_lazy(0.0)
print("strategy types of delegated ballots ok")
# the trade-off span (metrics.span): the candidates no other beats on both the normalized total and the margin
# against the smooth lottery; a single candidate where the Condorcet winner also has the best normalized total
from metrics import span as _span, lottery_margins as _wmg
_us = np.array([[0.6, 1.0, 0.0]] * 5 + [[0.0, 1.0, 0.2]] * 4)            # B is everyone's favourite
assert _span(_us, _wmg(_us)).tolist() == [False, True, False]             # B: Condorcet winner and best total
_ut = np.array([[1.0, 0.0, 0.5]] * 5 + [[0.0, 1.0, 0.95]] * 4)           # A wins pairwise, C has the best total
assert _span(_ut, _wmg(_ut)).tolist() == [True, False, True]
print("trade-off span ok")
# distance beyond a set of points (analyze.beyond): against every lottery of them, ahead by at least this much
# on one axis; negative: a lottery is better by that much on both
import analyze as _an
_T = np.array([[0.0, 0.0], [0.5, 0.9], [0.9, 0.4], [0.6, 0.6]])          # (0.6, 0.6) lies inside
_X = np.array([[0.9, 0.9], [0.5, 0.5], [0.9, 0.4], [1.0, 0.0], [-1.0, -1.0], [0.6, 0.6]])
_ld = _an.beyond(_T, _X)
# (0.9, 0.9) minus d on both axes meets the edge (0.5, 0.9)-(0.9, 0.4) at d = 0.4 / 1.8; the points on or
# below the diagonal are beaten on both axes by the edge's point (0.5 + 0.4 * 4/9) on the diagonal; (0.9, 0.4) is
# one of the points itself; (1, 0) is ahead of every lottery by 0.1 on VSE
_q = 0.5 + 0.4 * 4 / 9
assert np.allclose(_ld, [0.4 / 1.8, 0.5 - _q, 0.0, 0.1, -1 - _q, 0.6 - _q])
# gap: below the frontier by the same measure, negative beyond it: (0.9, 0.9) lies 0.05 beyond the line from
# (0.7, 1) to (1, 0.7), (0.5, 0.5) 0.35 below it, (1, 0) level with its end
_F = np.array([[0.7, 1.0], [1.0, 0.7]])
_gb = _an.gap(_X[:, :1].T, _X[:, 1:].T, _F)
assert np.allclose(_gb[0, [0, 1, 3]], [-0.05, 0.35, 0.0])
assert np.isnan(_an.gap(_X[:, :1].T, _X[:, 1:].T, None)).all()
print("gap to the frontier ok")
# random juries (metrics.juries): the whole electorate is one draw and follows the normalized rule; a jury's
# winner is judged on everyone; equivalent jury size (analyze.jury_size) interpolates on a log scale
from metrics import juries as _jur, jury_text as _jt, parse_jury as _pj, lottery_margins as _wm2
_uj = np.random.default_rng(5).random((40, 4))
_mj = _wm2(_uj)
_J = _jur(_uj, _mj, np.random.default_rng(0), sizes=[2, 9, 65])
assert sorted(_J) == [2, 9, 40]                              # sizes from the electorate up are replaced by it
_un = (_uj - _uj.min(1, keepdims=True)) / (_uj.max(1, keepdims=True) - _uj.min(1, keepdims=True))
assert abs(_J[40][0][-1] - _uj.sum(0)[np.argmax(_un.sum(0))]) < 1e-9          # lam = 1: normalized utility winner
assert abs(_J[40][1][0] - _mj.max()) < 1e-9                                    # lam = 0: best against the smooth lottery
_back = _pj(_jt(_J))
assert all(np.allclose(_back[k][0], _J[k][0], rtol=1e-5) and np.allclose(_back[k][1], _J[k][1], rtol=1e-5) for k in _J)
_JP = {1: np.zeros((1, 1, 2)), 4: np.array([[[0.4, 0.4]]]), 16: np.array([[[0.8, 0.8]]])}
_js = _an.jury_size(np.array([[0.2, 0.6, 0.9, -0.1]]), np.array([[0.2, 0.6, 0.9, -0.1]]), _JP)
# (0.2, 0.2): 0.2 beyond size 1, -0.2 under size 4 -> halfway in log between 1 and 4 = 2; (0.6, 0.6) -> 8
assert np.allclose(_js[0, :2], [2.0, 8.0]) and np.isinf(_js[0, 2]) and _js[0, 3] == 1
print("random juries ok")
# exact response (run.py --engine exact): with no change it reads the poll as the arithmetic does; for an
# additive count (Score) one voter's change moves the chances about as the arithmetic says (within a few
# points: the arithmetic leaves out what the change does to the other candidates; response_check.md)
from strategy import individual as _iv, pooled as _pl2
_ux = np.random.default_rng(11).normal(size=(99, 5))
for _nm in ("Score", "Copeland", "IRV"):
    _M = METHODS[_nm]
    _pm = _M.poll_view()
    _Fx = _pm.features(_M.sincere(_ux))
    _ra = _iv.Reading(_pm, _M.ballot, _Fx.sum(0), 5, 99, 300, 2.0)
    _rx = _iv.Reading(_pm, _M.ballot, _Fx.sum(0), 5, 99, 300, 2.0, exact=True)
    if _ra.B is None:
        continue
    _Z = np.zeros((3, _Fx.shape[1]))
    assert np.allclose(_iv._value(_ra, _Z, _ux[:3], 5)[0], _iv._value(_rx, _Z, _ux[:3], 5)[0], atol=1e-3), _nm
    if _nm == "Score":
        _S = _pm.features(_M.sincere(_ux[:20])[::-1]) - _Fx[:20]           # one voter's change each
        _pa, _px = _iv._value(_ra, _S, _ux[:20], 5)[0], _iv._value(_rx, _S, _ux[:20], 5)[0]
        assert np.abs(_pa - _px).max() < 0.05, np.abs(_pa - _px).max()   # third candidates' totals move too
print("exact response ok")
# pooled discovery (run.py --engine pooled): under Plurality, with A 40, B 39 and C 20 first preferences,
# the type C > B > A finds that a quarter of it ranking B first makes B win, and its voters do so; nobody
# else moves
_up = np.array([[3., 2., 1.]] * 40 + [[2., 3., 1.]] * 39 + [[1., 2., 3.]] * 20)        # columns A, B, C
_Mp = METHODS["Plurality"]
_pmp = _Mp.poll_view()
_sp = _Mp.sincere(_up)
_Tp = _pmp.features(_sp).sum(axis=0)[None]
_memp = {"last": {}, "trust": {}}
_Bp, _act = _pl2.answer_pooled(_Mp, _pmp, _up, _sp, _sp, _Tp, [0, 1, 2], threshold=np.zeros(99), share=0.25,
                              memory=_memp)
assert _act[79:].all() and not _act[:79].any()
assert (np.argmax(_Bp[79:], axis=1) == 1).all()
# a type shares its lessons: one member of the type C > B > A saw raising B backfire (three times as badly
# as promised), so the whole type trusts the move less than nothing and nobody of it moves, also those
# who never made it
_memt = {"last": {}, "trust": {(80, ("up", 1)): (-1.0, 2)}}
assert _pl2.type_trust(_memt["trust"], range(79, 99), (("up", 1),)) == -1.0
assert _pl2.type_trust(_memt["trust"], range(79, 99), (("down", 0),)) == 1.0
_Bt, _actt = _pl2.answer_pooled(_Mp, _pmp, _up, _sp, _sp, _Tp, [0, 1, 2], threshold=np.zeros(99), share=0.25,
                                memory=_memt)
assert not _actt.any()
print("pooled discovery ok")
# pooled search: a type's kept proposals go into its library and are offered again; a sincere-only round
# (no strategic voters) leaves it empty
_mems = {"last": {}, "trust": {}}
_Bs, _ = _pl2.answer_pooled(_Mp, _pmp, _up, _sp, _sp, _Tp, [0, 1, 2], threshold=np.zeros(99), share=0.25,
                           memory=_mems, search=20, rng=np.random.default_rng(3))
_lib = _mems.get("library", {})
assert all(len(v) <= _pl2.POOL_LIBRARY and all(len(m) <= _pl2.POOL_STEPS for m in v) for v in _lib.values())
assert (np.argmax(_Bs[79:], axis=1) == 1).all()                 # the type C > B > A still compromises for B
_mem0 = {"last": {}, "trust": {}}
_pl2.answer_pooled(_Mp, _pmp, _up, _sp, _sp, _Tp, [0, 1, 2], threshold=np.full(99, np.inf), share=0.25,
                  memory=_mem0, search=20, rng=np.random.default_rng(3))
assert not _mem0.get("library")
print("pooled search ok")
# subset-feature totals (methods.FEATURE_TOTALS) equal the sums of the per-voter features, for strict,
# truncated and tied ballots, up to 10 candidates
import methods as _mt
_rt = np.random.default_rng(21)
for _C in (3, 5, 7, 10):
    _Ut = _rt.normal(size=(40, _C))
    _cases = {"firsts": [METHODS["IRV"].sincere(_Ut), np.where(_rt.random((40, _C)) < 0.3, 0, METHODS["IRV"].sincere(_Ut))],
              "firsts_ex": [METHODS["IRV-3"].sincere(_Ut), _rt.integers(0, 4, (40, _C)).astype(float)],
              "firsts_eq": [METHODS["ER-IRV"].sincere(_Ut), _rt.integers(0, 3, (40, _C)).astype(float)],
              "nscore_sub": [METHODS["ESR"].sincere(_Ut), _rt.integers(0, 6, (40, _C)).astype(float)]}
    for _f, _Bs in _cases.items():
        for _Bt in _Bs:
            _ref = _mt.FEATURES[_f][0](_Bt).reshape(40, -1).astype(float).sum(axis=0)
            assert np.abs(_mt.FEATURE_TOTALS[_f](_Bt) - _ref).max() < 1e-9, (_f, _C)
print("subset totals ok")
# scores with the voter's own approval cutoff (ballot scorecut): the approved are always an upper set of
# the scores (the favourite among them), through sincere ballots (with laziness), random changes and moves
import ballots as _bl
from strategy import moves as _mv2
_rc = np.random.default_rng(31)


def _cut_ok(X):
    S, a = _bl.cut_parts(X)
    t = np.where(a, S, np.inf).min(axis=1, keepdims=True)
    return a.any(axis=1).all() and ((S >= t) == a).all() and ((S <= _mm.MAXS) & (S >= 0)).all()


for _lz in (0.0, 0.5):
    _uc = _rc.normal(size=(60, 6))
    _Xc = _bl.BALLOTS["scorecut"].sincere(_uc, _lz, _rc.random(60))
    assert _cut_ok(_Xc)
    assert (_bl.cut_parts(_Xc)[1][np.arange(60), _uc.argmax(axis=1)]).all()      # the favourite approved
    _Sc = _bl.cut_parts(_Xc)[0]
    assert (np.sign(_Xc[:, :, None] - _Xc[:, None, :]) == np.sign(_Sc[:, :, None] - _Sc[:, None, :])).all()
_b = _Xc[0].copy()
for _ in range(200):
    _b = _bl.BALLOTS["scorecut"].mutate(_b.copy(), _rc)
    assert _cut_ok(_b[None])
_Mc = METHODS["ARA-C"]
for _mvx in [(("upto", 2),), (("upto", 2), ("downfrom", 4)), (("upto", 1), ("below", 1)), (("top", 3),), (("bottom", 0),)]:
    _Xr = _mv2.render(_Mc, _uc, _mvx, _Mc.sincere(_uc, 0.0, 0.5), 0.0, 0.5)
    assert _cut_ok(_Xr), _mvx
    if _mvx[0][0] == "upto":                    # after upto X: exactly those at X's level and above approved
        _S2, _a2 = _bl.cut_parts(_Xr)
        assert (_a2 == (_S2 >= _S2[:, [_mvx[0][1]]])).all()
# Smith//Approval: a cycle A > B > C > A (margins 3, 5, 1), D beaten by all three but the most approved
# (approvals A 6, B 7, C 5, D 9): the most approved of the Smith set wins (B), not D
_k = _mm.MAXS + 1
_Bsa = np.array([[5 + _k, 4 + _k, 1, 3 + _k]] * 4 +            # A > B > D > C, approve A, B, D
                [[1, 5 + _k, 4 + _k, 3 + _k]] * 3 +            # B > C > D > A, approve B, C, D
                [[4 + _k, 1, 5 + _k, 3 + _k]] * 2, float)      # C > A > D > B, approve C, A, D
assert np.allclose(METHODS["Smith//Approval"].tally(_Bsa), [0, 1, 0, 0])
assert np.allclose(METHODS["Approval"].tally(_bl.cut_parts(_Bsa)[1].astype(float)), [0, 0, 0, 1])   # Approval: D
print("scores with an approval cutoff ok")
# composition parts of 2026-11-08: the Schwartz, CDTT and Banks sets, IMDS's steps, MJ's median
import compose as _cp3
_tour = np.zeros((4, 4))                       # A>B, B>C, C>A, A>D, D>B, D>C (each by 1)
for _i, _j in [(0, 1), (1, 2), (2, 0), (0, 3), (3, 1), (3, 2)]:
    _tour[_i, _j], _tour[_j, _i] = 1, -1
assert _cp3._schwartz_of(_tour > 0) == [0, 1, 2, 3]              # one cycle through all four
assert _cp3._banks_of(_tour > 0) == [0, 2, 3]                    # D covers B: B tops no maximal chain
assert sorted(_mm.smith_set(_tour)) == [0, 1, 2, 3]
assert _cp3.composed(_cp3.parse("uncovered")).tally(np.zeros((1, 4))) is not None
_D = _tour > 0
_cov = _D & ~(_D[None, :, :] & ~_D[:, None, :]).any(axis=2)
assert [j for j in range(4) if not _cov[:, j].any()] == [0, 2, 3]   # D covers B (beats B and C, which B beats)
# CDTT: majority defeats count all voters. 2 voters A5 B5, 1 voter A5 B0, 2 voters A0 B5: B is
# preferred by 2 of 5, A by 1 of 5, so nobody has a majority over the other and both stay; Schwartz
# (by margins) keeps only B
_Bcd = np.array([[5, 5]] * 2 + [[5, 0]] + [[0, 5]] * 2, float)
assert np.allclose(_cp3.composed(_cp3.parse("cdtt >> random_ballot")).tally(_Bcd) > 0, [True, True])
assert np.allclose(_cp3.composed(_cp3.parse("schwartz")).tally(_Bcd), [0, 1])
# median: the lower median as MJ reads it; best(median) holds MJ's winner
_rmd = np.random.default_rng(41)
for _ in range(100):
    _Bm = _rmd.integers(0, _mm.MAXS + 1, (int(_rmd.integers(3, 20)), int(_rmd.integers(2, 6)))).astype(float)
    _med = np.sort(_Bm, axis=0)[(len(_Bm) - 1) // 2]
    _bm = _cp3.composed(_cp3.parse("best(median)")).tally(_Bm)
    assert np.allclose(_bm > 0, _med == _med.max())
    assert (_bm[METHODS["MJ"].tally(_Bm) > 0] > 0).all()
# IDS (the add-on) is repeat(zero_bottom >> drop(score)); IMDS is in the built-in comparison above
if "IDS" in METHODS:
    _ids = _cp3.composed(_cp3.parse("repeat(zero_bottom >> drop(score))"))
    for _ in range(150):
        _Bi = _rmd.integers(0, _mm.MAXS + 1, (int(_rmd.integers(3, 25)), int(_rmd.integers(2, 7)))).astype(float)
        assert np.allclose(METHODS["IDS"].tally(_Bi), _ids.tally(_Bi)), _Bi.tolist()
# max_top >> zero_bottom by hand: 5 3 1 0 | 2 4 4 1 -> 2 5 5 0 | 0 1 5 3: totals A 7, B 9, C 11, D 3
_Bh = np.array([[5, 3, 1, 0], [2, 4, 4, 1], [0, 1, 5, 3]], float)
assert np.allclose(_cp3.composed(_cp3.parse('max_top >> zero_bottom >> "Score"')).tally(_Bh), [0, 0, 1, 0])
# IMDS's steps from the subset table and counted from the ballots (exact) agree
_imc = _cp3.composed(_cp3.parse("repeat(max_top >> zero_bottom >> drop(score))")).__dict__["composition"]
for _ in range(150):
    _nv, _C = int(_rmd.integers(3, 25)), int(_rmd.integers(2, 7))
    _Bx = _rmd.integers(0, _mm.MAXS + 1, (_nv, _C)).astype(float)
    _sx = {"dmscore_sub": _mm.FEATURES["dmscore_sub"][0](_Bx).reshape(_nv, -1).sum(0).reshape(2 ** _C, _C)}
    assert np.allclose(_cp3.evaluate(_imc, _sx, _C, "score"), _cp3.evaluate(_imc, _sx, _C, "score", B=_Bx, exact=True))
print("composition sets and steps ok")


# The strategy engine (run.py --engine, strategy.engine_params): older results files name it by their
# individual and response columns; parameters of another engine are blank, those of the engine filled
from strategy import engine_params as _ep2, engine_of as _eo
assert _eo({}) == "groups" and _eo({"individual": "0", "response": "pooled"}) == "groups"
assert _eo({"individual": "1"}) == "arithmetic" and _eo({"individual": "1", "response": "exact"}) == "exact"
assert _eo({"engine": "pooled", "individual": "0"}) == "pooled"
_q = _ep2({"individual": "1", "response": "pooled", "aggressive": "0.5", "campaign": "0.0", "risk": "0"})
assert "individual" not in _q and "response" not in _q and _q["engine"] == "pooled"
assert (_q["aggressive"], _q["campaign"], _q["risk"], _q["coordination"], _q["honesty"]) == ("", "", "", 0.25, 0.3)
_q = _ep2({"engine": "groups", "risk": 1, "aggressive": 0.4})
assert (_q["aggressive"], _q["risk_tolerance"], _q["coordination"], _q["honesty"]) == ("", 0.1, "", "")
_q = _ep2({"engine": "groups", "campaign": 1.0, "coordination": 0.5})
assert (_q["aggressive"], _q["coordination"], _q["risk_tolerance"]) == (0.5, 0.5, "")
assert _ep2(_q) == _q                                            # idempotent
import argparse as _ap
_errs = []
_ns = lambda **k: _ap.Namespace(**{**vars(_run.parser().parse_args([])), **k})
_run.check_params(_ns(engine="pooled", aggressive=0.3), _errs.append)
_run.check_params(_ns(engine="groups", coordination=0.5), _errs.append)
_run.check_params(_ns(individual="1"), _errs.append)
assert len(_errs) == 3 and "--aggressive" in _errs[0] and "--campaign 1" in _errs[1] and "--engine" in _errs[2], _errs
_errs.clear()
_run.check_params(_ns(engine="groups", campaign=1.0, coordination=0.5), _errs.append)
_run.check_params(_ns(engine="arithmetic", campaign=1.0), _errs.append)
assert not _errs, _errs
assert _run.default_params()["engine"] == "belief" and _run.default_params()["search"] == 0
print("strategy engines ok")

# The belief engine (run.py --engine belief, strategy/belief.py): its draws are possible electorates
# (weights of the ballots, positive, summing to the electorate) and spread as the other engines' polls do
from strategy.polls import belief_precision as _bp, belief_weights as _bw, poll_totals as _pt
_W = _bw(99, _bp(99, 49, 2.0), 20000, np.random.default_rng(1))
assert (_W > 0).all() and np.allclose(_W.sum(axis=1), 99)
_Fb, _tb, _Tb = _pt(_pmp, _sp, np.stack([np.random.default_rng([2, i]).choice(99, 49, replace=False) for i in range(20000)]), 99, 49)
assert np.allclose((_W @ _Fb).mean(axis=0), _tb, atol=0.5)
assert np.allclose((_W @ _Fb).std(axis=0), 2.0 * (_Tb - _tb).std(axis=0), rtol=0.05)
assert (_bw(99, _bp(99, 49, 0.0), 3, np.random.default_rng(1)) == 1).all()                # no poll error: certain
# always strategic voters under Plurality with a hopeless third place desert it; repeatable; --draws only here
from strategy import respond as _resp
_kw = dict(rounds=1, engine="belief", draws=300)
_Bb = _resp(_Mp, _up, np.random.default_rng(5), **_kw)[0]
assert (np.argmax(_Bb[79:], axis=1) == 1).all() and (np.argmax(_Bb[:40], axis=1) == 0).all()
assert (_Bb == _resp(_Mp, _up, np.random.default_rng(5), **_kw)[0]).all()
assert _ep2({"engine": "belief"})["draws"] == 50 and _ep2({"engine": "pooled"})["draws"] == ""
_errs.clear()
_run.check_params(_ns(engine="pooled", draws=100), _errs.append)
assert len(_errs) == 1 and "--draws" in _errs[0], _errs
assert _ep2({"engine": "belief"})["honesty"] == 0.06 and _ep2({"engine": "pooled"})["honesty"] == 0.3
# what voters expect of their type: the guess, then the average of it and what they saw
from strategy.belief import Followers as _Fo
_fo = _Fo(4, 0.25)
_fo.observe(np.array([0, 1]), 1.0)
assert _fo.expected(np.array([0, 1])) == 0.625 and _fo.expected(np.array([2, 3])) == 0.25
_fo.observe(np.array([0, 1]), 1.0)
assert np.isclose(_fo.expected(np.array([0, 2])), (0.75 + 0.25) / 2)
# the extra cost of reversals (--reversal): a voter for whom pushing over a disliked candidate would pay
# only under a flat cost stops at a milder move or stays honest; exaggeration costs no more than before
from strategy.measures import sincerity as _sinc
_Mr, _rr = METHODS["IRV"], np.random.default_rng(3)
_flat = _graded = 0.0
for _ in range(12):
    _ur = _rr.random((60, 4))
    for _x in (0.0, 5.0):
        _Br = _resp(_Mr, _ur, np.random.default_rng(1), rounds=2, engine="belief", honesty=0.02, reversal=_x,
                    strategic=np.zeros(60, bool), adaptive=np.linspace(0, 1, 60))[0]
        _lost = (1 - _sinc(_Mr, _Br, _ur)).sum()
        if _x: _graded += _lost
        else: _flat += _lost
assert 0 <= _graded < _flat, (_graded, _flat)
assert _ep2({"engine": "belief"})["reversal"] == 5.0 and _ep2({"engine": "pooled"})["reversal"] == ""
# a voter whose move leaves their ballot as it is does not count as strategic
_act = {}
_Bb = _resp(_Mp, _up, np.random.default_rng(5), activated=_act, strategic=np.zeros(len(_up), bool),
            adaptive=np.zeros(len(_up)), **_kw)[0]
assert np.isclose(max(_act.values()), np.any(_Bb != _sp, axis=1).mean())
# temptation: asking what voters would do for free changes nothing, and needs no strategic voters;
# only the belief engine answers
for _name in ("IRV", "Score", "TTR"):
    _Mt, _ut = METHODS[_name], np.random.default_rng(8).random((60, 4))
    _opt = dict(engine="belief", honesty=0.06, strategic=np.zeros(60, bool), adaptive=np.linspace(0, 1, 60))
    _tm, _t2 = {}, {}
    _with = _resp(_Mt, _ut, np.random.default_rng(1), report=[1, 3], tempted=_tm, **_opt)
    _without = _resp(_Mt, _ut, np.random.default_rng(1), report=[1, 3], **_opt)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(_with, _without)) and sorted(_tm) == [1, 3]
    _resp(_Mt, _ut, np.random.default_rng(1), rounds=3, tempted=_t2, **_opt)
    assert _t2[3] == _tm[3] and all(0 <= x <= 1 for x in _tm.values())
_tm = {}
_resp(METHODS["TTR"], _ut, np.random.default_rng(1), rounds=2, tempted=_tm, engine="belief", strategic=np.zeros(60, bool))
assert _tm[2] > 0
_resp(METHODS["TTR"], _ut, np.random.default_rng(1), rounds=2, tempted=_tm, engine="pooled")
assert np.isnan(_tm[2])
print("belief engine ok")


# Soft counts (compose.soft): a clip per pair, winning votes and pairwise opposition; abs, minimum,
# maximum; worst leaves out the diagonal
import compose as _cps
_H = np.zeros((2, 2, 2 * _methods_mod.MAXS + 1))
_z = _methods_mod.MAXS
_H[0, 1, _z + 1], _H[0, 1, _z + 4], _H[0, 1, _z - 2] = 3, 1, 2      # A over B by 1 (3 voters), by 4 (1); B by 2 (2)
_H[1, 0] = _H[0, 1][::-1]
_k2 = np.full((2, 2), 2.0)                                       # clip 2 points: 1 counts half, 2 or more whole
assert np.allclose(_cps.soft_counts(_H, _k2, "po"), [[0, 2.5], [2, 0]])
assert np.allclose(_cps.soft_counts(_H, _k2, "margins"), [[0, 0.5], [-0.5, 0]])
assert np.allclose(_cps.soft_counts(_H, _k2, "wv"), [[0, 2.5], [0, 0]])
_rs = np.random.default_rng(41)
for _t in range(100):
    _Bs2 = _rs.integers(0, _methods_mod.MAXS + 1, (int(_rs.integers(3, 30)), int(_rs.integers(3, 7)))).astype(float)
    _st = {_f: _methods_mod.FEATURES[_f][0](_Bs2).sum(axis=0) for _f in ("diffhist", "sum", "n")}
    _avg = _st["sum"] / len(_Bs2)
    _kd = 1 + np.abs(_avg[:, None] - _avg[None, :])
    _po = _cps.soft_counts(_st["diffhist"].reshape(len(_avg), len(_avg), -1).astype(float), _kd, "po")
    _mg = _cps.soft_counts(_st["diffhist"].reshape(len(_avg), len(_avg), -1).astype(float), _kd, "margins")
    assert np.allclose(_mg, _po - _po.T)                          # margins: support for minus support against
    # a numeric share as a clip: as the lab's soft margins (soft20 by the Soft Minimax feature)
    assert np.allclose(_cps.composed(_cps.parse("best(-worst(soft(0.2)))")).tally(_Bs2),
                       _cps.composed(_cps.parse("best(-worst(soft(1 + 0 * margins)))")).tally(_Bs2))
    # on a narrower field the same as the composition on the ballots restricted to that field
    _top3 = _cps.composed(_cps.parse('top(3, score) >> best(-worst(soft(1 + abs(diff(score / n)), "wv")))'))
    _w = _top3.tally(_Bs2)
    _F = sorted(np.argsort(-_Bs2.sum(axis=0), kind="stable")[:3])
    if len(set(_Bs2.sum(axis=0))) == _Bs2.shape[1]:              # no tie at the cut
        _full = _cps.composed(_cps.parse('best(-worst(soft(1 + abs(diff(score / n)), "wv")))')).tally(_Bs2[:, _F])
        assert np.allclose(_w[_F], _full) and np.isclose(_w.sum(), 1), (_Bs2.tolist(), _w, _full)
assert np.allclose(_cps.worst(_cps.margins).fn(np.array([[5.0, 1.0], [2.0, 7.0]]), None), [2, 1])   # diagonal left out
for _tx in ['best(-worst(soft(1 + abs(diff(score / n)), "wv")))', 'best(-worst(soft(0.4, "po")))',
            "best(-worst(minimum(margins, 3) + maximum(0, diff(score))))",
            "best(-worst(margins * (1 - abs(diff(share(score)))) + diff(share(score)) * n * abs(diff(share(score)))))"]:
    assert _cps.canonical(_tx) == _tx and _cps.canonical(_cps.canonical(_tx)) == _tx, _cps.canonical(_tx)
assert _cps.canonical('best(-worst(soft(0.2, "margins")))') == "best(-worst(soft(0.2)))"
for _tx, _msg in [('normalize >> best(-worst(soft(1 + abs(diff(score / n)))))', "not available after normalize"),
                  ('best(-worst(soft(0.2, "x")))', "soft counts margins, wv, po"),
                  ('best(-worst(soft(n)))', "soft needs a number"),
                  ('best(-worst(soft(2)))', "at most 1"),
                  ('ballots("rank") >> best(-worst(soft(0.2, "wv")))', "needs score ballots"),
                  ("best(abs(smith))", "abs needs values, pairs or a number")]:
    try:
        _cps.composed(_cps.parse(_tx))
        raise AssertionError(_tx)
    except _cps.CompositionError as _e:
        assert _msg in str(_e), (_tx, str(_e))
print("soft counts ok")


# The inertia engine (strategy/inertia.py): nobody able to change (all sincere): the sincere ballots; always
# strategic voters (inertia 0) change whenever a rule gains anything; the same run twice gives the same ballots
from strategy import respond as _resp
_ri = np.random.default_rng(51)
_ui = _ri.random((40, 4)) ** 2
_Mi = METHODS["Plurality"]
_bi, _, _ = _resp(_Mi, _ui, np.random.default_rng(1), rounds=3, engine="inertia", strategic=np.zeros(40, bool))
assert np.array_equal(_bi, _Mi.sincere(_ui))
_qi = _ri.random(40)
_b1 = _resp(_Mi, _ui, np.random.default_rng(2), rounds=3, engine="inertia", adaptive=_qi, strategic=np.zeros(40, bool))
_b2 = _resp(_Mi, _ui, np.random.default_rng(2), rounds=3, engine="inertia", adaptive=_qi, strategic=np.zeros(40, bool))
assert np.array_equal(_b1[0], _b2[0])
_b3 = _resp(_Mi, _ui, np.random.default_rng(2), rounds=3, engine="inertia", adaptive=_qi, strategic=np.zeros(40, bool),
            inertia=1e9)                                   # inertia too high for any change: sincere
assert np.array_equal(_b3[0], _Mi.sincere(_ui))
_cs = {}
_bf = _resp(_Mi, _ui, np.random.default_rng(3), rounds=2, engine="inertia", cstats=_cs)   # everyone at inertia 0
assert set(_cs) == {0, 1, 2} and 0 <= _cs[1]["changed"] <= 1 and _cs[0]["changed"] == 0
print("inertia engine ok")
