"""Counting many polls at once.

A voter who imagines 50 possible outcomes of a poll counts each of them, for every move they consider.
One after the other in Python (Method.decide, one row at a time) that is most of a run's time. The
functions here count all rows together with numpy.

A function in ROWS takes the summed features of all rows (as Method.unpack, with the rows in front:
s["sum"] is rows x candidates) and returns
    P      winner probabilities, rows x candidates
    sure   which rows it has decided (None: all).
Rows that are not sure (ties, near-ties, majority cycles where the rule needs its long way) are counted
by the method's own decide. So the rule itself stays written down once, in methods.py, and a function
here needs to know only the ordinary case. A method without an entry (new methods, compositions,
add-ons) is counted row by row, as always; an add-on can enter its own: many.ROWS[decide] = function.

tests/test_methods.py checks every entry against the row-by-row count."""
import numpy as np

import methods as M

NEAR = 1e-7        # values closer than this are left to decide (its own tolerances are at most 1e-8)
FEWEST_ROWS = 4    # fewer rows than this are counted one by one: nothing to gain


# ---------- helpers ----------
def winners(values):
    """uniform_max for every row: the highest value wins, ties share."""
    top = values >= values.max(axis=1, keepdims=True) - M.EPS
    return top / top.sum(axis=1, keepdims=True)


def one_hot(index, C):
    """Rows with a 1 for the candidate that wins there."""
    P = np.zeros((len(index), C))
    P[np.arange(len(index)), index] = 1.0
    return P


def margins(s, key="gt"):
    return s[key] - s[key].transpose(0, 2, 1)


def without_diagonal(A, value=0.0):
    """A copy of the pair tables A as floats, with `value` for a candidate against itself."""
    A = A.astype(float)
    c = np.arange(A.shape[1])
    A[:, c, c] = value
    return A


def beats_all(beats):
    """Where one candidate wins its match against every other (beats[row, a, b] > 0): (P, sure)."""
    won = without_diagonal(beats, np.inf).min(axis=2) > NEAR
    return won.astype(float), won.any(axis=1)


def top_two(values):
    """The two highest per row (first, second), and where that is clear without a tie."""
    order = np.argsort(-values, axis=1, kind="stable")
    ranked = np.take_along_axis(values, order, axis=1)
    clear = ranked[:, 0] - ranked[:, 1] > NEAR
    if values.shape[1] > 2:
        clear &= ranked[:, 1] - ranked[:, 2] > NEAR
    return order[:, 0], order[:, 1], clear


def runoff(values, matches):
    """The two highest by values meet; matches[row, a, b] > 0: a beats b."""
    a, b, sure = top_two(values)
    x = matches[np.arange(len(values)), a, b]
    return one_hot(np.where(x > 0, a, b), values.shape[1]), sure & (np.abs(x) > NEAR)


def climb(values, matches):
    """methods.bottom_two_runoff: in order of values, the lowest two meet and the winner climbs."""
    rows, C = np.arange(len(values)), values.shape[1]
    order = np.argsort(-values, axis=1, kind="stable")
    ranked = np.take_along_axis(values, order, axis=1)
    sure = (ranked[:, :-1] - ranked[:, 1:] > NEAR).all(axis=1)
    current = order[:, C - 1]
    for place in range(C - 2, -1, -1):
        challenger = order[:, place]
        x = matches[rows, current, challenger]
        sure &= np.abs(x) > NEAR
        current = np.where(x > 0, current, challenger)
    P, certain = beats_all(matches)               # whoever beats everyone wins from any place, ties or not
    return np.where(certain[:, None], P, one_hot(current, C)), sure | certain


def drop_lowest(alive, values, votes=False):
    """Who is out next: the lowest value among those alive. Returns the new alive and where it is clear.
    votes: the values are first-choice votes. Then a tie among candidates without any is clear too: they
    go one after the other, in any order, and pass nothing on."""
    v = np.where(alive, values, np.inf)
    two = np.partition(v, 1, axis=1)
    clear = two[:, 1] - two[:, 0] > NEAR
    if votes:
        clear |= (np.abs(two[:, 0]) <= NEAR) & (two[:, 1] <= NEAR) & (np.where(alive, v, 0).max(axis=1) > NEAR)
    alive = alive.copy()
    alive[np.arange(len(v)), v.argmin(axis=1)] = False
    return alive, clear


def among(first, transfer, alive, whole=False):
    """methods._Among for one set of remaining candidates per row: the first-choice votes of those alive
    (0 for the others), and where the numbers are safe (no division by a rounding remainder)."""
    out = transfer * ~alive[:, :, None]                          # votes of candidates who are out, x -> y
    if whole:
        return (first + out.sum(axis=1)) * alive, np.ones(len(first), bool)
    kept = out * alive[:, None, :]
    received = kept.sum(axis=2)
    safe = ((received > NEAR) | (np.abs(kept).max(axis=2) == 0)).all(axis=1)
    scale = np.where(received > NEAR, out.sum(axis=2) / np.where(received > NEAR, received, 1), 0.0)
    return (first + (kept * scale[:, :, None]).sum(axis=1)) * alive, safe


# ---------- highest number wins ----------
def highest(key):
    return lambda s: (winners(s[key].astype(float)), None)


def lottery(s):
    v = np.clip(s["sum"], 0, None)
    total = v.sum(axis=1, keepdims=True)
    return np.where(total > 0, v / np.where(total > 0, total, 1), 1 / v.shape[1]), None


def borda_er(s):
    return winners(s["gt"].sum(axis=2).astype(float)), None


def reciprocal(s):
    """methods.d_reciprocal_score on its poll reading: factions of one favourite each."""
    size, given = s["first_split"], s["favscore"]                # voters per faction, their score sums
    used, has = size != 0, size > 0
    C = size.shape[1]
    rating = np.where(has[:, :, None], given / np.where(has, size, 1)[:, :, None] / M.MAXS, 0.0)
    back = rating.transpose(0, 2, 1)
    factor = np.where(rating > 0, np.minimum(1.0, back / np.where(rating > 0, rating, 1)), 1.0)
    factor = np.where(np.eye(C, dtype=bool) | ~has[:, None, :], 1.0, factor)
    return winners((given * factor * used[:, :, None]).sum(axis=1)), None


# ---------- pairwise ----------
def condorcet(s):
    """For any rule that elects a Condorcet winner: decides those rows, leaves the cycles."""
    return beats_all(margins(s))


def minimax(s):
    return winners(-np.clip(margins(s), 0, None).max(axis=1).astype(float)), None


def copeland(s):
    m = margins(s)
    return winners((m > 0).sum(axis=2) + 0.5 * ((m == 0).sum(axis=2) - 1)), None


def worst_votes(s):
    """Per candidate the votes for the rival in its worst defeat, and its largest opposition."""
    gt = without_diagonal(s["gt"])
    return np.where(gt > gt.transpose(0, 2, 1), gt, 0.0).max(axis=1), gt.max(axis=1)


def minimax_wv(s):
    return winners(-worst_votes(s)[0]), None


def mmpo(s):
    return winners(-worst_votes(s)[1]), None


def mmpowv(s):
    defeat, opposition = worst_votes(s)
    n = s["n"][:, None]
    return winners((1 - defeat / n) * (1 - opposition / n)), None


def mmwv_plus_score(s):
    n = s["n"][:, None]
    return winners(s["sum"] / (n * M.MAXS) - worst_votes(s)[0] / n), None


def mmwv_times_score(s):
    n = s["n"][:, None]
    return winners(s["sum"] / (n * M.MAXS) * (1 - worst_votes(s)[0] / n)), None


def soft_minimax(key):
    return lambda s: (winners(without_diagonal(s[key], np.inf).min(axis=2)), None)


def _kemeny(s):
    gt = without_diagonal(s["gt"])
    C = gt.shape[1]
    members, layers = M._kemeny_layers(C)
    bits = 1 << np.arange(C)
    over = gt @ members.T.astype(float)                           # over[row, c, R]: votes for c over those in R
    best = np.zeros((len(gt), 1 << C))
    for sets in layers[:-1]:
        without = sets[None, :] & ~bits[:, None]
        best[:, sets] = np.where(members[sets].T, over[:, :, sets] + best[:, without], -np.inf).max(axis=1)
    full = (1 << C) - 1
    value = over[:, :, full] + best[:, full & ~bits]
    two = np.partition(value, C - 2, axis=1)
    return winners(value), two[:, C - 1] - two[:, C - 2] > NEAR


def kemeny(s):
    """_kemeny in blocks of rows: its table over all sets of candidates must fit the processor's cache."""
    gt = s["gt"]
    block = max(1, 50000 // 2 ** gt.shape[1])
    parts = [_kemeny({**s, "gt": gt[i:i + block]}) for i in range(0, len(gt), block)]
    return np.concatenate([P for P, _ in parts]), (None if parts[0][1] is None else np.concatenate([x for _, x in parts]))


def condorcet_else(loser, sign):
    """The Condorcet winner (loser: the Condorcet loser), else the highest sign x total."""
    def count(s):
        m = margins(s)
        P, found = beats_all(-m if loser else m)
        no_near_tie = (np.abs(without_diagonal(m, np.inf)) > NEAR).all(axis=(1, 2))
        return np.where(found[:, None], P, winners(sign * s["sum"].astype(float))), found | no_near_tie
    return count


def smith_then(key):
    """The highest s[key] in the Smith set."""
    def count(s):
        reach = margins(s) >= 0
        for k in range(reach.shape[1]):
            reach = reach | (reach[:, :, [k]] & reach[:, [k], :])
        return winners(np.where(reach.all(axis=2), s[key], -np.inf)), None
    return count


def sict(s):
    gt = s["gt"]
    back = gt.transpose(0, 2, 1)
    p = gt + s["eqbot"] > back + s["eqtop"]
    p_back = p.transpose(0, 2, 1)
    beats = ((p & ~p_back) | (p & p_back & (gt > back))) & ~np.eye(gt.shape[1], dtype=bool)
    unbeaten = ~beats.any(axis=1)
    none = ~unbeaten.any(axis=1, keepdims=True)
    return winners(np.where(unbeaten | none, s["top"], -1.0)), None


# ---------- eliminations ----------
def irv(first_key, transfer_key, whole=False):
    def count(s):
        first, transfer = s[first_key], s[transfer_key]
        alive = np.ones(first.shape, bool)
        sure = np.ones(len(first), bool)
        for _ in range(first.shape[1] - 1):
            votes, safe = among(first, transfer, alive, whole)
            alive, clear = drop_lowest(alive, votes, votes=True)
            sure &= safe & clear
        return alive.astype(float), sure
    return count


def coombs(s):
    first, last = s["first_split"], s["last"]
    alive = np.ones(first.shape, bool)
    sure, P, done = np.ones(len(first), bool), np.zeros(first.shape), np.zeros(len(first), bool)
    for _ in range(first.shape[1] - 1):
        votes, safe = among(first, s["transfer"], alive)
        lead = votes.max(axis=1) - votes.sum(axis=1) / 2
        ends = ~done & (lead > 0)                                 # a majority of the first choices
        P[ends] = one_hot(votes.argmax(axis=1), first.shape[1])[ends]
        sure &= done | (safe & (np.abs(lead) > NEAR))
        done |= ends
        lasts, safe = among(last, s["lasttransfer"], alive)
        alive, clear = drop_lowest(alive, -lasts)
        sure &= done | (safe & clear)
    return np.where(done[:, None], P, alive), sure


def baldwin(s):
    alive = np.ones(s["gt"].shape[:2], bool)
    gt, sure = without_diagonal(s["gt"]), np.ones(len(alive), bool)
    for _ in range(alive.shape[1] - 1):
        alive, clear = drop_lowest(alive, (gt * alive[:, None, :]).sum(axis=2))
        sure &= clear
    return alive.astype(float), sure


def nanson(s):
    alive = np.ones(s["gt"].shape[:2], bool)
    gt, sure = without_diagonal(s["gt"]), np.ones(len(alive), bool)
    for _ in range(alive.shape[1] - 1):
        points = (gt * alive[:, None, :]).sum(axis=2) * alive
        above = points - (points.sum(axis=1) / np.maximum(alive.sum(axis=1), 1))[:, None]
        more = alive.sum(axis=1) > 1
        sure &= ~more | ((np.abs(above) > NEAR) | ~alive).all(axis=1)
        alive = np.where(more[:, None], alive & (above > 0), alive)
    return alive.astype(float), sure & (alive.sum(axis=1) == 1)


# ---------- runoffs between two ----------
def top_two_runoff(key, pairs="gt"):
    return lambda s: runoff(s[key].astype(float), margins(s, pairs))


def majority_or_runoff(s):
    """Two rounds: more than half of the voters decide at once, else the top two meet."""
    marks = s["app"].astype(float)
    P, sure = runoff(marks, margins(s, "runoff_gt"))
    at_once = marks.max(axis=1) > s["n"] / 2
    return np.where(at_once[:, None], winners(marks), P), sure | at_once


def supplementary(s):
    first, pairs = s["first"], s["firstsecond"]
    rows, C = np.arange(len(first)), first.shape[1]
    a, b, sure = top_two(first)
    second = pairs * (~(one_hot(a, C) + one_hot(b, C)).astype(bool))[:, :, None]     # ballots whose first is out
    second = second.sum(axis=1)
    x = first[rows, a] + second[rows, a] - first[rows, b] - second[rows, b]
    return one_hot(np.where(x > 0, a, b), C), sure & (np.abs(x) > NEAR)


def three_two_one(s):
    n, good, score = s["n"][:, None], s["ge2"], s["sum"]
    rows, C = np.arange(len(good)), good.shape[1]
    span = 2 * n + 1
    value = good * span + score
    order = np.argsort(-value, axis=1, kind="stable")
    ranked = np.take_along_axis(value, order, axis=1)
    sure = (ranked[:, :-1] - ranked[:, 1:] > NEAR).all(axis=1)
    semi = one_hot(order[:, 0], C) + one_hot(order[:, 1], C)
    if C > 2:
        third = order[:, 2]
        semi[rows, third] = good[rows, third] >= good[rows, order[:, 0]] / 2
    P, clear = runoff(np.where(semi > 0, -s["eq0"] * span + score, -1e300), margins(s))
    return P, sure & clear


def trash(s):
    """methods.d_trash: the runners-up by first and by last places; the one ranked lower by more wins."""
    _, a, clear_a = top_two(s["first"])
    _, b, clear_b = top_two(-s["last"])
    x = margins(s)[np.arange(len(a)), a, b]
    return one_hot(np.where(x < 0, a, b), s["first"].shape[1]), clear_a & clear_b & ((a == b) | (np.abs(x) > NEAR))


# ---------- the lowest two meet, the winner climbs ----------
def btr(s):
    return climb(s["sum"], margins(s))


def btr_with_values(key, scale=None):
    """Each match by margin + difference of s[key] (divided by the top score where scale is given)."""
    def count(s):
        v = s[key].astype(float)
        difference = v[:, :, None] - v[:, None, :]
        return climb(v, margins(s) + (difference / M.MAXS if scale else difference))
    return count


def ic_mars(s):
    m, v = margins(s), s["sum"]
    m = np.sign(m) * np.clip(np.abs(m) - s["eqtop"], 0, None)
    return climb(v, m + (v[:, :, None] - v[:, None, :]) / M.MAXS)


def esr_mars(s):
    """ESR-MARS on its poll reading: MARS among the candidates leading at some depth (methods.d_esr)."""
    levels, score = s["levels"], s["sum"].astype(float)
    C = score.shape[1]
    points = np.cumsum(np.arange(levels.shape[1], 0, -1.0)[:, None] * levels, axis=1)
    inside = (points >= points.max(axis=2, keepdims=True) - M.EPS).any(axis=1)
    matches = margins(s) + (score[:, :, None] - score[:, None, :]) / M.MAXS
    # the others come last in the order and lose every match, so they change nothing
    number = np.arange(C)
    rank = np.where(inside, 0, 1 + number)
    lost = rank[:, None, :] - rank[:, :, None]
    matches = np.where(inside[:, :, None] & inside[:, None, :], matches, lost)
    return climb(np.where(inside, score, -1e6 * (1 + number)), matches)


def stlr(s):
    return runoff(s["sum"], margins(s, "levelled"))


# ---------- grades and majorities ----------
def common_totals(grades):
    """methods._common_total for every row."""
    g = np.clip(grades.astype(float), 0, None)
    rounded = np.rint(g)
    totals = rounded.sum(axis=2)
    whole = (np.abs(g - rounded) <= 1e-8 + 1e-5 * np.abs(rounded)).all(axis=(1, 2)) & \
        (totals == totals[:, :1]).all(axis=1)
    sums = g.sum(axis=2)
    n = np.maximum(1, np.rint(sums.mean(axis=1))).astype(int)[:, None]
    has = sums > 0
    x = np.where(has[:, :, None], g * n[:, :, None] / np.where(has, sums, 1)[:, :, None], n[:, :, None] / g.shape[2])
    floor = np.floor(x).astype(int)
    order = np.argsort(-(x - floor), axis=2, kind="stable")       # largest remainders first
    more = n - floor.sum(axis=2)
    extra = np.zeros_like(floor)
    np.put_along_axis(extra, order, (np.arange(g.shape[2]) < more[:, :, None]).astype(int), axis=2)
    return np.where(whole[:, None, None], rounded.astype(int), floor + extra)


def leximax(sequences):
    """sequences[row, c, j]: the highest at j = 0 wins, ties by the next j, still tied: shared."""
    alive = np.ones(sequences.shape[:2], bool)
    for j in range(sequences.shape[2]):
        value = np.where(alive, sequences[:, :, j], -np.inf)
        alive &= value >= value.max(axis=1, keepdims=True) - M.EPS
        if (alive.sum(axis=1) == 1).all():
            break
    return alive / alive.sum(axis=1, keepdims=True)


def majority_judgment(s):
    h = common_totals(s["grades"])
    voters = h[:, 0].sum(axis=1)
    cumulative = np.cumsum(h, axis=2)
    P = np.zeros(h.shape[:2])
    for n in np.unique(voters):                                   # nearly always the same number
        rows = np.flatnonzero(voters == n)
        alive = np.ones((len(rows), h.shape[1]), bool)
        for place in M.mj_order(int(n)):                          # the medians, one after the other
            grade = np.where(alive, (cumulative[rows] <= place).sum(axis=2), -1)
            alive &= grade == grade.max(axis=1, keepdims=True)
            decided = alive.sum(axis=1) == 1
            P[rows[decided]] = alive[decided]
            rows, alive = rows[~decided], alive[~decided]
            if not len(rows):
                break
        P[rows] = alive / alive.sum(axis=1, keepdims=True)
    return P, None


def majority_approval(s):
    h = common_totals(s["grades"])
    n = h[:, 0].sum(axis=1)[:, None]
    at_least = np.cumsum(h[:, :, ::-1], axis=2)[:, :, ::-1]
    top = h.shape[2] - 1
    value, open_ = at_least[:, :, 0].astype(float), np.ones(len(h), bool)
    for g in range(top, -1, -1):
        majority = at_least[:, :, g] > n / 2
        here = open_ & majority.any(axis=1)
        above = at_least[:, :, min(g + 1, top)]
        value[here] = np.where(majority, above * (n + 1) + at_least[:, :, g], -1.0)[here]
        open_ &= ~here
    return winners(value), None


def majority_choice(s):
    n, good, approved = s["n"][:, None], s["ge2"], s["ge1"]
    level = np.where((good > n / 2).any(axis=1, keepdims=True), good, approved)
    majority = level > n / 2
    none = ~majority.any(axis=1, keepdims=True)                   # then everyone has the last grade or better
    return winners(np.where(majority | (none & (n > 0)), approved, -1.0)), None


def depth_maximin(s):
    levels = s["levels"]                                          # rows x levels x candidates
    weight = np.arange(levels.shape[1], 0, -1.0)[:, None]
    values = np.cumsum(weight * levels, axis=1) / np.cumsum(weight, axis=0)
    return leximax(np.sort(values, axis=1).transpose(0, 2, 1)), None


def mdda(s):
    beaten = (s["gt"] > s["n"][:, None, None] / 2).any(axis=1)
    keep = ~beaten | beaten.all(axis=1, keepdims=True)
    return winners(np.where(keep, s["pos"], -1.0)), None


def mampo(s):
    approved = s["pos"].astype(float)
    majority = approved > s["n"][:, None] / 2
    opposition = s["gt"].max(axis=1).astype(float)
    return winners(np.where(majority.any(axis=1, keepdims=True),
                            np.where(majority, -opposition, -np.inf), approved)), None


# ---------- which function counts which rule ----------
ROWS = {          # Method.decide -> function above
    M.d_sum: highest("sum"), M.d_dowdall: highest("dowdall"), M.d_borda_er: borda_er,
    M.d_minimax: minimax, M.d_copeland: copeland, M.d_minimax_wv: minimax_wv, M.d_mmpo: mmpo, M.d_mmpowv: mmpowv,
    M.d_mmwv_plus_score: mmwv_plus_score, M.d_mmwv_times_score: mmwv_times_score, M.d_kemeny: kemeny,
    M.d_ranked_pairs: condorcet, M.d_schulze: condorcet, M.d_copeland_margins: condorcet, M.d_black: condorcet_else(False, 1),
    M.d_cw_else_score_loser: condorcet_else(False, -1), M.d_cl_else_score_winner: condorcet_else(True, 1),
    M.d_smith_score: smith_then("sum"), M.d_smith_approval: smith_then("cutapp"), M.d_sict: sict,
    M.d_baldwin: baldwin, M.d_nanson: nanson,
    M.d_star: top_two_runoff("sum"), M.d_stlr: stlr, M.d_supplementary: supplementary, M.d_trash: trash,
    M.d_two_round: majority_or_runoff, M.d_approval_two_round_if_needed: majority_or_runoff,
    M.d_approval_two_round: top_two_runoff("app", "runoff_gt"),
    M.d_score_two_round: top_two_runoff("run_sum", "runoff_gt"), M.d_321: three_two_one,
    M.d_btr: btr, M.d_mars: btr_with_values("sum", scale=True), M.d_ic_mars: ic_mars,
    M.d_mj: majority_judgment, M.d_mav: majority_approval, M.d_mca: majority_choice, M.d_dms: depth_maximin,
    M.d_mdda: mdda, M.d_mampo: mampo,
}
for name, function in {       # rules made by a function, found by the method that has them
        "ARA": btr_with_values("upper"), "ARA-Top": btr_with_values("maxs"), "ARA-C": btr_with_values("cutapp"),
        "Soft Minimax": soft_minimax("soft20"), "Soft Minimax-40": soft_minimax("soft40")}.items():
    ROWS[M.METHODS[name].decide] = function
_IRV = irv("first_split", "transfer")
_ER_IRV = irv("top", "transfer_whole", whole=True)
for name, function in {       # the poll readings (methods.POLL)
        "IRV": _IRV, "Inverse-IRV": _IRV, "IRV-3": _IRV, "ER-IRV": _ER_IRV, "Inverse-ER-IRV": _ER_IRV,
        "BTR-IRV": condorcet, "Benham": condorcet, "Coombs": coombs, "Reciprocal score": reciprocal,
        "DSC": highest("first_split"), "DAC": highest("top"), "Random ballot": lottery,
        "Soft Minimax-L": soft_minimax("soft20"), "Soft Minimax-D": soft_minimax("soft20")}.items():
    ROWS[M.POLL[name][1]] = function
ROWS[M.METHODS["ESR-MARS"].poll_view().decide] = esr_mars


def decide_rows(method, S, layout):
    """Winner probabilities for each row of summed features S (rows, d), as method.decide gives them."""
    count = ROWS.get(method.decide) if len(S) >= FEWEST_ROWS else None
    if count is None:
        return np.array([method.decide(method.unpack(x)) for x in S])
    s = {f: S[:, a:b].reshape((len(S),) + tuple(shape)) if shape else S[:, a] for f, a, b, shape in layout}
    P, sure = count(s)
    if sure is not None and not sure.all():
        rest = np.flatnonzero(~sure)
        P[rest] = [method.decide(method.unpack(S[i])) for i in rest]
    return P
