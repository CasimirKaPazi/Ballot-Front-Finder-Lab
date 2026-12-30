"""Pooled discovery (run.py --engine pooled, the default from 2026-11-06 to 2026-12-24): individual voters whose
moves are found and valued per type of voter, by their order of the poll's top three, counting the
round's polls again (answer_pooled); each voter then decides alone. strategy.rounds calls the engine
(PooledEngine) once per round."""
import numpy as np

from . import moves as mv
from .common import IndividualVoters, judge, aims, honest_first, _PollChances
from .measures import sincerity, worst_reversal, fidelity
from .polls import poll_totals, _widened, _leaders


POOL_LIBRARY = 8     # pooled discovery: moves a type keeps from its search (the most recent)


POOL_STEPS = 6       # pooled discovery: the longest move the search builds


def type_trust(trust, members, move_aims):
    """A type's trust in a move: its members' judgements pooled (common.judge), for each aim of the move,
    with one prior kept promise for the type as a whole; the least over the aims (1 if no member tried
    any of them). A member's record (rho, k) holds k - 1 judgements averaging (rho * k - 1) / (k - 1),
    so the pooled trust is (1 + sum of all members' judgements) / (1 + their number). A type learns
    from what its members saw: a move that backfired for some is trusted less by all, also by those
    who never made it."""
    out = 1.0
    for a in move_aims:
        total, count = 1.0, 1
        for v in members:
            rho, k = trust.get((int(v), a), (1.0, 1))
            total += rho * k - 1.0
            count += k - 1
        out = min(out, total / count)
    return out


def answer_pooled(method, count, u, B, sincere, polls_T, places, *, threshold, share, memory, search=0, rng=None,
                  reversal=None):
    """One round with pooled discovery (run.py --engine pooled). Discovery is shared, the
    decision individual:
    - Types: the voters by their order of the poll's places (up to three: the leaders and the next place,
      as the ranking groups find them), six types for three places.
    - Discovery: for each type the moves of the ranking groups (moves._naive: the naive exaggerations
      for the leader the type prefers against the other; moves._push: the push-over for the next place),
      each rendered by every voter of the type on their own utilities. A share `share` (--coordination)
      of the type's change of ballots (from what they voted in the last round) is added to each of the
      round's polls (polls_T: one row of totals per poll), and the polls are counted again: the winner
      chances the move promises. The type returning to its sincere ballots is counted the same way.
      Nobody sees individual ballots: discovery counts published totals, as anyone knowing the method can.
    - Search (search > 0, with rng): each type also tries `search` random proposals per round, each one
      random step (moves.random_move) after its best move so far (its sincere ballots if none gains),
      as the ranking groups search. A proposal that raises the type's mean gain (each voter's gain over
      the type's sincere ballots as a share of their utility range, all voters of the type) is kept in
      the type's library (memory["library"], per type: its order of the places; the POOL_LIBRARY most
      recent, moves of up to POOL_STEPS steps) and offered again in later rounds, published like the
      rest.
    - Decision: each strategic voter values every published move of their type by their own utilities
      against their type's sincere ballots (as a share of their utility range), its promise over the
      polls as they are weighted by their type's trust in it (type_trust: the judgements of all its
      members who made it, common.judge), and makes the most valuable move if that exceeds their cost
      (threshold), else votes sincerely. Among moves promising the same, the most honest
      (common.honest_first).
    - With `reversal` (belief engine, --reversal) a voter's cost is not the same for every move but
      threshold x (1 + reversal x R): R is how much further the ballot goes against their own preferences
      than their honest ballot does (measures.sincerity: 0 no pair reversed, 1 the most dishonest ballot
      the format allows). They make the move that gains most after its cost, if any gains.
    - With memory["followers"] (belief.Followers) `share` is not fixed: each type expects what its members
      saw their types do in the rounds before.
    Every voter of a type counts in its change, strategic or not: discovery does not know who follows.
    Returns the new ballots and the voters who vote strategically this round."""
    n, C = u.shape
    P0 = count.decide_many(polls_T, C).mean(axis=0)
    judge(u, _PollChances(P0), memory)
    newB = sincere.copy()
    memory["follow"] = np.zeros(C)
    active = np.zeros(n, bool)
    able = np.isfinite(threshold)
    for v in [v for v in memory.get("held", {}) if not able[v]]:
        memory["held"].pop(v)
    places = [c for c in places if c is not None]
    if len(places) < 2 or not able.any():
        return newB, active
    lo_u, hi_u = u.min(axis=1), u.max(axis=1)
    span = np.where(hi_u > lo_u, hi_u - lo_u, 1.0)
    F_cur = count.features(B)
    order = np.argsort(-u[:, places], axis=1, kind="stable")
    types = {}
    for v in range(n):
        types.setdefault(tuple(places[i] for i in order[v]), []).append(v)

    memo = {}

    def chances_all(changes):
        """Winner chances after each of the changes D of the totals, all counted in one go; the same change
        counted once per round (exactly equal)."""
        keys = [np.round(D, 9).tobytes() for D in changes]
        new = {key: D for key, D in zip(keys, changes) if key not in memo}
        if new:
            totals = polls_T[None] + np.array(list(new.values()))[:, None]            # changes x polls x features
            won = count.decide_many(totals.reshape(-1, polls_T.shape[1]), C)
            memo.update(zip(new, won.reshape(len(new), len(polls_T), C).mean(axis=1)))
        return [memo[key] for key in keys]

    def chances(D):
        return chances_all([D])[0]

    # What a move makes of a type's ballots depends on the voters' utilities alone, so it is kept from round to
    # round: {(type, move): (ballots, their features, how honest they are)}, as long as the candidates are the same.
    if memory.get("rendered", (None,))[0] is not u:
        memory["rendered"] = (u, {})
    rendered = memory["rendered"][1]

    if "worst" not in memory:                      # the same in every round
        memory["worst"] = worst_reversal(method, method.pref(u))
    followers = memory.get("followers")            # what each voter expects of their type (belief engine)

    def published(key):
        """The moves published for a type (its key: the order of the poll's places)."""
        A = min(places[:2], key=key.index)                   # the leader the type prefers
        Bo = places[1] if A == places[0] else places[0]
        moves = list(mv._naive(method.ballot, A, Bo))
        if len(places) > 2:
            moves += mv._push(method.ballot, A, Bo, places[2])
        return list(dict.fromkeys(moves + memory.setdefault("library", {}).setdefault(key, [])))

    def ballots(key, mem, m):
        """The ballots of a type's members after move m, and their features (m None: their sincere ballots)."""
        if (key, m) not in rendered:
            X = sincere[mem] if m is None else mv.render(method, u[mem], m, sincere[mem], *mv.own_params(mem))
            rendered[key, m] = X, count.features(X), {}
        return rendered[key, m]

    def honesty_of(key, mem, m):
        """Sincerity and fidelity of those ballots, worked out where they are needed."""
        X, _, known = ballots(key, mem, m)
        if not known:
            known["sincerity"] = sincerity(method, X, u[mem], memory["worst"][mem])
            known["changed"] = np.any(X != sincere[mem], axis=1)
        return known

    def fidelity_of(key, mem, m):
        known = honesty_of(key, mem, m)
        if "fidelity" not in known:
            known["fidelity"] = fidelity(method, ballots(key, mem, m)[0], u[mem], sincere[mem])
        return known["fidelity"]

    def change(key, mem, m, share):
        return share * (ballots(key, mem, m)[1] - F_cur[mem]).sum(axis=0)

    # first the moves of all types, counted together, then type by type what each voter makes of them
    types = {key: np.array(mem) for key, mem in types.items() if able[mem].any()}
    shares = {key: share if followers is None else followers.expected(mem) for key, mem in types.items()}
    moves_of = {key: published(key) for key in types}
    asked = [(key, m) for key in types for m in [None] + moves_of[key]]
    promise = dict(zip(asked, chances_all([change(key, types[key], m, shares[key]) for key, m in asked])))
    for key, mem in types.items():
        V, share, moves = mem[able[mem]], shares[key], moves_of[key]
        lib = memory["library"][key]
        P_s = promise[key, None]
        Us = u[mem] @ P_s
        Xs, Ps = [], []

        def tryout(m):
            X = ballots(key, mem, m)[0]
            P = promise[key, m] if (key, m) in promise else chances(change(key, mem, m, share))
            return X, P, float(np.mean((u[mem] @ P - Us) / span[mem])) if search > 0 else 0.0    # the type's mean gain

        best_m, best_g = (), 0.0
        for m in moves:
            X, P, g = tryout(m)
            Xs.append(X)
            Ps.append(P)
            if g > best_g + 1e-12:
                best_m, best_g = m, g
        if search > 0 and rng is not None:
            for _ in range(search):
                m = mv.random_move(best_m if len(best_m) < POOL_STEPS else best_m[:POOL_STEPS - 1], C, rng)
                if m in moves:
                    continue
                X, P, g = tryout(m)
                if g > best_g + 1e-12:
                    best_m, best_g = m, g
                    moves.append(m)
                    Xs.append(X)
                    Ps.append(P)
                    lib.append(m)
            del lib[:-POOL_LIBRARY]
        sel = able[mem]                                     # the strategic voters of the type
        U = u[V]
        before = U @ P0
        EU = np.stack([U @ P_s] + [U @ P for P in Ps])     # sincere first
        tr = memory.get("trust", {})
        for j in range(1, len(EU)):
            gain = EU[j] - before
            if not tr or not (gain > 0).any():          # nobody's trust shaken yet, or no gain to discount
                continue
            rho = type_trust(tr, mem, aims(moves[j - 1]))       # once per move: the type's lessons
            EU[j] = before + np.where(gain > 0, rho * gain, gain)
        rows = np.flatnonzero(sel)
        limit = threshold[V]
        worst = memory["worst"][V]
        if reversal is not None:                            # each move at its own cost: compare what is left
            honest = honesty_of(key, mem, None)["sincerity"][rows]
            for j, m in enumerate(moves, 1):
                known = honesty_of(key, mem, m)
                against = np.maximum(honest - known["sincerity"][rows], 0)
                changed = known["changed"][rows]
                EU[j] -= threshold[V] * (1 + reversal * against) * changed * span[V]
            limit = 1e-12                                   # above rounding: a move must leave something
        # equal promises: the most honest (honest_first)
        options = [None] + moves
        best = honest_first(method, EU, [sincere[V]] + [X[rows] for X in Xs], U, sincere[V], span[V], worst,
                            lambda j: (honesty_of(key, mem, options[j])["sincerity"][rows], fidelity_of(key, mem, options[j])[rows]))
        promised = {j: Ps[j - 1] for j in range(1, len(EU))}
        value = (EU[best, np.arange(len(V))] - EU[0]) / span[V]
        best = np.where(value > limit, best, 0)
        for i, v in enumerate(V):
            v = int(v)
            j = int(best[i])
            if j > 0:
                newB[v] = Xs[j - 1][np.flatnonzero(sel)[i]]
                memory["last"][v] = (moves[j - 1], float(U[i] @ promised[j] - before[i]), float(before[i]))
                memory.setdefault("held", {})[v] = moves[j - 1]
                active[v] = bool(np.any(newB[v] != sincere[v]))    # a move can leave a ballot as it is
            else:
                memory.setdefault("held", {}).pop(v, None)
        if followers is not None and (EU[1:] > EU[0] + 1e-9 * span[V]).any():    # a move was on offer
            followers.observe(mem, float(active[mem].mean()))
    return newB, active


class PooledEngine(IndividualVoters):
    """Pooled discovery, one round at a time: the round's polls as the ranking groups see them, their
    three leading places (polls._leaders), and answer_pooled."""

    def round(self, r, polls):
        """One round: the new ballots (no campaigns: 0 followers, no candidate)."""
        ctx = self.ctx
        pm, C = ctx.pm, ctx.C
        F, tot, WF = poll_totals(pm, ctx.B, polls, ctx.n, ctx.m)
        dev = ctx.poll_error * (WF - tot)           # the polls as the ranking groups see them
        places = _leaders(lambda j: pm.decide_many(_widened(tot, dev, j), C), C, 3)
        if ctx.leaders is not None:
            ctx.leaders[r] = (places[0], places[1])
        fol = self.coordination
        B, ctx.active = answer_pooled(ctx.method, pm, ctx.u, ctx.B, ctx.sincere, tot + dev, places,
                                      threshold=self.threshold, share=float(fol) if np.ndim(fol) == 0 else 0.25,
                                      memory=self.memory, search=ctx.search, rng=self.rng)
        return B, 0.0, -1
