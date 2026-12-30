"""Voters who value moves on a belief instead of a handful of polls (run.py --engine belief, since
2026-12-23): the moves, the decision and the learning of pooled discovery (pooled.answer_pooled), with
the round's polls replaced by many draws from one belief about the electorate. strategy.rounds calls
the engine (BeliefEngine) once per round."""
import copy

import numpy as np

from .pooled import PooledEngine, answer_pooled
from .polls import belief_precision, belief_weights, _leaders


WIDE_DRAWS = 400     # draws of each wider belief, used only to find the leading places


class Followers:
    """How many voters of their own type a voter expects to act as they do. Everyone starts with the
    guess --coordination; each round in which their type had a move that promised something, they see
    which share of the type voted insincerely, and average it in, the guess counting as one
    observation. A type expects the mean of its members'
    expectations, so that what voters saw stays with them when the poll's leading places change."""

    def __init__(self, n, guess):
        self.share = np.full(n, float(guess))
        self.seen = np.ones(n)

    def expected(self, members):
        return float(self.share[members].mean())

    def observe(self, members, share):
        self.seen[members] += 1
        self.share[members] += (share - self.share[members]) / self.seen[members]


class BeliefEngine(PooledEngine):
    """A poll tells a voter roughly how the others vote. What they believe is a distribution of possible
    electorates around it, and a move is worth its expected gain over all of them, not over the few
    that chance put into the simulated polls (with ten polls the most promising of a dozen moves is
    often only the luckiest: docs/journal.md, 2026-12-23).

    A draw from the belief is the last round's ballots with random weights (polls.belief_weights): a
    Dirichlet distribution as wide as the polls of the other engines (--poll-size, --poll-error).
    Every draw is a possible electorate; the widened polls of the other engines can contain negative
    counts, which make moves look good that no electorate rewards (push-over under IRV).

    How many of their type act alike is learned over the rounds (Followers).

    Moves do not lose trust when a round disappoints, as they do in the pooled engine (common.judge).
    That discounts promises that were only lucky; here promises are right on average, and since a
    disappointment counts up to three times and a pleasant surprise not at all, voters gave up good
    moves, often on one side of a race only.

    reversal: how much more it costs a voter to go against their own preferences than to vote insincerely
    without reversing any, as exaggeration does (--reversal): their personal cost (--honesty) is
    multiplied by 1 + reversal for the most dishonest ballot the format allows, and by less for milder
    ones. Ranking a disliked candidate first is thus dearer than moving a liked second choice up.

    draws: how many draws stand for the belief (--draws). They approximate an expectation: more
    draws only make it more exact, they do not mean that voters see more polls. With 50 a little luck is left,
    as with real voters, at about 1.4 times the run time of the pooled engine. The round's own polls
    (--samples) are not used."""
    OPTIONS = PooledEngine.OPTIONS + ("draws", "reversal")

    def __init__(self, ctx, draws=50, reversal=5.0, **options):
        super().__init__(ctx, **options)
        self.reversal = float(reversal)
        self.draws = int(draws)
        self.memory["followers"] = Followers(ctx.n, self.coordination)

    def round(self, r, polls):
        """One round: the new ballots (no campaigns: 0 followers, no candidate)."""
        ctx = self.ctx
        view, n, C = ctx.pm, ctx.n, ctx.C
        precision = belief_precision(n, ctx.m, ctx.poll_error)
        features = view.features(ctx.B)
        totals = belief_weights(n, precision, self.draws, self.rng) @ features

        def winners_at(j):
            """Winner chances per draw, for a belief 2**j times as wide (a quarter of the precision a step)."""
            if j == 0:
                return view.decide_many(totals, C)
            weights = belief_weights(n, precision / 4 ** j, min(self.draws, WIDE_DRAWS), self.rng)
            return view.decide_many(weights @ features, C)

        places = _leaders(winners_at, C, 3)
        if ctx.leaders is not None:
            ctx.leaders[r] = (places[0], places[1])
        self.memory["trust"], self.memory["last"] = {}, {}         # moves are not judged afterwards (see above)
        B, ctx.active = answer_pooled(ctx.method, view, ctx.u, ctx.B, ctx.sincere, totals, places,
                                      threshold=self.threshold, share=float(self.coordination), memory=self.memory,
                                      search=ctx.search, rng=self.rng, reversal=self.reversal)
        return B, 0.0, -1

    def tempted(self):
        """What every voter would answer the last round with if insincerity cost nothing: one more round,
        played by a copy of the engine without costs and without voters who are always sincere. The copy has
        its own state and random stream, so the election itself goes on as if nobody had asked."""
        free = copy.copy(self)
        free.ctx = copy.copy(self.ctx)
        free.ctx.leaders = None
        kept = {k: v for k, v in self.memory.items() if k in ("rendered", "worst")}     # the same in every round
        free.memory = kept | copy.deepcopy({k: v for k, v in self.memory.items() if k not in kept})
        free.rng = copy.deepcopy(self.rng)
        free.threshold, free.reversal = np.zeros(self.ctx.n), 0.0
        return free.round(0, None)[0]
