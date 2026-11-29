"""A method's properties from its definition alone (its ballot format and the features it is counted
from), with no electorate and no strategy: what its ballots and count can carry, and which criteria
it keeps. `analyse` gives them for one method; tools/information.py prints them and says what they mean."""
import time

import numpy as np

from methods import METHODS

from . import criteria, polytope, sincere, small
from .count import Count, lottery
from .formats import ENUMERATE

def analyse(name, C, seed=0, points=400, trials=2000, seconds=120, walls=400):
    """The row of one method for C candidates: a dict, or a string saying why there is none."""
    M = METHODS[name]
    if M.ballot not in ENUMERATE:
        return f"ballot format {M.ballot!r} has no entry in ENUMERATE"
    if M.full is not None or not M.feats or M.decide is None:
        return "counted from the ballots directly, no features"
    if M.delegate:
        return "delegation needs the candidates' own ballots"
    with M.applied():
        try:
            count = Count(M, C)
            rng = np.random.default_rng(seed)
            if lottery(count, rng):
                return "the outcome is a lottery"
            until = time.time() + seconds
            found = count.search(rng, points, until=until)
            exact = count.complete(rng, trials, until)
            count.settle()
            if not count.dim():
                return "no clean boundary between outcomes found (a count in whole steps, or too slow)"
            count.more_walls(rng, walls, time.time() + seconds / 2)
            crit = criteria.at_walls(count)
            crit["consistent"] = criteria.consistent(count, rng)
            honest = sincere.Honest(count, rng)
            crit.update(sincere.check(count, rng, until=time.time() + seconds, H=honest))
            crit.update(small.check(count, honest))
            crit["plain"] = honest.plain
            for k, w in crit["small"].items():                # what the small electorates show counts too
                if w is not None and crit[k] is True:
                    crit[k] = w
        except Exception as e:                                # a count this tool cannot drive
            return f"not analysed ({type(e).__name__}: {e})"
        lo, hi = count.rank()
        vert, counts, complete = polytope.vertices(count)
        return dict(method=name, cands=C, ballot=M.ballot, ballots=len(count.X), counts=counts,
                    vertices=len(vert), vertices_complete=complete, rank=lo, rank_features=hi, exact=exact,
                    level=polytope.level(count), symmetric=polytope.symmetric(count), equality=polytope.equality(count),
                    boundaries=found, walls=len(count.walls), vertex_ballots=count.X[vert], **crit)
