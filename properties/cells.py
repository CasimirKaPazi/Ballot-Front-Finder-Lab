"""The winner of very many profiles at once, read from the count.

The boundaries between winners that count.py measures lie in flat sheets through the profile where
nobody votes (the rules are indifferent to the size of the electorate, up to what the count keeps of
it). The sheets cut the profiles into cells, and inside a cell the winner cannot change. So the winner
of a profile is known from the side of each sheet it lies on: the method itself is asked once per cell
and the answer kept. Sides are a matrix product, which makes thousands of profiles as cheap as one.

This holds as far as every sheet is known. To see that it does, a few of the profiles of every call
are also given to the method itself; where the answers differ, the boundary between the two profiles
is measured, its sheet taken in and the cells started again. `checked`, `wrong` and `unclear` (a
difference whose boundary could not be measured) say how that went. Rules whose boundaries are not flat
are not for this."""
import numpy as np

from .count import VOTERS


class Cells:
    def __init__(self, count, rng, audits=3):
        self.count, self.rng, self.audits = count, rng, audits
        self.planes = np.zeros((0, count.D))                  # the sheets: unit normals on the count's basis
        for nv in count.raw:
            self._plane(nv)
        self.table, self.rep = {}, {}                         # cell -> winner, and a profile in the cell
        self.version = 0                                      # goes up when a sheet is added
        self.checked = self.wrong = self.unclear = 0

    def _plane(self, nv):
        """Take in a normal unless its sheet is there already; True if it was new."""
        if len(self.planes) and np.abs(self.planes @ nv).max() > 1 - 1e-9:
            return False
        self.planes = np.vstack([self.planes, nv])
        return True

    def sides(self, W):
        """For numbers of voters per ballot W (profiles, ballots): which side of each sheet, as the
        signed distances (profiles, sheets)."""
        return (W @ self.count.coords) @ self.planes.T

    def winner(self, W):
        """The method's own answer for one profile W: the sole winner, or -1."""
        o = self.count.outcome((W * (VOTERS / W.sum())) @ self.count.F)
        return int(np.argmax(o)) if max(o) == 1 else -1

    def lookup(self, sides, profile):
        """Winners for the rows of `sides` (as from self.sides; rows, sheets). `profile(i)` gives the
        profile of row i, for the cells met for the first time and for the checks."""
        if sides.shape[1] > 62:
            raise ValueError("more than 62 sheets: the cells are not kept as whole numbers")
        code = (sides > 0) @ (1 << np.arange(sides.shape[1], dtype=np.int64))
        uniq, first, inv = np.unique(code, return_index=True, return_inverse=True)
        out = np.empty(len(uniq), int)
        for j, c in enumerate(uniq.tolist()):
            if c not in self.table:
                W = profile(int(first[j]))
                self.table[c], self.rep[c] = self.winner(W), W
            out[j] = self.table[c]
        win = out[inv]
        for i in self.rng.integers(len(code), size=self.audits):   # the method itself, on a few
            W = profile(int(i))
            real = self.winner(W)
            self.checked += 1
            if real >= 0 and win[i] >= 0 and real != win[i]:
                self.wrong += 1
                self._repair(W, self.rep[int(code[i])])
                break
        return win

    def _repair(self, Wa, Wb):
        """Two profiles of one cell with different winners: a sheet is missing between them."""
        scale = VOTERS / Wa.sum()
        nv = self.count.normal(self.rng, Wa * scale, Wb * (VOTERS / Wb.sum()))
        if nv is None or not self._plane(nv):
            self.unclear += 1
            return
        self.count.add(nv)
        self.table, self.rep = {}, {}
        self.version += 1
