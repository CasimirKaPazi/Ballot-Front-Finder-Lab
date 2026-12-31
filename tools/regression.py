"""Regression check: does the simulator still give exactly the same numbers?

    python tools/regression.py            compare a few small fixed runs with regression.csv
    python tools/regression.py --update   write regression.csv anew (after a change that is meant to change results)

A refactor (moving code, renaming internals, splitting files) should not change a single number.
This script runs a few tiny conditions (a few elections each, every method including the
references, the Inverse-* methods and the add-ons, with the manipulation test) with fixed seeds, and compares every column
of every row with the stored reference, regression.csv. It takes about a minute.

    all equal                  nothing changed: the refactor kept the results
    differences                which methods and columns changed, with the first few values;
                               either a bug, or an intended change: then run --update and commit
                               regression.csv together with the change
    new / missing methods      listed, but not counted as differences: a method added (e.g. a new
                               add-on) or removed. --update takes them into the reference.
    new columns                listed, not counted: a column added to the results files (the values
                               already there are still compared). --update takes them in.

Numbers count as equal within a relative tolerance of 1e-9 (rounding in the last digits can differ
between numpy versions or machines); text columns must match exactly. The "version" column is not
compared. Rounding can also decide a near-tie differently on another machine (another BLAS kernel):
a voter choosing between two moves of equal value, so a share changes by one voter (1/25) and what follows
from it. Such differences are not a bug; the reference is best made on the machine that checks it (--update).
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the lab's modules
import run  # noqa: E402
from methods import METHODS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "regression.csv")
TOL = 1e-9
IGNORE = {"version"}

# The run parameters every condition starts from (small and fast), then what each condition changes.
BASE = {"voters": 25, "cands": 4, "model": "clusters", "dims": 3, "zipf": 1, "clusters": 3, "spread": 0.5,
        "ks_alpha": 1.5, "ks_cut": 0.2, "ks_shared": 0, "salience": "none", "salience_exponent": 1.0, "fixed_variance": 0, "field_kappa": 1.5, "field_salience": 0.0, "noise_strength": 3.0, "width": 1.0, "utility": "exp",
        "cand_dispersion": 1.0, "cand_shift": 0.0, "rounds": 2, "samples": 3,
        "strategic": 0.5, "adaptive": 0.0, "lazy": 0.0, "max_score": 5, "exits": 0, "clones": 0,
        "poll_size": 0, "poll_error": 2.0, "search": 4, "start": "honest", "seed": 7, "engine": "groups"}
CONDITIONS = [
    ("default", {}),                                          # poll rounds, full ballots
    ("five-cands", {"cands": 5, "seed": 8}),                  # odd candidate count, other seed
    ("lazy-score10", {"lazy": 0.4, "max_score": 10}),         # truncation / laziness and the score range
    ("nomination", {"exits": 1, "clones": 1, "rounds": 1}),   # strategic nomination
    ("race", {"exits": 1, "clones": 2, "rounds": 3, "race_cost": 0.0}),   # nomination in the race too
    ("previous", {"start": "previous"}),                      # first poll from a previous election
    ("ks", {"model": "ks", "exits": 1, "clones": 1}),         # Quinn's hierarchical model, with nomination (weights)
    ("ks-quinn", {"model": "ks-quinn"}),                      # the same, as in vse-sim's code
    ("field", {"model": "field", "dims": 6, "field_salience": 0.5, "exits": 1, "clones": 1}),
    ("salience", {"zipf": 0, "fixed_variance": 1, "salience": "cluster", "dims": 5, "exits": 1, "clones": 1}),
    ("noise", {"model": "noise", "dims": 5, "noise_strength": 5.0, "exits": 1, "clones": 1}),
    ("adaptive", {"strategic": 0.2, "adaptive": 0.6, "lazy": 0.4, "rounds": 3}),
    ("linear", {"utility": "linear", "exits": 1, "clones": 1}),   # linear utility, with nomination
    ("quadratic", {"utility": "quadratic"}),                     # quadratic utility
    # individual voters (the default engine: pooled from 2026-11-06, belief since 2026-12-24; the conditions above are the ranking groups)
    ("individual", {"engine": "arithmetic", "search": 0, "strategic": 0.2, "adaptive": 0.8, "rounds": 3}),
    ("individual-campaign", {"engine": "arithmetic", "campaign": 1.0, "coordination": 0.25, "search": 1, "strategic": 1.0,
                             "adaptive": 0.0, "rounds": 3}),           # with campaigns and discovery
    ("individual-previous", {"engine": "arithmetic", "search": 0, "start": "previous"}),
    ("individual-previous-nomination", {"engine": "arithmetic", "search": 0, "start": "previous", "exits": 1, "clones": 1,
                                        "rounds": 1}),       # the previous ballots carried to another field
    ("pooled", {"engine": "pooled", "search": 0, "strategic": 0.2, "adaptive": 0.8, "rounds": 3}),
    ("pooled-search", {"engine": "pooled", "search": 3, "strategic": 1.0, "adaptive": 0.0,
                       "rounds": 2}),                       # pooled discovery, with search
    ("pooled-previous", {"engine": "pooled", "search": 0, "start": "previous"}),
    ("belief", {"engine": "belief", "search": 0, "strategic": 0.2, "adaptive": 0.8, "rounds": 3}),   # the default since 2026-12-24
    ("exact", {"engine": "exact", "search": 0, "rounds": 2}),   # the exact response (a variant)
    # the ranking groups with risk and with campaigns, campaigns with the exact response (since 3.0.0)
    ("risk", {"risk": 1, "risk_tolerance": 0.2, "adaptive": 0.4, "strategic": 0.3, "rounds": 3}),
    ("groups-campaign", {"campaign": 1.0, "coordination": 0.3, "rounds": 3}),
    ("exact-campaign", {"engine": "exact", "campaign": 1.0, "coordination": 0.3, "search": 1, "rounds": 2}),
    ("cands-vote", {"voters": 9, "cands": 5, "cands_vote": 1, "exits": 1, "clones": 1, "rounds": 1}),   # candidates are voters
    ("cands-vote-biased", {"cands_vote": 1, "cand_shift": 0.5, "cand_dispersion": 0.7}),   # who stands, biased
]
ELECTIONS = 2


def simulate_all(workers=None):
    """All conditions, every method: rows with 'condition' as the first column."""
    names = list(METHODS)
    rows = []
    for label, change in CONDITIONS:
        p = {**BASE, **change}
        rows += [{"condition": label, **r} for r in run.simulate(p, ELECTIONS, workers, names, label=f"{label}: ",
                                                                  manipulation=True)]
    return rows


def key(r):
    return (r["condition"], str(r["rounds"]), str(r["election"]), r["method"], r["ballots"])


def same(a, b):
    """Two values from the CSV (as text) count as equal: numbers within TOL, else the same text."""
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    if np.isnan(x) and np.isnan(y):
        return True
    return abs(x - y) <= TOL * max(1.0, abs(x), abs(y))


def as_text(rows):
    """Rows as the CSV writer would store them, so new and stored values compare alike."""
    return [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]


def write(rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(REFERENCE, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def compare(new, old):
    """Print the differences; returns the number of differing values."""
    old_by = {key(r): r for r in old}
    new_by = {key(r): r for r in new}
    old_methods = {r["method"] for r in old}
    new_methods = {r["method"] for r in new}
    added, removed = sorted(new_methods - old_methods), sorted(old_methods - new_methods)
    if added:
        print(f"new methods (not in the reference, not compared): {', '.join(added)}")
    if removed:
        print(f"methods in the reference but not run any more: {', '.join(removed)}")
    diffs = {}                                     # (method, column) -> list of (row key, old, new)
    new_cols = set()
    for k, r in new_by.items():
        if r["method"] in added:
            continue
        o = old_by.get(k)
        if o is None:
            diffs.setdefault((r["method"], "(row missing in the reference)"), []).append((k, "", ""))
            continue
        for c in set(r) | set(o):
            if c in IGNORE:
                continue
            a, b = o.get(c), r.get(c)
            if a is None:                          # a column added since the reference: not compared
                new_cols.add(c)
            elif b is None:
                diffs.setdefault((r["method"], c), []).append((k, a, b))
            elif not same(a, b):
                diffs.setdefault((r["method"], c), []).append((k, a, b))
    for k, o in old_by.items():
        if o["method"] not in removed and k not in new_by:
            diffs.setdefault((o["method"], "(row not produced any more)"), []).append((k, "", ""))
    if new_cols:
        print(f"new columns (not in the reference, not compared): {', '.join(sorted(new_cols))}")
    n = sum(len(v) for v in diffs.values())
    if not diffs:
        return 0
    nm = len({m for m, _ in diffs})
    print(f"{n} differing values in {nm} method{'' if nm == 1 else 's'}:")
    for (m, c), v in sorted(diffs.items()):
        cond, rounds, e, _, ballots = v[0][0]
        extra = f" (and {len(v) - 1} more)" if len(v) > 1 else ""
        if v[0][1] is None or v[0][2] is None:
            what = "column only in the " + ("new run" if v[0][1] is None else "reference")
        else:
            what = f"{v[0][1]} -> {v[0][2]}"
        print(f"  {m:<24} {c:<22} {cond}, election {e}, {ballots}: {what}{extra}")
    return n


def main():
    ap = argparse.ArgumentParser(description="Compare a few small fixed runs with the stored reference.")
    ap.add_argument("--update", action="store_true", help="write regression.csv from this run")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    rows = as_text(simulate_all(a.workers))
    if a.update:
        write(rows)
        print(f"wrote {os.path.basename(REFERENCE)}: {len(rows)} rows, {len({r['method'] for r in rows})} methods")
        return
    if not os.path.exists(REFERENCE):
        sys.exit("no regression.csv yet: run  python tools/regression.py --update  once, on a version you trust")
    with open(REFERENCE, newline="") as f:
        old = list(csv.DictReader(f))
    n = compare(rows, old)
    if n:
        sys.exit("differences found (see above). After a change of the code that is meant to alter results: "
                 "python tools/regression.py --update. In unchanged code: a few can come from rounding on another "
                 "machine, many mean that something is wrong (docs/running.md, Checking changes)")
    print(f"all equal: {len(rows)} rows, {len({r['method'] for r in rows})} methods")


if __name__ == "__main__":
    main()
