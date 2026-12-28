"""Look at the electorates a model draws, to see by eye whether something is off.

    python tools/show_electorates.py --model clusters ks ks-quinn --out look
    python tools/show_electorates.py --model ks --width 0.5 --ks-alpha 5 --out look-ks
    python tools/show_electorates.py --utility exp linear quadratic --out look-utility

Takes the electorate parameters of run.py (one value each, except --model and --utility, which may
list several values to compare side by side: every model with every utility form, each a row of
examples.png and a colour in summary.png) and writes into output/<out>/ (or the folder given):

    examples.png   a few elections per model (rows): voters as dots coloured by their favourite,
                   candidates as lettered circles, on the voters' first two principal components
                   (the plane in which their positions vary most). The Condorcet winner has a thick
                   ring; the candidate with the highest total utility is underlined in the title.
    summary.png    distributions over many elections, one colour per model:
                   - variance explained by the first k principal components (median over elections),
                     with the 70% line (a fit often taken as good, e.g. in Alós-Ferrer & Granić 2015)
                   - how many components reach 70% of the variance, per election
                   - favourite / least liked utility, per voter (how steep preferences are; only
                     when every utility shown is positive, --utility exp); otherwise the
                     utilities stretched per voter (least liked 0, favourite 1), as score ballots
                     see them
                   - all utilities u(voter, candidate)
                   - VSE lost by electing the Condorcet winner, per election
                   - distances from voters to candidates
    summary.txt    the same as numbers, plus how often a Condorcet winner exists and is the
                   utility winner, and the number of dimensions the model drew
    space.png      with --space: the space of outcomes the electorates offer, on the axes of the
                   method plots (VSE and SLE, 0 = random ballot, 100 = the best candidate), one row
                   per model:
                   - where the candidates lie: every candidate of every election, a density map;
                     each election weighted by its share of the denominators (as VSE and SLE sum
                     over elections), so the weighted mean of the candidates a rule elects is about
                     its VSE and SLE
                   - where the trade-off comes from: the elections in which the candidate with the
                     best margin against the smooth lottery is not the utility winner, each as the VSE lost by electing
                     the first and the SLE lost by electing the second, in units of an average
                     election's scale (so the mean over all elections is the loss of always
                     electing that candidate)
                   - how concentrated it is: the elections sorted by their part of the trade-off,
                     and the share of all of it the largest ones carry

Principal components are of the voters' positions. In the ks models every person weighs the
dimensions differently; the positions are scaled by the voters' average weights first, so the plot
shows the space roughly as an average voter sees it. Only the electorates are drawn: no methods, no
strategy, so this is fast.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the lab's modules
import plots   # noqa: F401  (the lab's plot style)
import matplotlib.pyplot as plt

from ballots import approves
from metrics import lottery_margins
from models import MODELS, draw_electorate
from run import out_path, check_folder
from scenario import Scenario

CATS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#c2417f"]
INK2, MUTED = plots.INK2, plots.MUTED


def scaled_positions(e):
    """Voter and candidate positions in a common space: scaled by the voters' average dimension
    weights where the model has weights (ks), else as drawn."""
    if e.voter_weights is None:
        return e.voters, e.cands
    w = e.voter_weights.mean(axis=0)
    return e.voters * w, e.cands * w


def components(X):
    """Principal components of the rows of X: (explained variance shares, projection on the first two)."""
    Xc = X - X.mean(axis=0)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    var = s ** 2
    share = var / var.sum() if var.sum() > 0 else np.ones_like(var)
    return share, vt[:2]


def stats(e):
    """Per-election properties (see the module docstring)."""
    u = e.u
    n, C = u.shape
    V, K = scaled_positions(e)
    share, _ = components(V)
    gt = (u[:, :, None] > u[:, None, :]).sum(axis=0)
    cw = np.flatnonzero((gt > gt.T).sum(axis=1) == C - 1)
    U = u.sum(axis=0)
    rb = np.bincount(u.argmax(axis=1), minlength=C) / n
    d = np.linalg.norm(V[:, None, :] - K[None, :, :], axis=2)
    return {"dims": V.shape[1], "share": share, "k70": int(np.searchsorted(np.cumsum(share), 0.7 - 1e-12) + 1),
            "fav_ratio": u.max(axis=1) / u.min(axis=1) if u.min() > 0 else None, "u": u.ravel(), "dist": d.ravel(),
            "stretched": ((u - u.min(axis=1, keepdims=True))
                          / np.maximum(np.ptp(u, axis=1, keepdims=True), 1e-12)).ravel(),
            "has_cw": len(cw) == 1, "cw_is_util": len(cw) == 1 and cw[0] == U.argmax(),
            "cw_loss": (U.max() - U[cw[0]], U.max() - rb @ U) if len(cw) == 1 else None}


def space_stats(e):
    """One election on the axes of the method plots: every candidate's total utility and margin against the smooth lottery
    relative to the random ballot, the denominators of VSE and SLE (best candidate minus random
    ballot), and the utility winner and the candidate with the best against the smooth lottery. None if the random
    ballot is already the best on either axis (nothing to normalise by)."""
    u = e.u
    n, C = u.shape
    U, m = u.sum(axis=0), lottery_margins(u)
    rb = np.bincount(u.argmax(axis=1), minlength=C) / n
    du, dw = U.max() - rb @ U, m.max() - rb @ m
    if du <= 1e-12 or dw <= 1e-12:
        return None
    return {"U": U - rb @ U, "m": m - rb @ m, "du": du, "dw": dw, "uw": int(U.argmax()), "mw": int(m.argmax())}


SPACE_LOW = -200     # the density map's lower edge (%); candidates further down are drawn at the edge


def space_summary(R):
    """Per model: the candidates as points (%), their weights, the trade-off per election, and its
    concentration (see draw_space)."""
    R = [r for r in R if r is not None]
    mdu, mdw = np.mean([r["du"] for r in R]), np.mean([r["dw"] for r in R])
    X, Y, Wt, cost = [], [], [], []
    for r in R:
        w = 0.5 * (r["du"] / mdu + r["dw"] / mdw)
        X += list(100 * r["U"] / r["du"]); Y += list(100 * r["m"] / r["dw"]); Wt += [w] * len(r["U"])
        # VSE lost electing the best-margin candidate, SLE lost electing the utility winner (absolute, and
        # as % of the election's denominators)
        cv, cw = r["du"] - r["U"][r["mw"]], r["dw"] - r["m"][r["uw"]]
        cost.append((cv, cw, 100 * cv / r["du"], 100 * cw / r["dw"], w))
    cost = np.array(cost)
    tot_du, tot_dw = sum(r["du"] for r in R), sum(r["dw"] for r in R)
    return {"x": np.array(X), "y": np.array(Y), "w": np.array(Wt), "cost": cost, "elections": len(R), "mdu": mdu, "mdw": mdw,
            "same": float(np.mean(cost[:, 0] <= 1e-12)),
            "vse_at_best_sle": 100 * (1 - cost[:, 0].sum() / tot_du), "wme_at_best_vse": 100 * (1 - cost[:, 1].sum() / tot_dw)}


def concentration(c):
    """Share of elections (largest first) against the share of the total they carry."""
    c = np.sort(c)[::-1]
    return np.arange(1, len(c) + 1) / len(c), np.cumsum(c) / max(c.sum(), 1e-12)


def carry_half(c):
    """The smallest share of elections that carries half of the total."""
    f, cum = concentration(c)
    return float(f[np.searchsorted(cum, 0.5)])


def draw_space(models, T, path):
    fig, axs = plt.subplots(len(models), 3, figsize=(15, 4.6 * len(models)), squeeze=False)
    for row, name in zip(axs, models):
        t = T[name]
        ax = row[0]
        x, y = np.clip(t["x"], SPACE_LOW, 100), np.clip(t["y"], SPACE_LOW, 100)
        h = ax.hist2d(x, y, bins=60, range=[[SPACE_LOW, 100], [SPACE_LOW, 100]], weights=t["w"], cmap="Blues",
                      norm=plt.matplotlib.colors.LogNorm(), cmin=1e-9)
        fig.colorbar(h[3], ax=ax, label="weighted candidates (log)")
        ax.plot([0], [0], "x", color=INK2)
        ax.annotate("random ballot", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7, color=INK2)
        ax.axhline(100, color=MUTED, lw=0.6); ax.axvline(100, color=MUTED, lw=0.6)
        ax.set_xlabel("VSE of the candidate (%)"); ax.set_ylabel("SLE of the candidate (%)")
        ax.set_title(f"{name}: where the candidates lie ({t['elections']} elections)", fontsize=9)
        ax = row[1]
        c = t["cost"][t["cost"][:, 0] > 1e-12]
        # each election's loss in units of the average election's denominator: the mean over all elections
        # (those without a trade-off count 0) is the loss of always electing that candidate
        ax.scatter(100 * c[:, 0] / t["mdu"], 100 * c[:, 1] / t["mdw"], s=10, alpha=0.45, color=MODEL_COLOURS[0],
                   edgecolor="none")
        ax.set_xlabel("VSE lost electing the best against the smooth lottery\n(% of an average election's VSE scale)")
        ax.set_ylabel("SLE lost electing the utility winner\n(% of an average election's SLE scale)")
        ax.set_title(f"where the trade-off comes from: {100 * (1 - t['same']):.0f}% of elections "
                     f"(the rest: one candidate best on both)", fontsize=9)
        ax = row[2]
        for k, lab, col in ((0, "VSE lost by the best against the smooth lottery", MODEL_COLOURS[0]),
                            (1, "SLE lost by the utility winner", MODEL_COLOURS[1])):
            f, cum = concentration(t["cost"][:, k])
            ax.plot(100 * f, 100 * cum, color=col, label=f"{lab}: half in {100 * carry_half(t['cost'][:, k]):.1f}% of elections")
        ax.plot([0, 100], [0, 100], color=MUTED, lw=0.6, ls="--")
        ax.set_xlabel("elections, largest part first (%)"); ax.set_ylabel("share of the whole trade-off (%)")
        ax.set_title("how concentrated the trade-off is", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def space_text(models, T):
    L = ["Space of outcomes (--space): candidates on the axes of the method plots"]
    for name in models:
        t = T[name]
        L.append(f"  {name}: {t['elections']} elections; one candidate best on both in {100 * t['same']:.1f}%; "
                 f"electing the best against the smooth lottery always gives VSE {t['vse_at_best_sle']:.1f}, the utility winner "
                 f"always SLE {t['wme_at_best_vse']:.1f}; half of that VSE loss comes from "
                 f"{100 * carry_half(t['cost'][:, 0]):.1f}% of the elections, half of that SLE loss from "
                 f"{100 * carry_half(t['cost'][:, 1]):.1f}%")
    return "\n".join(L)


def draw_examples(models, scs, examples, seed, path):
    fig, axs = plt.subplots(len(models), examples, figsize=(3.1 * examples, 3.1 * len(models)), squeeze=False)
    for r, (name, sc) in enumerate(zip(models, scs)):
        for c in range(examples):
            ax = axs[r, c]
            e = draw_electorate(sc, np.random.default_rng([seed, c]))
            V, K = scaled_positions(e)
            share, comp = components(V)
            mean = V.mean(axis=0)
            pv, pk = (V - mean) @ comp.T, (K - mean) @ comp.T
            if pv.shape[1] < 2:                                    # one dimension: spread on y = 0
                pv, pk = np.c_[pv, np.zeros(len(pv))], np.c_[pk, np.zeros(len(pk))]
            u = e.u
            fav = u.argmax(axis=1)
            colours = [CATS[f % len(CATS)] for f in fav]
            ax.scatter(pv[:, 0], pv[:, 1], s=9, c=colours, alpha=0.75, linewidths=0, zorder=2)
            C = u.shape[1]
            gt = (u[:, :, None] > u[:, None, :]).sum(axis=0)
            cw = np.flatnonzero((gt > gt.T).sum(axis=1) == C - 1)
            best = int(u.sum(axis=0).argmax())
            for k in range(C):
                ax.scatter(pk[k, 0], pk[k, 1], s=150, color=CATS[k % len(CATS)], edgecolors="#0b0b0b",
                           linewidths=2.2 if k in cw else 0.6, zorder=3)
                ax.text(pk[k, 0], pk[k, 1], "ABCDEFGHIJ"[k], ha="center", va="center", fontsize=7.5,
                        color="white", fontweight="bold", zorder=4)
            cw_txt = f"CW {'ABCDEFGHIJ'[cw[0]]}" if len(cw) == 1 else "no CW"
            ax.set_title(f"{cw_txt}, utility winner {'ABCDEFGHIJ'[best]}\n{V.shape[1]} dims, "
                         f"PC1+2 {share[:2].sum():.0%}", fontsize=8, fontweight="normal", color=INK2)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_aspect("equal", adjustable="datalim")
            if c == 0:
                ax.set_ylabel(name, fontsize=10, fontweight="bold", color="#0b0b0b")
    fig.suptitle("Example electorates: voters coloured by favourite, candidates lettered "
                 "(thick ring: Condorcet winner); first two principal components", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_summary(models, S, path):
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.6))
    ax = axs[0, 0]
    for i, name in enumerate(models):
        kmax = max(len(s["share"]) for s in S[name])
        cum = np.array([np.r_[np.cumsum(s["share"]), np.ones(kmax - len(s["share"]))] for s in S[name]])
        med = np.median(cum, axis=0)[:10]
        ax.plot(np.arange(1, len(med) + 1), med * 100, marker="o", ms=4, lw=2, color=MODEL_COLOURS[i], label=name)
    ax.axhline(70, color=MUTED, lw=1, ls="--")
    ax.set(xlabel="principal components", ylabel="variance explained (%, median)", ylim=(0, 102),
           title="Variance explained by the first k components")
    ax.legend(frameon=False)

    def hist(ax, key, title, xlabel, per_election=False, log=False, rng=None, bins=30):
        data = {n: (np.array([s[key] for s in S[n]]) if per_election else np.concatenate([s[key] for s in S[n]]))
                for n in models}
        allv = np.concatenate(list(data.values()))
        lo, hi = rng or (np.percentile(allv, 0.5), np.percentile(allv, 99.5))
        edges = np.geomspace(max(lo, 1e-3), hi, bins + 1) if log else np.linspace(lo, hi, bins + 1)
        for i, n in enumerate(models):          # values beyond the range are left out, not piled at the edge
            ax.hist(data[n], bins=edges, density=True, histtype="step", lw=2, color=MODEL_COLOURS[i], label=n)
        if log:
            ax.set_xscale("log")
            ticks = [t for t in (1, 1.5, 2, 3, 5, 10, 20, 50, 100) if edges[0] <= t <= edges[-1]]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:g}" for t in ticks])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set(title=title, xlabel=xlabel, ylabel="density")

    k70 = {n: np.array([s["k70"] for s in S[n]]) for n in models}
    ax = axs[0, 1]
    top = max(int(v.max()) for v in k70.values())
    width = 0.8 / len(models)
    for i, n in enumerate(models):
        counts = np.bincount(k70[n], minlength=top + 1)[1:] / len(k70[n]) * 100
        ax.bar(np.arange(1, top + 1) + (i - (len(models) - 1) / 2) * width, counts, width=width * 0.92,
               color=MODEL_COLOURS[i], label=n)
    ax.set(title="Components needed for 70% of the variance", xlabel="components", ylabel="elections (%)",
           xticks=range(1, top + 1))
    positive = all(s["fav_ratio"] is not None for n in models for s in S[n])
    if positive:
        hist(axs[0, 2], "fav_ratio", "Favourite ÷ least liked, per voter", "ratio (log scale)", log=True)
    else:                                   # linear or quadratic utility: negative, no ratio
        hist(axs[0, 2], "stretched", "Utilities stretched per voter\n(least liked 0, favourite 1)", "stretched utility",
             rng=(0, 1))
    hist(axs[1, 0], "u", "Utilities u(voter, candidate)", "utility", rng=(0, 1) if positive else None)
    # VSE lost by electing the Condorcet winner, in the elections where it is not the utility winner
    ax = axs[1, 1]
    edges = np.linspace(0, 100, 26)
    for i, n in enumerate(models):
        with_cw = [s for s in S[n] if s["cw_loss"] and s["cw_loss"][1] > 0]
        loss = np.array([s["cw_loss"][0] / s["cw_loss"][1] * 100 for s in with_cw])
        part = loss[loss > 1e-9]
        share = len(part) / max(len(loss), 1)
        ax.hist(np.minimum(part, 100), bins=edges, weights=np.full(len(part), 100 / max(len(loss), 1)),
                histtype="step", lw=2, color=MODEL_COLOURS[i], label=f"{n}: {share:.0%} of elections")
    ax.set(title="VSE lost electing the Condorcet winner,\nwhere it is not the utility winner",
           xlabel="% of (best − random ballot), per election (100+ in the last bin)", ylabel="elections with a CW (%)")
    ax.legend(frameon=False, fontsize=8)
    hist(axs[1, 2], "dist", "Distances voter – candidate", "distance (common space)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summary_text(models, scs, S, elections, seed):
    lines = [f"{elections} electorates per model, seed {seed}", ""]
    for name, sc in zip(models, scs):
        s = S[name]
        dims = np.array([x["dims"] for x in s])
        k70 = np.array([x["k70"] for x in s])
        cum2 = np.median([np.cumsum(x["share"])[min(1, len(x["share"]) - 1)] for x in s])
        cw = np.mean([x["has_cw"] for x in s])
        with_cw = [x for x in s if x["has_cw"]]
        cwu = np.mean([x["cw_is_util"] for x in with_cw]) if with_cw else float("nan")
        num = sum(x["cw_loss"][0] for x in with_cw)
        den = sum(x["cw_loss"][1] for x in with_cw)
        fr = np.median(np.concatenate([x["fav_ratio"] for x in s])) if all(x["fav_ratio"] is not None for x in s) else None
        lines += [f"{name}:",
                  f"  dimensions drawn          median {np.median(dims):.0f} (range {dims.min()}–{dims.max()})",
                  f"  components for 70%        median {np.median(k70):.0f} (range {k70.min()}–{k70.max()}); "
                  f"first two explain {cum2:.0%} (median)",
                  f"  Condorcet winner          {cw:.1%} of elections; also the utility winner in {cwu:.1%} of those",
                  f"  VSE lost electing it      {num / den:.1%} (ratio of sums, as VSE)" if den > 0 else "",
                  f"  favourite ÷ least liked   {fr:.2f} (median voter)" if fr is not None
                  else "  favourite ÷ least liked   — (utilities not all positive)", ""]
    return "\n".join(lines)


# ---------- the political space as voters' approvals show it (--sav) ----------
# Alós-Ferrer & Granić (2015), after Laslier (2006): candidates are close when the people who approve
# them overlap more than chance. Their results (cumulative share of inertia explained by 1-4
# dimensions, %), for comparison:
SAV_REFERENCE = {
    "Messel, 9 parties": [36.77, 53.97, 65.47, 75.58],
    "Konstanz, 11 parties": [24.23, 45.08, 57.42, 66.78],
    "Messel, 8 candidates": [35.46, 58.27, 72.60, 83.62],
    "Konstanz, 6 candidates": [53.97, 91.36, 98.34, 100.0],
}


def approvals(u, noise, rng):
    """Approval ballots: the lab's honest approval (ballots.approves): each voter approves the
    candidates above a personal threshold between their mean utility and their favourite, drawn
    uniformly per voter. With noise > 0 each utility is first blurred by a normal error of noise x the
    voter's own spread of utilities."""
    if noise > 0:
        u = u + rng.normal(0.0, 1.0, u.shape) * noise * u.std(axis=1, keepdims=True)
    return approves(u, rng.random(len(u))).astype(float)


def sav_space(A):
    """The space of the candidates from approval ballots A (voters x candidates), as in Laslier (2006)
    and Alós-Ferrer & Granić (2015):
      a(c)      how many voters approve c;  a(c, d)  how many approve both c and d
      r(c, d) = N a(c, d) / (a(c) a(d))     overlap relative to chance (1 = independent)
      squared distance = A' - B' ln r       with B' = 2 / alpha and A' set by the smallest alpha that
                                            keeps every distance non-negative; then only the ratios
                                            matter, and the distances are proportional to
                                            ln(r_max / r(c, d)) (the most overlapping pair at 0)
      classical multidimensional scaling of these squared distances: the eigenvalues' shares are the
      inertia explained by each dimension; only positive eigenvalues count as dimensions.
    Candidates nobody approves are left out. A pair nobody approves together would be infinitely far
    apart; it is counted (zero_pairs) and given half a voter instead.
    Returns (explained shares, number of positive eigenvalues, zero pairs)."""
    A = A[:, A.sum(axis=0) > 0]
    N, C = A.shape
    a = A.sum(axis=0)
    both = A.T @ A
    zero = int(((both == 0) & ~np.eye(C, dtype=bool)).sum() // 2)
    both = np.where(both == 0, 0.5, both)
    r = N * both / np.outer(a, a)
    off = ~np.eye(C, dtype=bool)
    D2 = np.where(off, np.log(r[off].max() / r), 0.0)       # proportional to the squared distances
    H = np.eye(C) - 1.0 / C
    G = -0.5 * H @ D2 @ H                                     # inertia matrix (double centring)
    mu = np.sort(np.linalg.eigvalsh(G))[::-1]
    pos = mu[mu > 1e-9 * max(mu.max(), 1e-12)]
    share = pos / pos.sum() if len(pos) else np.array([1.0])
    return share, len(pos), zero


def sav_stats(sc, elections, voters, noise, seed):
    """sav_space over `elections` electorates of `voters` voters each (seed: as run.py's streams)."""
    big = Scenario(**{**sc.__dict__, "n_voters": voters})
    out = []
    for e in range(elections):
        u = draw_electorate(big, np.random.default_rng([seed, e])).u
        A = approvals(u, noise, np.random.default_rng([seed, e, 17]))
        share, npos, zero = sav_space(A)
        out.append({"share": share, "npos": npos, "zero": zero,
                    "k70": int(np.searchsorted(np.cumsum(share), 0.7 - 1e-12) + 1)})
    return out


def draw_sav(models, T, cands, path):
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axs[0]
    for (label, ref), ls in zip(SAV_REFERENCE.items(), ["--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]):
        ax.plot(range(1, 5), ref, color=MUTED, lw=1.3, ls=ls, label=label)
    for i, n in enumerate(models):
        kmax = max(len(t["share"]) for t in T[n])
        cum = np.array([np.r_[np.cumsum(t["share"]), np.ones(kmax - len(t["share"]))] for t in T[n]])
        med = np.median(cum, axis=0)
        ax.plot(np.arange(1, len(med) + 1), med * 100, marker="o", ms=4, lw=2, color=MODEL_COLOURS[i], label=n)
    ax.axhline(70, color=MUTED, lw=0.8)
    ax.set(xlabel="dimensions", ylabel="inertia explained (%, median)", ylim=(0, 102),
           title=f"Space from approval ballots ({cands} candidates)\ngrey: Alós-Ferrer & Granić 2015")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax = axs[1]
    top = max(max(t["k70"] for t in T[n]) for n in models)
    width = 0.8 / len(models)
    for i, n in enumerate(models):
        k = np.array([t["k70"] for t in T[n]])
        counts = np.bincount(k, minlength=top + 1)[1:] / len(k) * 100
        ax.bar(np.arange(1, top + 1) + (i - (len(models) - 1) / 2) * width, counts, width=width * 0.92,
               color=MODEL_COLOURS[i], label=n)
    ax.set(title="Dimensions needed for 70% of the inertia", xlabel="dimensions", ylabel="elections (%)",
           xticks=range(1, top + 1))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sav_text(models, T, a):
    lines = [f"Space from approval ballots (--sav): {a.sav_elections} electorates of {a.sav_voters} voters "
             f"per model, {a.cands} candidates, approval noise {a.sav_noise}",
             "  cumulative inertia explained by 1, 2, 3, 4 dimensions (median, %); for comparison, "
             "Alós-Ferrer & Granić 2015:"]
    for label, ref in SAV_REFERENCE.items():
        lines.append(f"    {label:24s} " + "  ".join(f"{x:5.1f}" for x in ref))
    for n in models:
        kmax = max(len(t["share"]) for t in T[n])
        cum = np.median([np.r_[np.cumsum(t["share"]), np.ones(kmax - len(t["share"]))] for t in T[n]], axis=0)
        k70 = np.array([t["k70"] for t in T[n]])
        npos = np.array([t["npos"] for t in T[n]])
        zero = np.mean([t["zero"] > 0 for t in T[n]])
        lines.append(f"    {n:24s} " + "  ".join(f"{x * 100:5.1f}" for x in cum[:4])
                     + f"   dims for 70%: median {np.median(k70):.0f}; positive eigenvalues: median "
                       f"{np.median(npos):.0f}; elections with a pair nobody approves together: {zero:.0%}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Plots of the electorates a model draws (no methods).")
    ap.add_argument("--model", nargs="+", default=["noise"], choices=list(MODELS))
    ap.add_argument("--elections", type=int, default=300, help="electorates per model for the distributions")
    ap.add_argument("--examples", type=int, default=4, help="example electorates per model")
    ap.add_argument("--voters", type=int, default=99)
    ap.add_argument("--cands", type=int, default=6)
    ap.add_argument("--dims", type=int, default=6)
    ap.add_argument("--cluster-zipf", dest="zipf", type=int, default=0, choices=[0, 1])
    ap.add_argument("--cluster-count", dest="clusters", metavar="CLUSTER_COUNT", type=int, default=20)
    ap.add_argument("--cluster-spread", dest="spread", metavar="CLUSTER_SPREAD", type=float, default=0.5)
    ap.add_argument("--cluster-salience-exponent", dest="salience_exponent", metavar="CLUSTER_SALIENCE_EXPONENT", type=float, default=0.5)
    ap.add_argument("--cluster-fixed-variance", dest="fixed_variance", type=int, default=1, choices=[0, 1])
    ap.add_argument("--field-kappa", type=float, default=1.5)
    ap.add_argument("--field-salience", type=float, default=0.0)
    ap.add_argument("--noise-strength", type=float, default=5.0)
    ap.add_argument("--ks-alpha", type=float, default=1.5)
    ap.add_argument("--ks-cut", type=float, default=0.2)
    ap.add_argument("--ks-shared", type=int, default=0, choices=[0, 1])
    ap.add_argument("--width", type=float, default=0.7)
    ap.add_argument("--utility", nargs="+", default=["exp"], choices=["exp", "linear", "quadratic"],
                    help="utility of distance, as in run.py; several values are compared side by side")
    ap.add_argument("--cand-dispersion", type=float, default=1.0)
    ap.add_argument("--cand-shift", type=float, default=0.0)
    ap.add_argument("--cands-vote", type=int, default=1, choices=[0, 1],
                    help="1 (default): the candidates are voters, chosen among them; 0: drawn apart (run.py --cands-vote)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sav", action="store_true",
                    help="also map the candidates from approval ballots as Alós-Ferrer & Granić (2015) do (sav.png)")
    ap.add_argument("--sav-voters", type=int, default=1000, help="--sav: voters per electorate")
    ap.add_argument("--sav-elections", type=int, default=100, help="--sav: electorates per model")
    ap.add_argument("--sav-noise", type=float, default=1.0,
                    help="--sav: blur utilities before approving, x each voter's own utility spread (0 = none); "
                         "the default 1 leaves no pair of candidates that nobody approves together")
    ap.add_argument("--space", action="store_true",
                    help="also draw space.png: the candidates and the trade-off on the axes of the method plots")
    ap.add_argument("--out", default="electorates", help="folder (in output/ unless it has a directory)")
    a = ap.parse_args()

    out = out_path(a.out)
    check_folder(out, ["examples.png", "summary.png", "sav.png", "space.png", "summary.txt"])
    os.makedirs(out, exist_ok=True)
    combos = [(m, ut) for m in a.model for ut in a.utility]
    if len(combos) > len(MODEL_COLOURS):
        raise SystemExit(f"at most {len(MODEL_COLOURS)} models x utility forms at once ({len(combos)} given)")
    # one label per combination: the model, with the utility form when several are compared (or not exp)
    labels = [m if len(a.utility) == 1 and ut == "exp" else f"{m}, {ut}" for m, ut in combos]
    scs = [Scenario(a.voters, a.cands, a.dims, a.clusters, a.spread, a.width, a.zipf, a.cand_dispersion,
                    a.cand_shift, m, a.ks_alpha, a.ks_cut, a.ks_shared, salience="cluster" if a.salience_exponent > 0 else "none",
                    salience_exponent=a.salience_exponent, fixed_variance=a.fixed_variance,
                    field_kappa=a.field_kappa, field_salience=a.field_salience,
                    noise_strength=a.noise_strength, utility=ut, cands_vote=a.cands_vote)
           for m, ut in combos]
    # the same random streams as run.py: election e of seed s is the electorate run.py uses (the utility
    # form changes only the utilities, not the positions)
    S = {n: [stats(draw_electorate(sc, np.random.default_rng([a.seed, e]))) for e in range(a.elections)]
         for n, sc in zip(labels, scs)}
    draw_examples(labels, scs, a.examples, a.seed, os.path.join(out, "examples.png"))
    draw_summary(labels, S, os.path.join(out, "summary.png"))
    text = summary_text(labels, scs, S, a.elections, a.seed)
    if a.sav:
        T = {n: sav_stats(sc, a.sav_elections, a.sav_voters, a.sav_noise, a.seed) for n, sc in zip(labels, scs)}
        draw_sav(labels, T, a.cands, os.path.join(out, "sav.png"))
        text += "\n" + sav_text(labels, T, a) + "\n"
    if a.space:
        T = {n: space_summary([space_stats(draw_electorate(sc, np.random.default_rng([a.seed, e])))
                               for e in range(a.elections)]) for n, sc in zip(labels, scs)}
        draw_space(labels, T, os.path.join(out, "space.png"))
        text += "\n" + space_text(labels, T) + "\n"
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text)
    print(text)
    print(f"wrote {out}/: examples.png, summary.png, " + ("sav.png, " if a.sav else "") + ("space.png, " if a.space else "")
          + "summary.txt")


if __name__ == "__main__":
    main()
