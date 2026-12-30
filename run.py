"""Run honest and strategic elections for all methods on one scenario and write CSV.

Usage:
    python run.py --elections 200                      # defaults: see docs/running.md, Parameters

Each electorate is tallied twice per method: with sincere ballots, and after the voters have
answered polls strategically (the strategy engine, --engine; see strategy/__init__.py, poll rounds).
The "learned" rows hold those ballots.

Axes of the Pareto front (0 = random ballot, 100 = best candidate; see metrics.py):
    VSE, SLE     voter satisfaction and smooth lottery efficiency, sincere ballots
    VSE*, SLE*   the same with learned ballots (WME, worst-margin efficiency, is reported alongside)
CE, CE* (Condorcet efficiency) are reported alongside, as are the sincerity of the learned
ballots (see strategy.sincerity), the temptation to vote against one's own preferences (strategy.temptation;
lower is better) and the share of elections where the strategic ballots settled
(poll rounds: the last round repeated the one before).

Partial strategy: --strategic p makes a random share p of the voters always strategic (the same
voters for every method). --adaptive a makes a further share a adaptive: each poll round they vote
strategically if the race between the two leaders matters enough to them. The rest always vote
sincerely. Default: no one always strategic, everyone adaptive (--adaptive left out: everyone not
in --strategic).

Outputs, in one folder per run (--out; a name without a directory goes into output/; default
run-<date>-<time>). `python analyze.py <folder>` puts its analysis into <folder>/analysis/.
    elections.csv   one row per (election, method, ballots), with the run's parameters as columns,
                    so several runs can be combined (see analyze.py)
    summary.csv     one row per method, with on_front for the VSE*/SLE* front
    table.txt       the printed table
    command.txt     the command, simulator version and start time (a resumed run adds its own)
Every election is saved as soon as it is done; after an interruption the same command with
--resume continues where it stopped (see docs/running.md, Progress, saving and resuming).
"""
import argparse
import contextlib
import csv
import fnmatch
import hashlib
import os
import shlex
import sys
import time
import zlib
from multiprocessing import Pool
import numpy as np

from scenario import Scenario
from models import draw_electorate, model_text, MODELS
from nomination import nominate, clone_setup, utilities, to_original, cand_prefs, carry, Race
from methods import (METHODS, run_selection, set_max_score, set_lazy, set_voter_lazy, set_voter_approval, sincerity_defined,
                     ensure, set_candidates, candidates, candidate_utilities)
from ballots import score_ballots
from outcomes import value as outcome_value
from strategy import (respond, strategy_types, default_poll_size, expression, fidelity, implied_values, ENGINES, DEFAULT_ENGINE,
                      ENGINE_PARAMS, engine_params)
from metrics import election_row, summarize, pareto, worst_margins, lottery_margins, electorate_stats, ballot_condorcet, ties, maximal_lottery, reference_points, juries, jury_text
import participation as part
import manipulation as manip


def lazy_cuts(rng, n, lazy):
    """Each voter's laziness cut, uniform between 0 and `lazy` (--lazy); None without laziness."""
    return rng.random(n) * lazy if lazy > 0 else None


def personal_thresholds(draw, share, adapt):
    """Adaptive voters: those whose draw lies in [share, share + adapt) (after the always-strategic share).
    Their position in that band, rescaled to 0..1, is their personal threshold: the ranking groups vote
    strategically in a round when their stake in the leading race exceeds it, individual voters when a
    move gains more than it times --honesty (strategy/__init__.py). nan = not adaptive;
    None without adaptive voters."""
    if adapt <= 0:
        return None
    inside = (draw >= share) & (draw < share + adapt)
    return np.where(inside, (draw - share) / adapt, np.nan)


def engine_settings(p):
    """The strategy settings one_election and previous_election read from a run's parameters p (through
    strategy.engine_params): the engine, the aggressive share (the ranking groups'
    fixed split; 0.5 where it has no effect, drawn all the same), whether campaigns and risk are on, the
    coordination share (also what campaigns plan with) and the honesty cost; engine_options: the inertia
    engine's."""
    p = engine_params(p)                           # (also for callers that pass the parameters as they are)
    num = lambda k, d: float(d if p.get(k) in (None, "") else p[k])
    engine = p["engine"]
    return (engine, num("aggressive", 0.5), num("campaign", 0.0) > 0, num("risk", 0) > 0,
            num("coordination", 0.25), num("honesty", 0.3))


def engine_options(p):
    """The options of the inertia and belief engines from a run's parameters (strategy.ENGINE_PARAMS), as respond
    takes them; their defaults where blank (other engines)."""
    p = engine_params(p)
    num = lambda k: float(ENGINE_PARAMS[k][1] if p.get(k) in (None, "") else p[k])
    return {"inertia": num("inertia"), "inertia_shape": num("inertia_shape"), "shares": int(num("shares")),
            "evidence": num("evidence"), "memory": num("memory"), "draws": int(num("draws")),
            "reversal": num("reversal")}


def one_election(job):
    """One electorate, every method in job["names"]: sincere and learned rows for each number of poll
    rounds. job is a dict:
        sc            the Scenario (electorate generator)
        p             the run parameters (keys as in PARAMS; "rounds" is not used here)
        e             the election number (with p["seed"], it fixes every random stream)
        rounds        list of numbers of poll rounds to report
        names         the methods
        participation also run the no-show check (participation.py)
        manipulation  also run the coalition manipulation test (manipulation.py) on the sincere ballots
        dummy         --start previous: the previous election's ballots per method, else None
    A new run parameter only needs to be in PARAMS and be read from p here."""
    sc, p, e, rounds, names = job["sc"], job["p"], job["e"], job["rounds"], job["names"]
    ensure(names)                                   # compositions: registered in this process too
    participation, dummy = job.get("participation", False), job.get("dummy")
    manipulating = job.get("manipulation", False)
    seed, samples, share = p["seed"], p["samples"], p["strategic"]
    adapt = p.get("adaptive", 0.0)
    exits, clones, poll_size, poll_error = p["exits"], p["clones"], p["poll_size"], p["poll_error"]
    search, start = p["search"], p["start"]
    engine, aggr, camp_on, risky, phi, honesty = engine_settings(p)
    set_max_score(p["max_score"])                   # per process: workers do not share module state
    set_lazy(p.get("lazy", 0.0))                    # laziness (methods.set_lazy)
    rng = np.random.default_rng([seed, e])
    ele = draw_electorate(sc, rng)                  # the scenario's model (models.py)
    u, voters, cands = ele.u, ele.voters, ele.cands
    C = u.shape[1]
    # laziness: each voter's own cut, uniform between 0 and --lazy (own stream, the same for every method)
    set_voter_lazy(lazy_cuts(np.random.default_rng([seed, e, zlib.crc32(b"lazy")]), len(u), p.get("lazy", 0.0)))
    # honest approval: each voter's draw for their threshold between mean and favourite (ballots.approves)
    set_voter_approval(np.random.default_rng([seed, e, zlib.crc32(b"approval")]).random(len(u)))
    nominating = bool(exits or clones)
    race_cost = float(p.get("race_cost", "inf"))
    # (not with campaigns: their recommendations are planned on a fixed field)
    racing = nominating and np.isfinite(race_cost) and max(rounds) > 1 and not camp_on
    if nominating:   # clones' positions: own random stream, the same for every method
        u_clone, cu = clone_setup(voters, cands, sc.width,
                                  np.random.default_rng([seed, e, zlib.crc32(b"clones")]),
                                  ele.voter_weights, ele.cand_weights, getattr(sc, "utility", "exp"))
    m_cand = worst_margins(u)                       # each candidate's worst head-to-head margin
    v_cand = lottery_margins(u)                     # each candidate's margin against the smooth lottery
    estats = electorate_stats(u)                    # properties of the electorate, for the report
    # the maximal lottery of the sincere preferences, a reference point like the random ballot
    gt = (u[:, :, None] > u[:, None, :]).sum(axis=0)
    p_ml = maximal_lottery((gt - gt.T).astype(float))
    estats["U_ml"], estats["SL_ml"] = float(p_ml @ u.sum(axis=0)), float(p_ml @ v_cand)
    estats.update(reference_points(u, v_cand, voters, cands, ele.voter_weights))   # further reference points
    # every candidate's total utility and margin against the smooth lottery, for the frontier of what any rule
    # could reach; and their worst margin
    estats["U_cands"] = ";".join(f"{x:.6g}" for x in u.sum(axis=0))
    estats["SL_cands"] = ";".join(f"{x:.6g}" for x in v_cand)
    estats["WM_cands"] = ";".join(f"{x:.6g}" for x in m_cand)
    # every candidate's total of the voters' normalized utilities (each voter stretched to 0..1, least to
    # most liked), for the frontier of normalized ballots (analyze.normalized_frontier)
    mn, mx = u.min(axis=1, keepdims=True), u.max(axis=1, keepdims=True)
    # the same rounded to the score range: the honest score ballots' totals, for the line of rounded ballots
    estats["Ur_cands"] = ";".join(f"{x:.6g}" for x in score_ballots(u, 0.0).sum(axis=0))
    estats["Un_cands"] = ";".join(f"{x:.6g}" for x in ((u - mn) / np.where(mx - mn > 1e-12, mx - mn, 1)).sum(axis=0))
    # random juries (metrics.juries; own stream): stored once per election, in its first row
    jury = {"jury": jury_text(juries(u, v_cand, np.random.default_rng([seed, e, zlib.crc32(b"jury")])))}
    # strategic voters: own random stream, the same voters for every method
    # adaptive voters: the next share of the same draw; their place in it is their personal threshold (0..1)
    draw = np.random.default_rng([seed, e, zlib.crc32(b"strategic")]).random(len(u))
    strategic = draw < share
    adaptive = personal_thresholds(draw, share, adapt)
    # aggressive strategic voters (exaggerate when it cannot hurt) vs kind ones: own stream, same for every method
    aggressive = np.random.default_rng([seed, e, zlib.crc32(b"aggressive")]).random(len(u)) < aggr
    # --risk: each voter's personal risk threshold (own stream, the same for every method; docs/campaigns.md)
    risk = ({"threshold": np.random.default_rng([seed, e, zlib.crc32(b"risk")]).random(len(u)),
             "kappa": p["risk_tolerance"]} if risky else None)
    # --campaign: candidates' utilities for every candidate (their own preferences), as in nomination
    cu_all = (clone_setup(voters, cands, sc.width, np.random.default_rng([seed, e, zlib.crc32(b"clones")]),
                          ele.voter_weights, ele.cand_weights, getattr(sc, "utility", "exp"))[1] if camp_on else None)
    # the candidates' own preferences, for the methods where they cast or fill in votes (Asset, delegation)
    cu_c = cand_prefs(cands, sc.width, ele.cand_weights, getattr(sc, "utility", "exp"))
    full_field = [(d, 0) for d in range(C)]
    out = []
    for name in names:
        m = METHODS[name]
        with m.applied():                           # the method's own settings, if any (methods.SETTINGS)
            # Strategic nomination (nomination.py): the field the voters face. Without it, the original field.
            # Results are always judged on the original field (a clone's win counts as its original's).
            field = None
            if nominating:
                # the candidates' order of moves is a property of the election: the same stream for every
                # method, so methods that agree on every field (e.g. IRV and ER-IRV on strict ballots) agree
                nrng = np.random.default_rng([seed, e, zlib.crc32(b"nomination")])
                field, st = nominate(m, u, u_clone, cu, nrng, exits, clones)
            ents = field.entries() if nominating else full_field
            orig = np.array([d for d, _ in ents])
            defined = sincerity_defined(name)          # blank for TRASH and the Inverse-* methods
            with candidates(candidate_utilities(cu_c, full_field)):
                P_0 = m.honest(u)                      # honest on the original field
            orig_cols = ({"U_orig": float(outcome_value(P_0, u.sum(axis=0))), "SL_orig": float(outcome_value(P_0, v_cand))}
                         if nominating else {"U_orig": "", "SL_orig": ""})
            on_cache = {}

            def on_field(ents, moved=0):
                """What the voters face on a field (entries): their utilities, the way back to the original
                field, the participation check, and the honest row there (judged on the original field)."""
                k = tuple(ents)
                if k in on_cache:
                    uf, back, check, nstats, row = on_cache[k]
                    if racing:                          # the same field, reached after other moves
                        nstats = {**nstats, "nom_race": moved}
                        row = {**row, "nom_race": moved}
                    return uf, back, check, nstats, row
                if nominating:
                    uf, back = utilities(ents, u, u_clone), (lambda P, ents=ents: to_original(P, ents, C))
                else:
                    uf, back = u, (lambda P: P)
                with candidates(candidate_utilities(cu_c, ents)):
                    P_h = back(m.honest(uf))
                    nstats = {"nom_exits": 0, "nom_clones": 0, "nom_settled": 1, "nom_moves": 0, "nom_changed": 0,
                              "nom_race": ""}
                    if nominating:
                        nstats = {**st, "nom_exits": C - len({d for d, c in ents if not c}),
                                  "nom_clones": sum(c for _, c in ents),
                                  "nom_changed": int(np.abs(P_h - P_0).sum() > 1e-9),
                                  "nom_race": moved if racing else ""}
                    check = (lambda B: part.no_show(m, B, uf, u, back)) if participation else (lambda B: part.NAN)
                    S = m.sincere(uf)
                    row = {**election_row(u, P_h, m_cand, v_cand), **estats, **(jury if name == names[0] else {"jury": ""}),
                           "sincerity": 1.0 if defined else "",
                           "fidelity": 1.0 if defined else "",
                           "expression": float(expression(m, S, uf).mean()) if defined else "",
                           "temptation": "", "settled": 1,
                           "adapted": "", "compromise": 0.0, "pushover": 0.0, "burial": 0.0, "exaggeration": 0.0,
                           **nstats, **orig_cols, **check(S)}
                    row.update(ballot_condorcet(m, S, u, back, P_h))
                    row.update(ties(m, S, P_h))
                    row.update(manip.manipulation(m, S, uf, u, back) if manipulating else manip.NAN)
                on_cache[k] = (uf, back, check, nstats, row)
                return on_cache[k]
            uf, back, check, nstats, sincere_row = on_field(ents)
            set_candidates(candidate_utilities(cu_c, ents))
            # --race-cost: strategic nomination between the poll rounds (nomination.Race). field_at[r]: the
            # field round r's ballots were cast on, and the race moves made before it
            field_at, race = {}, None
            if racing:
                rc = Race(m, u, u_clone, cu, field, exits, clones, race_cost,
                          np.random.default_rng([seed, e, zlib.crc32(b"race")]))

                def race(r, B, polls, rc=rc):
                    f_r = rc.f
                    field_at[r] = (f_r, rc.moves)
                    if not rc.step(B, polls):
                        return None
                    e_new = rc.f.entries()
                    set_candidates(candidate_utilities(cu_c, e_new))
                    return utilities(e_new, u, u_clone), carry(m, B, f_r.entries(), e_new, u, u_clone)
            # Each method learns with a fresh copy of the same stream (common random numbers: the same
            # polls for every method as long as they draw alike), so results stay the same when methods
            # are added or reordered, and paired comparisons are not blurred by different poll draws.
            mrng = np.random.default_rng([seed, e, zlib.crc32(b"learning")])
            # --start previous: the first poll shows the previous election's result (the same dummy
            # election for every election), its candidates relabelled at random as this election's
            B0 = None
            if start == "previous":
                perm = np.random.default_rng([seed, e, zlib.crc32(b"relabel")]).permutation(C)
                Bp, ents_p = dummy[name]
                full = [(d, 0) for d in range(C)]
                ents_now = ents if nominating else full
                if list(ents_p) == full and list(ents_now) == full:     # the same field: the ballots as they are
                    B0 = np.empty_like(Bp)
                    B0[:, perm] = Bp
                else:                                   # another field (strategic nomination)
                    B0 = carry_over(m, Bp, ents_p, ents_now, perm)
            act, cst, lead, tempted = {}, {}, {}, {}
            camp = {"share": phi, "cand_u": cu_all[np.ix_(orig, orig)]} if camp_on else None
            # all requested numbers of poll rounds from one run (see strategy.respond)
            res = respond(m, uf, mrng, samples=samples, poll_size=poll_size, search=search, strategic=strategic,
                          poll_error=poll_error, report=rounds, aggressive=aggressive, start=B0,
                          adaptive=adaptive, activated=act, campaign=camp, risk=risk, cstats=cst,
                          leaders=lead, engine=engine, coordination=phi, honesty=honesty, race=race,
                          tempted=tempted if defined else None,
                          **engine_options(p))
            for r, (B, settled, sin) in zip(rounds, res):
                if racing:                              # the field of this round
                    f_r, moved = field_at.get(r, (rc.f, rc.moves)) if r > 0 else (field, 0)
                    ents_r = f_r.entries()
                    uf, back, check, nstats, sincere_row = on_field(ents_r, moved)
                    set_candidates(candidate_utilities(cu_c, ents_r))
                honest_B = m.sincere(uf)
                P_l = back(m.tally(B))
                out.append({"rounds": r, "election": e, "method": name, "ballots": "sincere", **sincere_row,
                            "camp_follow": "", "camp_top": "", "bold": "", "changed": ""})
                cs_r = cst.get(r, {})
                out.append({"rounds": r, "election": e, "method": name, "ballots": "learned",
                            **election_row(u, P_l, m_cand, v_cand), **estats, "jury": "", **ballot_condorcet(m, B, u, back, P_l),
                            **ties(m, B, P_l),
                            "sincerity": sin if defined else "",
                            "fidelity": float(fidelity(m, B, uf, honest_B).mean()) if defined else "",
                            "expression": float(expression(m, B, uf).mean()) if defined else "",
                            "temptation": tempted[r] if defined and not np.isnan(tempted[r]) else "",
                            "settled": int(settled), "adapted": act[r] if adaptive is not None else "",
                            **strategy_types(B, m.pref(uf), lead.get(r), m.sincere(uf)), **nstats,
                            "U_orig": "", "SL_orig": "", **check(B), **manip.NAN,
                            # campaigns and risk (docs/campaigns.md): blank when off
                            "camp_follow": cs_r.get("follow", "") if camp else "",
                            "camp_top": (int(orig[cs_r["top"]]) if cs_r.get("top", -1) >= 0 else -1) if camp and cs_r else "",
                            "bold": cs_r.get("bold", "") if risk is not None else "",
                            "changed": cs_r.get("changed", "")})
    set_voter_lazy(None)
    set_voter_approval(None)
    set_candidates(None)
    return out


RACE_COST = 0.05      # --race-cost default (nomination.Race)
OUTPUT_DIR = "output"
VERSION = "3.0.0"      # written into every row (column "version") and shown in the analysis report


def out_path(name):
    """Output prefix or directory: a bare name goes into OUTPUT_DIR (created if needed)."""
    path = name if os.path.dirname(name) else os.path.join(OUTPUT_DIR, name)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return path


# What the lab writes into its folders. An existing folder given as an output must hold only these
# (and hidden files, e.g. .DS_Store), so that a mistyped --out (a home or project folder) is refused
# instead of having files written into it, or overwritten.
RUN_FILES = ["elections.csv", "elections.csv.tmp", "summary.csv", "table.txt", "command.txt"]
SWEEP_FILES = ["command.txt", "elections.csv"]          # elections.csv: sweeps before runs/
ANALYSIS_FILES = ["report.md", "summary.csv", "command.txt", "*.png", "*.svg", "*.pdf"]
OWN_DIRS = ["analysis", "analysis-vs-*", "runs"]


def check_folder(path, files, dirs=(), hint="choose another --out"):
    """Refuse an existing folder that holds anything the lab does not write there (files: names or
    patterns; dirs: names or patterns of subfolders)."""
    if not os.path.exists(path):
        return
    if not os.path.isdir(path):
        raise SystemExit(f"{path} exists and is not a folder; {hint}")
    foreign = []
    for n in sorted(os.listdir(path)):
        if n.startswith("."):
            continue
        pats = dirs if os.path.isdir(os.path.join(path, n)) else files
        if not any(fnmatch.fnmatch(n, p) for p in pats):
            foreign.append(n)
    if foreign:
        raise SystemExit(f"{path} holds things the lab did not write there ({', '.join(foreign[:6])}"
                         f"{' …' if len(foreign) > 6 else ''}); {hint}")


def run_dir(name, kind, overwrite=False, resume=False):
    """Folder for one run or sweep, which also takes its analysis: output/<name>/ (a name with a
    directory is used as given). Without a name: <kind>-<date>-<time>, so nothing is overwritten.
    An existing run is only replaced with overwrite, or continued with resume. Checked before
    simulating."""
    if resume and not name:
        raise SystemExit("--resume needs --out: the folder of the interrupted run")
    if not name:
        name = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}"
    path = name if os.path.dirname(name) else os.path.join(OUTPUT_DIR, name)
    runs = os.path.join(path, "runs")
    has = os.path.exists(os.path.join(path, "elections.csv")) or (os.path.isdir(runs) and bool(os.listdir(runs)))
    if resume and not has:
        raise SystemExit(f"{path} holds no run to resume")
    if has and not overwrite and not resume:
        raise SystemExit(f"{path} already holds a run; choose another --out, add --overwrite, "
                         "or --resume to continue it")
    check_folder(path, RUN_FILES if kind == "run" else SWEEP_FILES, OWN_DIRS)
    if has and overwrite:
        old = [d for d in sorted(os.listdir(path)) if d.startswith("analysis") and os.path.isdir(os.path.join(path, d))]
        if old:
            print(f"note: {', '.join(old)} in {path} belong to the run being replaced; analyse again")
    os.makedirs(path, exist_ok=True)
    return path


def write_command(path, resume=False):
    """command.txt: the exact command, the simulator version and the start time, for reproducing.
    A resumed run adds its command below the first."""
    with open(os.path.join(path, "command.txt"), "a" if resume else "w") as f:
        f.write(f"python {' '.join(shlex.quote(x) for x in sys.argv)}\n")
        f.write(f"simulator version {VERSION}, started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def resolve_salience(p):
    """The clusters model's salience follows --cluster-salience-exponent: 0 means every issue weighed
    alike ("none", the same electorates as weights of 1), above 0 salience per cluster ("cluster").
    Kept as a column so older files stay readable."""
    return {**p, "salience": "cluster" if p.get("salience_exponent", 0) > 0 else "none"}


def resolve_search(p):
    """--search left out (None): 1 random ballot change per round for the ranking groups, 0 random
    variations for individual voters (discovery is off unless asked for). Returns p with a number."""
    if p.get("search") is None:
        p = {**p, "search": 1 if p.get("engine") == "groups" else 0}
    return p


def resolve(p):
    """A run's parameters as written to the results: the engine settings (strategy.engine_params), then
    --search, --adaptive and the salience column resolved."""
    return resolve_salience(resolve_search(resolve_adaptive(engine_params(p))))


def resolve_adaptive(p):
    """--adaptive left out (None): every voter who is not always strategic is adaptive (1 - --strategic).
    Returns p with a number."""
    if p.get("adaptive") is None:
        p = {**p, "adaptive": round(1.0 - p["strategic"], 12)}
    return p


def valid_combination(p):
    """A condition the simulation can run: shares of strategic and adaptive voters within 1 (sweep.py
    skips the others)."""
    return p["strategic"] + p["adaptive"] <= 1 + 1e-9


def check_params(a, error):
    """Reject values the simulation cannot use (a: parsed arguments; lists allowed, as in sweep.py)."""
    vals = lambda k: getattr(a, k) if isinstance(getattr(a, k), list) else [getattr(a, k)]
    for k, lo in (("rounds", 0), ("samples", 1), ("search", 0), ("poll_size", 0), ("clones", 0)):
        if any(v is not None and v < lo for v in vals(k)):
            error(f"--{k.replace('_', '-')} must be at least {lo}")
    for k in ("strategic", "adaptive", "aggressive", "lazy"):
        if any(v is not None and not 0 <= v <= 1 for v in vals(k)):
            error(f"--{k} must be between 0 and 1")
    if any(d <= 0 for d in vals("cand_dispersion")):
        error("--cand-dispersion must be above 0")
    if 1 in vals("cands_vote"):
        if max(vals("cands")) > min(vals("voters")):
            error("--cands-vote 1: at most as many candidates as voters")
    # (sweep.py skips the combinations that break this; here only all of them breaking is an error;
    # an --adaptive left out (None) adapts to the others, see resolve_adaptive)
    given = [v for v in vals("adaptive") if v is not None]
    if given and len(given) == len(vals("adaptive")):
        if min(vals("strategic")) + min(given) > 1 + 1e-9:
            error("--strategic and --adaptive together must be at most 1 (shares of the voters)")
    if any(v <= 0 for v in vals("field_kappa")):
        error("--field-kappa must be above 0")
    if any(v < 0 for v in vals("noise_strength")):
        error("--noise-strength must be 0 or more")
    if any(v < 0 for v in vals("field_salience")):
        error("--field-salience must be 0 or more")
    if any(v < 0 for v in vals("salience_exponent")):
        error("--cluster-salience-exponent must be 0 or more")
    if any(v <= 0 for v in vals("ks_alpha")):
        error("--ks-alpha must be above 0")
    if any(not 0 < v < 1 for v in vals("ks_cut")):
        error("--ks-cut must be between 0 and 1")
    if any(v < 0 for v in vals("poll_error")):
        error("--poll-error must be 0 or more")
    if any(v < 0 for v in vals("race_cost")):
        error("--race-cost must be 0 or more (inf: no moves in the race)")
    # the engine (strategy.ENGINES) and the flags that belong to some engines only (strategy.ENGINE_PARAMS):
    # left out (None) they take their default; given, at least one of the engines must use them
    if any(getattr(a, k, None) is not None for k in ("individual", "response")):
        error("--individual and --response were replaced by --engine in version 3.0.0: --engine groups (was "
              "--individual 0), or arithmetic, exact or pooled (was --individual 1 --response arithmetic, exact or pooled)")
    engines = vals("engine")
    given = lambda k: [v for v in vals(k) if v is not None]
    for k, (es, _) in ENGINE_PARAMS.items():
        if given(k) and not any(e in es for e in engines):
            error(f"--{k.replace('_', '-')} has no effect with --engine {' '.join(engines)} (it is for "
                  f"--engine {', '.join(es)})")
    with_default = lambda k: given(k) or [ENGINE_PARAMS[k][1]]
    if given("coordination") and engines == ["groups"] and max(with_default("campaign")) == 0:
        error("--coordination has no effect with --engine groups unless --campaign 1 (it is what campaigns plan with)")
    if given("risk_tolerance") and engines == ["groups"] and max(with_default("risk")) == 0:
        error("--risk-tolerance has no effect without --risk 1")
    if given("aggressive") and engines == ["groups"] and min(with_default("risk")) == 1:
        error("--aggressive has no effect with --risk 1 (each voter's risk decides whether they are bold)")
    if any(v not in (0, 1) for v in with_default("campaign")):
        error("--campaign must be 0 (off) or 1 (on; it plans with --coordination, the share until 2026-10-29)")
    if any(v < 0 for v in with_default("inertia")):
        error("--inertia must be at least 0")
    if any(v <= 0 for v in with_default("inertia_shape")):
        error("--inertia-shape must be above 0")
    if any(v < 1 or v != int(v) for v in with_default("shares")):
        error("--shares must be a whole number, 1 or more")
    if any(v < 0 for v in with_default("evidence")):
        error("--evidence must be at least 0")
    if any(not 0 <= v <= 1 for v in with_default("memory")):
        error("--memory must be between 0 (only the current round) and 1 (every round alike)")
    if any(v < 1 or v != int(v) for v in with_default("draws")):
        error("--draws must be a whole number, 1 or more")
    if any(v < 0 for v in with_default("reversal")):
        error("--reversal cannot be negative")
    if engines == ["inertia"] and any(v not in (None, 0) for v in vals("search")):
        error("--search has no effect with --engine inertia (no search yet)")
    if any(v < 0 for v in with_default("honesty")):
        error("--honesty must be at least 0")
    if any(not 0 <= v <= 1 for v in with_default("coordination")):
        error("--coordination must be between 0 (one voter) and 1")
    if max(with_default("campaign")) > 0 and min(with_default("coordination")) == 0:
        error("--campaign needs a --coordination above 0 (a share of the audience to plan with)")
    if any(v < 0 for v in with_default("risk_tolerance")):
        error("--risk-tolerance must be 0 or more")


def cand_text(disp, shift, vote=0):
    """', candidates: ...' when they are not drawn like the voters, else ''."""
    parts = ([f"dispersion {disp}"] if float(disp) != 1.0 else []) + ([f"shift {shift}"] if float(shift) != 0.0 else [])
    if int(vote or 0):
        parts = [p + " (by who stands)" for p in parts]
        parts.insert(0, "voters who stand")
    return f", candidates: {', '.join(parts)}" if parts else ""


def width_text(p):
    """The utility fall-off of a run: "width 0.7" (exp), or "linear utility" / "quadratic utility" (width
    only a scale then)."""
    g = (lambda k: p.get(k, "exp")) if isinstance(p, dict) else (lambda k: getattr(p, k, "exp"))
    return f"{g('utility')} utility" if g("utility") in ("linear", "quadratic") else f"width {g('width')}"


def strategy_text(p, n):
    """One-line description of the strategy model of a run (p: namespace or dict of parameters)."""
    p = engine_params(p if isinstance(p, dict) else vars(p))
    g = lambda k: p.get(k, LATER_PARAMS.get(k))
    e = p["engine"]
    ps = int(g("poll_size")) or default_poll_size(int(n))
    lazy = f", laziness {g('lazy')}" if float(g("lazy")) > 0 else ""
    camp = (f", campaigns (planned with {g('coordination')} of the audience)"
            if e in ("groups", "arithmetic", "exact") and float(g("campaign")) > 0 else "")
    prev = "; first poll from a previous election" if g("start") == "previous" else ""
    if e == "inertia":
        return (f"{g('rounds')} poll round(s), {g('samples')} polls of {ps} voters, poll error {g('poll_error')}x, "
                f"inertia (voters reason from their honest ballot: a move of a race among the poll's top three, "
                f"valued for an unknown share of their side and remembered over the rounds, is cast if it beats "
                f"the honest ballot by more than their inertia, up to {g('inertia')} of their utility range, "
                f"and kept while it does, moves one on top of another, the latest taken back first"
                + (f", shape {g('inertia_shape')}" if float(g("inertia_shape")) != 1 else "")
                + f"; {int(float(g('shares')))} shares, evidence {g('evidence')}, memory {g('memory')})"
                + lazy + prev)
    if e in ("pooled", "belief"):
        polls = (f"{g('samples')} polls of {ps} voters, poll error {g('poll_error')}x" if e == "pooled" else
                 f"a belief around the last round's ballots as wide as polls of {ps} voters, poll error "
                 f"{g('poll_error')}x ({g('draws')} draws)")
        return (f"{g('rounds')} poll round(s), {polls}, "
                f"individual voters with pooled discovery (the moves that pay for {g('coordination')} of each type "
                f"of voter, by their order of the poll's top three, counted on {'the polls' if e == 'pooled' else 'the draws'}; a voter makes one if it "
                f"gains more than a cost up to {g('honesty')} of their utility range"
                + (f", up to {1 + float(g('reversal')):g} times that the further the ballot goes against their own preferences"
                   if e == "belief" and float(g("reversal")) else "")
                + (f"; search {g('search')}" if int(g("search") or 0) else "") + ")" + lazy + prev)
    if e in ("arithmetic", "exact"):
        return (f"{g('rounds')} poll round(s), the average of {g('samples')} polls of {ps} voters, poll error {g('poll_error')}x, "
                f"individual voters (compromise or burial if it gains more than a cost up to {g('honesty')} of their "
                f"utility range, expecting {g('coordination')} of their camp to do the same"
                + (", moves valued by counting the poll again" if e == "exact" else ", moves valued by arithmetic") + ")"
                + camp + lazy + prev)
    return (f"{g('rounds')} poll round(s), {g('samples')} polls of {ps} voters, poll error {g('poll_error')}x, "
            f"ranking groups, search {g('search')}, "
            + (f"risk by satisfaction (tolerance {g('risk_tolerance')})" if int(float(g("risk")))
               else f"aggressive share {g('aggressive')}")
            + camp + lazy + prev)


# Run parameters written into every row of the elections CSV
PARAMS = ["voters", "cands", "model", "dims", "zipf", "clusters", "spread", "salience", "salience_exponent", "fixed_variance", "field_kappa", "field_salience", "noise_strength", "ks_alpha", "ks_cut", "ks_shared", "width", "utility", "cand_dispersion", "cand_shift", "rounds", "samples",
          "strategic", "adaptive", "aggressive", "lazy", "max_score", "exits", "clones", "poll_size", "poll_error", "search",
          "start", "seed", "campaign", "risk", "risk_tolerance", "coordination", "engine", "cands_vote", "honesty", "inertia",
          "inertia_shape", "shares", "evidence", "memory", "race_cost", "draws", "reversal"]
# Run parameters added later, with the value that gives the earlier behaviour: filled in where a caller
# leaves them out (simulate), so callers written before them keep working. The engine and its parameters
# are filled by strategy.engine_params (no engine, and no --individual: the ranking groups).
LATER_PARAMS = {"cands_vote": 0, "race_cost": "inf"}


def previous_election(args):
    """The dummy election for --start previous: an extra electorate (its own random stream) under the
    same settings (also individual voters, campaigns, risk and strategic nomination; their draws on own
    "previous-" streams), through the same number of poll rounds; returns its final ballots and its
    field (the entries (original, is_clone))."""
    sc, p, rounds, name = args
    ensure([name])
    set_max_score(p["max_score"])
    set_lazy(p.get("lazy", 0.0))
    rng = np.random.default_rng([p["seed"], zlib.crc32(b"previous")])
    ele = draw_electorate(sc, rng)                  # the same draws as scenario.electorate_positions
    u = ele.u
    engine, aggr, camp_on, risky, phi, honesty = engine_settings(p)
    exits, clones = int(p.get("exits", 0)), int(p.get("clones", 0))
    if camp_on or exits or clones:                 # clones' positions and candidates' preferences
        u_clone, cu = clone_setup(ele.voters, ele.cands, sc.width,
                                  np.random.default_rng([p["seed"], zlib.crc32(b"previous-clones")]),
                                  ele.voter_weights, ele.cand_weights, getattr(sc, "utility", "exp"))
    risk = ({"threshold": np.random.default_rng([p["seed"], zlib.crc32(b"previous-risk")]).random(len(u)),
             "kappa": p["risk_tolerance"]} if risky else None)
    set_voter_lazy(lazy_cuts(np.random.default_rng([p["seed"], zlib.crc32(b"previous-lazy")]), len(u), p.get("lazy", 0.0)))
    set_voter_approval(np.random.default_rng([p["seed"], zlib.crc32(b"previous-approval")]).random(len(u)))
    draw = rng.random(len(u))
    strategic = draw < p["strategic"]
    adaptive = personal_thresholds(draw, p["strategic"], p.get("adaptive", 0.0))
    aggressive = rng.random(len(u)) < aggr
    m = METHODS[name]
    C = u.shape[1]
    ents = [(d, 0) for d in range(C)]
    with m.applied():
        uf = u
        if exits or clones:                         # strategic nomination, as in the elections
            field, _ = nominate(m, u, u_clone, cu, np.random.default_rng([p["seed"], zlib.crc32(b"previous-nomination")]),
                                exits, clones)
            ents = field.entries()
            uf = utilities(ents, u, u_clone)
        orig = np.array([d for d, _ in ents])
        camp = {"share": phi, "cand_u": cu[np.ix_(orig, orig)]} if camp_on else None
        set_candidates(candidate_utilities(cand_prefs(ele.cands, sc.width, ele.cand_weights, getattr(sc, "utility", "exp")), ents))
        B, _, _ = respond(m, uf, np.random.default_rng([p["seed"], zlib.crc32(b"previous-learning")]), rounds=rounds,
                          samples=p["samples"], poll_size=p["poll_size"], search=p["search"], strategic=strategic,
                          poll_error=p["poll_error"], aggressive=aggressive, adaptive=adaptive,
                          campaign=camp, risk=risk, engine=engine, coordination=phi, honesty=honesty,
                          **engine_options(p))
    set_voter_lazy(None)
    set_voter_approval(None)
    set_candidates(None)
    return B, ents


def carry_over(m, B, ents_prev, ents_now, perm):
    """--start previous on a field that differs from the previous election's (strategic nomination):
    the previous ballots, read as the values they imply (strategy.implied_values), relabelled (previous
    original d is this election's perm[d]; a clone stays a clone), and cast again in the method's
    format on this election's field (Method.sincere, as moves.render does; Inverse-* methods read the
    ordinary way). A candidate on this field who was not in the previous election (a new clone, or an
    original who had withdrawn) gets nothing there: the lowest implied value (0, as the bottom of a
    ballot). Candidates who are not on this field are left out. Read through the implied values, a ballot keeps its order and levels, but not
    what the format adds beyond them (e.g. the runoff ranking of a two-round ballot follows the
    round-1 marks)."""
    V = implied_values(m, B)
    at = {(int(perm[d]), k): j for j, (d, k) in enumerate(ents_prev)}
    W = np.zeros((len(B), len(ents_now)))
    for i, (d, k) in enumerate(ents_now):
        j = at.get((int(d), k))
        if j is not None:
            W[:, i] = V[:, j]
    return m.sincere(-W if m.inverse else W)


def _fmt_time(t):
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


class Progress:
    """Elections done, time used and an estimate of the time left, on one line (stderr): in a
    terminal redrawn in place after every election; otherwise (output to a file) a new line at
    most `updates` times per run (default 10, one per tenth). before: elections finished earlier
    (--resume), counted in the numbers shown but not in the time estimate."""

    def __init__(self, total, label="", updates=None, before=0):
        self.total, self.label, self.done, self.t0 = total, label, 0, time.time()
        self.before = before
        self.tty = sys.stderr.isatty()
        self.updates = self.total if self.tty else (updates or 10)
        self.next_mark = 1

    def step(self):
        self.done += 1
        if self.done * self.updates < self.next_mark * self.total and self.done < self.total:
            return
        while self.next_mark * self.total <= self.done * self.updates:
            self.next_mark += 1
        el = time.time() - self.t0
        left = el / self.done * (self.total - self.done)
        text = (f"{self.label}{self.done + self.before}/{self.total + self.before}, {_fmt_time(el)} so far, "
                f"~{_fmt_time(left)} left")
        if self.tty:     # \r and clear to the end of the line: redraw in place
            print("\r\033[K" + text, end="", file=sys.stderr, flush=True)
        else:
            print(text, file=sys.stderr, flush=True)

    def close(self):
        if self.tty and self.done:
            print(file=sys.stderr, flush=True)


def _ignore_sigint():     # workers: Ctrl-C goes to the main process only, which stops the pool
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def simulate(p, elections, workers=None, names=None, participation=False, sink=None, skip=(), label="",
             manipulation=False, fingerprint=None, progress=True):
    """Run one condition. p: dict with the keys in PARAMS; names: methods (default all);
    participation: also run the no-show check (participation.py) on sincere and learned ballots;
    manipulation: also run the coalition manipulation test (manipulation.py) on the sincere ballots.
    p["rounds"] may be a list of numbers of poll rounds: they all come from one run (the rounds
    up to the highest are computed once), one condition per value, in that order.
    sink: called with each election's rows as soon as it is done (in election order), so a
    caller can save as it goes; skip: election numbers already done (resuming), not run again.
    Every election depends only on its seed and number, so skipped and new ones fit together.
    fingerprint: {method: fingerprint} (see fingerprints), written into each row as a column.
    workers: processes (None: one per core); 0: no worker processes, everything in this one.
    Shows progress (see Progress) unless progress is False. Returns the new rows with p as columns."""
    names = names or list(METHODS)
    p = resolve_search(engine_params({**LATER_PARAMS, **p}))
    rounds = list(p["rounds"]) if isinstance(p["rounds"], (list, tuple)) else [p["rounds"]]
    sc = Scenario(p["voters"], p["cands"], p["dims"], p["clusters"], p["spread"], p["width"], p["zipf"],
                  p["cand_dispersion"], p["cand_shift"], p.get("model", "clusters"), p.get("ks_alpha", 1.5),
                  p.get("ks_cut", 0.2), p.get("ks_shared", 0), salience=p.get("salience", "none"),
                  salience_exponent=p.get("salience_exponent", 1.0), fixed_variance=p.get("fixed_variance", 0),
                  field_kappa=p.get("field_kappa", 1.5), field_salience=p.get("field_salience", 0.0),
                  noise_strength=p.get("noise_strength", 3.0), utility=p.get("utility", "exp"),
                  cands_vote=int(p.get("cands_vote", 0)))
    todo = [e for e in range(elections) if e not in set(skip)]
    jobs = [{"sc": sc, "p": p, "e": e, "rounds": rounds, "names": names, "participation": participation,
             "manipulation": manipulation} for e in todo]
    meta = {k: p[k] for k in PARAMS if k != "rounds"} | {"version": VERSION}
    rows = []
    if not todo:
        return rows
    prog = Progress(len(todo), label, before=elections - len(todo)) if progress else None
    # workers=0: everything in this process, without a pool of worker processes (for callers that are
    # not a script with a __main__ guard, such as tests/test_methods.py: with the "spawn" and "forkserver"
    # start methods, the default on macOS, Windows and from Python 3.14 on Linux, each worker imports
    # the main script again). The settings one_election puts into methods.py are restored afterwards.
    import methods as _m
    saved = (_m.MAXS, _m.LAZY, _m.VOTER_LAZY, _m.VOTER_APPROVAL) if workers == 0 else None
    try:
        with (Pool(workers, initializer=_ignore_sigint) if workers != 0 else contextlib.nullcontext()) as pool:
            pmap = pool.map if pool else (lambda f, xs: list(map(f, xs)))
            pimap = (lambda f, xs: pool.imap(f, xs, chunksize=1)) if pool else map
            dummy = None
            if p["start"] == "previous":          # one previous election for the whole batch, per method
                dummy = dict(zip(names, pmap(previous_election, [(sc, p, max(rounds), n) for n in names])))
            jobs = [{**j, "dummy": dummy} for j in jobs]
            for batch in pimap(one_election, jobs):   # in order: the file stays reproducible
                batch = [{**meta, **r} for r in batch]
                batch = [{k: r[k] for k in PARAMS} | r for r in batch]      # parameters first, as columns
                if fingerprint is not None:
                    for r in batch:
                        r["fingerprint"] = fingerprint.get(r["method"], "")
                if sink:
                    sink(batch)
                rows += batch
                if prog:
                    prog.step()
    finally:
        if prog:
            prog.close()
        if saved is not None:
            set_max_score(saved[0])
            set_lazy(saved[1])
            set_voter_lazy(saved[2])
            set_voter_approval(saved[3])
    rows.sort(key=lambda r: rounds.index(r["rounds"]))          # stable: one condition after another
    return rows


def numeric(row):
    """A row read back from elections.csv with its numbers as floats (for summarize)."""
    out = {}
    for k, v in row.items():
        if k in ("method", "ballots"):       # names, even when they look like numbers (321)
            out[k] = v
            continue
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def run_key(row, params):
    """Identifies a run (everything but rounds and the election) in rows as written to CSV."""
    return tuple(str(row[k]) for k in params if k != "rounds")


# Fingerprints. The version number does not change while the model and the methods are developed, so
# each run also records, per method, a fingerprint of what the code computes: the method's results in
# a small fixed test condition (6 elections, 31 voters, 6 candidates, some voters strategic and some
# adaptive), hashed. Same fingerprint: the method (and the model behind it) gives the same results as when the
# other run was made; a different one: the code changed in between, and results should not be pooled.
# Since 2026-10-26 a second small condition is added, made for ties (FINGERPRINT_TIES: 20 voters, an
# even number, 5 candidates, laziness 0.5): every method on ordered ballots meets pairwise ties there,
# and several results are split, so a change in how a method handles ties is more likely seen (the
# seed is chosen so that the BTR tie rule of 2026-10-26 changes the fingerprints of both BTR-score and
# BTR-Borda; with the first condition alone BTR-Borda's did not change). Seen only if a tie decides
# one of these few elections, so not guaranteed for every tie rule.
# It costs a few seconds per run (about 6 s for the standard set). Methods that behave alike in these
# elections share a fingerprint, so a change that only shows in other elections can be missed. Changes that only show under other settings (another electorate
# model, nomination, the linear utility) are not seen by it.
FINGERPRINT_ELECTIONS = 6
FINGERPRINT_PARAMS = {"voters": 31, "cands": 6, "model": "clusters", "dims": 3, "zipf": 1, "clusters": 3,
                      "spread": 0.5, "salience": "none", "salience_exponent": 1.0, "fixed_variance": 0,
                      "field_kappa": 1.5, "field_salience": 0.0, "noise_strength": 3.0, "ks_alpha": 1.5,
                      "ks_cut": 0.2, "ks_shared": 0, "width": 1.0, "utility": "exp", "cand_dispersion": 1.0,
                      "cand_shift": 0.0, "rounds": 2, "samples": 3, "strategic": 0.3,
                      "adaptive": 0.5, "aggressive": 0.5, "lazy": 0.0, "max_score": 5, "exits": 0, "clones": 0,
                      "poll_size": 0, "poll_error": 2.0, "search": 4, "start": "honest", "seed": 7, "engine": "groups"}
FINGERPRINT_TIES = {**FINGERPRINT_PARAMS, "voters": 20, "cands": 5, "lazy": 0.5, "seed": 9}
FINGERPRINT_COLS = ["U_method", "WM", "sincerity", "fidelity", "compromise", "burial", "pushover",
                    "U_best", "U_rb", "WM_best", "WM_rb"]


def fingerprints(names, workers=None):
    """{method: 10 hex digits} from each method's results in FINGERPRINT_PARAMS and FINGERPRINT_TIES
    (8 significant digits, so that rounding in the last digits between machines does not change it)."""
    by = {}
    for c, params in enumerate((FINGERPRINT_PARAMS, FINGERPRINT_TIES)):
        for r in simulate(params, FINGERPRINT_ELECTIONS, workers, names, progress=False):
            by.setdefault(r["method"], []).append((c, r))
    out = {}
    for m, crs in by.items():
        crs.sort(key=lambda cr: (cr[0], int(cr[1]["election"]), cr[1]["ballots"]))
        rs = [r for _, r in crs]
        text = "|".join(",".join(f"{float(r[c]):.8g}" if r.get(c) not in ("", None) else "" for c in FINGERPRINT_COLS)
                        for r in rs)
        out[m] = hashlib.sha256(text.encode()).hexdigest()[:10]
    return out


def file_fingerprints(path):
    """{method: set of fingerprints} recorded in a results file (empty sets for files from before)."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["method"], set()).update([r["fingerprint"]] if r.get("fingerprint") else [])
    return out


def check_resume_fingerprints(path, fp):
    """--resume: refuse if a method's code changed since the run started (its fingerprint differs)."""
    changed = sorted(m for m, fs in file_fingerprints(path).items() if fs and m in fp and fs != {fp[m]})
    if changed:
        raise SystemExit(f"{path}: {', '.join(changed[:6])}{' …' if len(changed) > 6 else ''} give(s) other results "
                         "now than when this run started (fingerprint changed): the code changed in between. "
                         "Start a new run instead of resuming")


def resume_state(path, names, rounds_per_run):
    """Read an interrupted elections.csv for --resume: keep the elections that are complete (every
    method, both ballot sets, every requested number of rounds), rewrite the file with only those,
    and return (done, header): done maps a run key (see run_key) to the set of finished election
    numbers. rounds_per_run: run key -> the poll rounds values written per election (the runs of
    this command). Stops if the file holds other methods, other parameters or another simulator
    version."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames, list(reader)
    if not rows:
        return {}, header
    missing = [k for k in PARAMS if k not in header]
    if "SL" not in header:
        raise SystemExit(f"{path} was made before 2026-12-25, when the majority axis became SLE: it cannot be "
                         "resumed; rerun it")
    if missing:
        raise SystemExit(f"{path} predates the column(s) {', '.join(missing)}: it cannot be resumed; rerun it "
                         "(it can still be analysed)")
    if {r["method"] for r in rows} - set(names) or {r.get("version") for r in rows} != {VERSION}:
        raise SystemExit(f"{path} was made with other methods or another simulator version; "
                         "--resume needs the same command")
    new = sorted(set(names) - {r["method"] for r in rows})
    if new:          # otherwise no election would count as complete and the run would start over
        raise SystemExit(f"{path} lacks the method(s) {', '.join(new)} (added to the selection since, e.g. a new "
                         "add-on with --methods all); --resume needs the same methods. Leave them out with "
                         "--exclude, and run them separately later to combine (docs/running.md, Combining runs)")
    if any(run_key(r, PARAMS) not in rounds_per_run
           or r["rounds"] not in {str(x) for x in rounds_per_run[run_key(r, PARAMS)]} for r in rows):
        raise SystemExit(f"{path} was made with other parameters; --resume needs the same command")
    count = {}
    for r in rows:
        key = (run_key(r, PARAMS), int(r["election"]))
        count[key] = count.get(key, 0) + 1
    complete = {k for k, c in count.items() if c == len(names) * 2 * len(rounds_per_run[k[0]])}
    kept = [r for r in rows if (run_key(r, PARAMS), int(r["election"])) in complete]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(kept)
    os.replace(tmp, path)
    done = {}
    for k, e in complete:
        done.setdefault(k, set()).add(e)
    return done, header


class CsvSink:
    """Appends rows to elections.csv as elections finish (flushed each time), writing the header
    first unless the file already has one (resuming)."""

    def __init__(self, path, header=None):
        self.f = open(path, "a" if header else "w", newline="")
        # resuming: the file's own columns; a column added to the lab since the run started is left out
        self.w = csv.DictWriter(self.f, fieldnames=header, extrasaction="ignore") if header else None

    def __call__(self, rows):
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(rows[0]))
            self.w.writeheader()
        self.w.writerows(rows)
        self.f.flush()

    def close(self):
        self.f.close()


def interrupted(out, n, where="elections.csv"):
    cmd = " ".join(shlex.quote(x) for x in sys.argv)
    if "--resume" not in sys.argv:
        cmd += " --resume" + ("" if "--out" in sys.argv else f" --out {shlex.quote(out)}")
    raise SystemExit(f"\ninterrupted; {n} complete election(s) are saved in {out}/{where}. "
                     f"Continue with:\n  python {cmd}")


def parser():
    """run.py's command-line options (also read by compare.py for the defaults)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--elections", type=int, default=200)
    ap.add_argument("--voters", type=int, default=99)
    ap.add_argument("--cands", type=int, default=6)
    ap.add_argument("--model", default="noise", choices=list(MODELS),
                    help="electorate model (models.py); the --cluster-* options are for 'clusters'")
    ap.add_argument("--dims", type=int, default=6)
    ap.add_argument("--cluster-zipf", dest="zipf", type=int, default=0, choices=[0, 1],
                    help="1: dimension i has scale 1/i (Zipf dimensions, see scenario.py)")
    ap.add_argument("--cluster-count", dest="clusters", metavar="CLUSTER_COUNT", type=int, default=20)
    ap.add_argument("--cluster-spread", dest="spread", metavar="CLUSTER_SPREAD", type=float, default=0.5)
    ap.add_argument("--cluster-salience-exponent", dest="salience_exponent", metavar="CLUSTER_SALIENCE_EXPONENT", type=float, default=0.5,
                    help="model clusters: each cluster weighs the issues 1/i^s in its own random order (1 = Zipf; "
                         "0 = every issue weighed alike, no salience; see models.py)")
    ap.add_argument("--cluster-fixed-variance", dest="fixed_variance", type=int, default=1, choices=[0, 1],
                    help="model clusters: 1 = scale positions so the dimensions' total variance is pi^2/6 whatever "
                         "their number (more dimensions spread the same disagreement over more issues)")
    ap.add_argument("--field-kappa", type=float, default=1.5,
                    help="model field: saturation of opinions (small: smooth, nearly Gaussian; large: two camps per issue)")
    ap.add_argument("--field-salience", type=float, default=0.0,
                    help="model field: strength of the salience field (0 = every issue weighed alike)")
    ap.add_argument("--noise-strength", type=float, default=5.0,
                    help="model noise: how strongly voters gather where the fractal noise is high "
                         "(0 = a Gaussian blob; larger: sharper clumps)")
    ap.add_argument("--ks-alpha", type=float, default=1.5,
                    help="model ks: faction alpha (higher: more, smaller factions)")
    ap.add_argument("--ks-cut", type=float, default=0.2,
                    help="model ks: issue importance below which no further bundles or dimensions are drawn "
                         "(lower: more dimensions)")
    ap.add_argument("--ks-shared", type=int, default=0, choices=[0, 1],
                    help="model ks: 1 = the same factions in every issue bundle (no cross-cutting cleavages)")
    ap.add_argument("--width", type=float, default=0.7)
    ap.add_argument("--utility", default="exp", choices=["exp", "linear", "quadratic"],
                    help="utility of distance: exp = exp(-distance / width), far voters nearly indifferent; "
                         "linear = -distance / width (as vse-sim), every unit of distance counts the same; "
                         "quadratic = -(distance / width)^2, each further unit costs more")
    ap.add_argument("--cand-dispersion", type=float, default=1.0,
                    help="candidates' distance from the electorate's centre x this (< 1: clustered in the centre, "
                         "> 1: spread out; Merrill 1984): with --cands-vote 1 by who stands, else by moving them")
    ap.add_argument("--cand-shift", type=float, default=0.0,
                    help="candidates shifted along the first (main) dimension by this many voter SDs: with "
                         "--cands-vote 1 by who stands, else by moving them")
    ap.add_argument("--cands-vote", type=int, default=1, choices=[0, 1],
                    help="1 (default since 2026-11-03): the candidates are voters too, chosen among the --voters "
                         "(99 voters with 6 candidates are 99 people, 6 of whom stand): without bias the first "
                         "--cands voters; --cand-dispersion and --cand-shift then select who stands. 0: candidates "
                         "are drawn apart from the voters, and those two move them")
    ap.add_argument("--rounds", type=int, default=3,
                    help="poll rounds before the vote (0 = everyone votes sincerely); see strategy/__init__.py")
    ap.add_argument("--samples", type=int, default=10,
                    help="polls per round (they stand for the uncertainty; 5 from 2026-10-26 to 2026-11-23)")
    ap.add_argument("--poll-size", type=int, default=0,
                    help="voters per poll (0 = half the electorate, rounded to an odd number)")
    ap.add_argument("--search", type=int, default=None,
                    help="--engine groups: random ballot changes a group tries per round, after the naive "
                         "exaggerations, each from the best ballot so far (default 1; 10, stopping after 3 in a row "
                         "without gain, until 2026-10-29); individual voters: random variations per voter and "
                         "round (discovery, default 0)")
    ap.add_argument("--engine", default=DEFAULT_ENGINE, choices=list(ENGINES),
                    help="the strategy engine (docs/model.md, Strategy engines): pooled (the default since 2026-11-06: "
                         "individual voters, the moves of the ranking groups found and valued per type of voter, by "
                         "their order of the poll's top three, counting the round's polls again); belief (as pooled, the moves "
                         "valued on --draws draws from one belief around the poll, not on a few polls); arithmetic "
                         "(individual voters reading the average of the polls, a move valued by its worth in voters "
                         "switching from the poll winner); exact (as arithmetic, the averaged poll counted again "
                         "with the move: a variant for analysis, much slower); groups (the ranking groups, the "
                         "engine of version 1.0.0); inertia (experimental, docs/strategy-design.md: voters reason "
                         "from their honest ballot and cast a move of their side in a race when it beats the honest "
                         "ballot by more than their inertia). Until version 3.0.0: --individual and --response")
    ap.add_argument("--individual", default=None, help=argparse.SUPPRESS)     # replaced by --engine (an error)
    ap.add_argument("--response", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--draws", type=int, default=None,
                    help="--engine belief: how many draws stand for the belief around the poll (default 50). More "
                         "make the expected gains more exact; they do not mean more polls (--samples has no effect)")
    ap.add_argument("--reversal", type=float, default=None,
                    help="--engine belief: how much more it costs a voter to reverse their own preferences: their cost "
                         "(--honesty) is multiplied by 1 + this for the most dishonest ballot the format allows, by less "
                         "for milder reversals, and not raised for exaggeration (default 5)")
    ap.add_argument("--inertia", type=float, default=None,
                    help="--engine inertia: an adaptive voter's inertia is a personal share, uniform from 0 to "
                         "this, of their utility range; they leave their honest ballot only for a move that beats "
                         "it by more (always strategic voters: 0; default 1, from the desertion of a hopeless "
                         "favourite under Plurality, docs/strategy-design.md)")
    ap.add_argument("--inertia-shape", type=float, default=None,
                    help="--engine inertia: an adaptive voter's inertia is --inertia x q ** this, q their "
                         "personal draw (uniform 0..1): 1 uniform (default), below 1 more voters near the largest "
                         "inertia, above 1 more near 0")
    ap.add_argument("--shares", type=int, default=None,
                    help="--engine inertia: how many shares of their side a voter imagines making a move, not "
                         "knowing how many will (the midpoints of that many equal parts of 0..1; default 4)")
    ap.add_argument("--evidence", type=float, default=None,
                    help="--engine inertia: the weight of one round's observed share of the side casting a move, "
                         "against the uniform guess of round 1 (Beta(1, 1); default 4)")
    ap.add_argument("--memory", type=float, default=None,
                    help="--engine inertia: the weight of each earlier round against the round after it, for "
                         "the remembered values of moves and the evidence (0: only the current round; default 0.8)")
    ap.add_argument("--aggressive", type=float, default=None,
                    help="--engine groups: share of strategic voters who exaggerate whenever it cannot hurt; the "
                         "others (kind) only when the polls show a gain (default 0.5)")
    ap.add_argument("--risk", type=int, default=None, choices=[0, 1],
                    help="--engine groups: 1 = each voter is careful or bold by their satisfaction with the polls, "
                         "instead of the fixed --aggressive split (docs/campaigns.md; default 0)")
    ap.add_argument("--risk-tolerance", type=float, default=None,
                    help="--engine groups with --risk 1: how much loss bold voters accept, per unit of their "
                         "shortfall (κ; default 0.1)")
    ap.add_argument("--campaign", type=float, default=None,
                    help="experimental, --engine groups, arithmetic or exact: 1 = every candidate recommends a move each "
                         "round, planned with --coordination of their audience following (docs/campaigns.md); "
                         "0 = off (default)")
    ap.add_argument("--coordination", type=float, default=None,
                    help="individual voters (pooled, belief, arithmetic, exact): the share of their camp (the voters with "
                         "the same favourite; pooled and belief: of their type) a voter expects to vote as they do; with "
                         "--campaign 1: the share of their audience a candidate plans with (default 0.25)")
    ap.add_argument("--honesty", type=float, default=None,
                    help="individual voters (pooled, belief, arithmetic, exact): an adaptive voter's cost of voting "
                         "insincerely is a personal share, uniform from 0 to this, of their utility range; they "
                         "make a move only if it gains more (default 0.3; belief 0.06, which gives "
                         "the desertion surveys measure under Plurality)")
    ap.add_argument("--lazy", type=float, default=0.0,
                    help="laziness of honest ballots, 0..1: each voter has a cut drawn between 0 and this, and ranks, "
                         "approves or scores only candidates whose utility, stretched to 0..1 between least and most "
                         "liked, is at least their cut (0 = full ballots); strategic voters may deviate "
                         "(see docs/model.md, Truncation and laziness)"),
    ap.add_argument("--poll-error", type=float, default=2.0,
                    help="voters treat polls as this many times less precise than their "
                         "sampling error")
    ap.add_argument("--strategic", type=float, default=0.0,
                    help="share of voters who always vote strategically (random, the same for every method)")
    ap.add_argument("--adaptive", type=float, default=None,
                    help="share of voters who decide each poll round whether to vote strategically, by how much "
                         "the race between the two leaders matters to them (see docs/model.md, Partial strategy); "
                         "the rest always vote sincerely. Default: everyone not in --strategic")
    ap.add_argument("--max-score", type=int, default=5,
                    help="score ballots range over 0..max (Score, STAR, MJ, ARA, ...; MCA and 321 keep 3 grades)")
    ap.add_argument("--exits", type=int, default=0, choices=[0, 1],
                    help="1: candidates may withdraw and re-enter strategically; 0 (default; 1 from 2026-11-03 to "
                         "2026-11-18): the field as drawn (see nomination.py)")
    ap.add_argument("--clones", type=int, default=0,
                    help="most clones in the race at once, fielded strategically (0 = none, the default; 2 from "
                         "2026-11-03 to 2026-11-18; see nomination.py)")
    ap.add_argument("--race-cost", type=float, default=RACE_COST,
                    help=f"strategic nomination between the poll rounds (with --exits or --clones): a candidate "
                         f"changes the field only for a gain above this share of their utility range (default "
                         f"{RACE_COST}; inf = only before the race; see nomination.py)")
    ap.add_argument("--start", default="honest", choices=["honest", "previous"],
                    help="what the first poll shows: honest ballots, or the result of a previous election (one "
                         "dummy election under the same settings, its candidates relabelled at random)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--methods", nargs="+", default=None, help="run only these methods or groups (start from none); \"all\" for every method")
    ap.add_argument("--exclude", nargs="+", default=None, help="leave out these methods or groups (from the standard set, or from --methods)")
    ap.add_argument("--participation", action="store_true",
                    help="also check participation (no-show paradox) on sincere and learned ballots; slower")
    ap.add_argument("--manipulation", action="store_true",
                    help="also test coalition manipulation from honest ballots, one- and two-sided (manipulation.py)")
    ap.add_argument("--out", default=None,
                    help="folder for this run (in output/ unless it has a directory); default run-<date>-<time>")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing run in --out")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run in --out (same command): finished elections are kept")
    return ap


def default_params():
    """The run parameters of a plain `python run.py` (the defaults), as written to the results."""
    a = parser().parse_args([])
    a.salience = resolve_salience(vars(a))["salience"]
    return resolve({k: getattr(a, k) for k in PARAMS})


def main():
    ap = parser()
    a = ap.parse_args()

    check_params(a, ap.error)
    out = run_dir(a.out, "run", a.overwrite, a.resume)
    write_command(out, a.resume)
    a.salience = resolve_salience(vars(a))["salience"]   # from the exponent (resolve_salience)
    p = resolve({k: getattr(a, k) for k in PARAMS})
    names = run_selection(a.methods, a.exclude)
    path = os.path.join(out, "elections.csv")
    key = run_key(p, PARAMS)
    t = time.time()
    fp = fingerprints(names, a.workers)
    print(f"fingerprints of {len(fp)} method(s): {time.time() - t:.0f} s")
    if a.resume:
        check_resume_fingerprints(path, fp)
    done, header = resume_state(path, names, {key: [a.rounds]}) if a.resume else ({}, None)
    if a.resume:
        print(f"resuming: {len(done.get(key, ()))} of {a.elections} elections already done")
    sink = CsvSink(path, header)
    try:
        simulate(p, a.elections, a.workers, names, a.participation, sink=sink, skip=done.get(key, set()),
                 manipulation=a.manipulation, fingerprint=fp)
    except KeyboardInterrupt:
        sink.close()
        with open(path, newline="") as f:
            interrupted(out, len({r["election"] for r in csv.DictReader(f)}))
    sink.close()
    with open(path, newline="") as f:     # all elections, including those of an earlier, interrupted start
        results = [numeric(r) for r in csv.DictReader(f)]

    summ = {}
    for m in names:
        sinc = [r for r in results if r["method"] == m and r["ballots"] == "sincere"]
        lrn = [r for r in results if r["method"] == m and r["ballots"] == "learned"]
        s, l = summarize(sinc), summarize(lrn)
        # with nomination: honest on the field as drawn (U_orig, SL_orig)
        o = (summarize([{**r, "U_method": r["U_orig"], "SL": r["SL_orig"]} for r in sinc])
             if sinc and sinc[0].get("U_orig") not in (None, "") else {"VSE": float("nan"), "SLE": float("nan")})
        summ[m] = {"VSE_orig": o["VSE"], "SLE_orig": o["SLE"], "VSE": s["VSE"], "SLE": s["SLE"], "VSE_learned": l["VSE"], "SLE_learned": l["SLE"],
                   "WME": s["WME"], "WME_learned": l["WME"],
                   "CE": s["CE"], "CE_learned": l["CE"],
                   "sincerity": float(np.mean([r["sincerity"] for r in lrn])) if sincerity_defined(m) else float("nan"),
                   "temptation": (float(np.mean([r["temptation"] for r in lrn]))
                                  if lrn and all(isinstance(r.get("temptation"), float) for r in lrn) else float("nan")),
                   "settled": float(np.mean([r["settled"] for r in lrn]))}
    front = set(pareto([[summ[m]["VSE_learned"], summ[m]["SLE_learned"]] for m in names]))

    cols = (["VSE_orig", "SLE_orig"] if a.exits or a.clones else []) + ["VSE", "SLE", "VSE_learned", "SLE_learned", "WME", "WME_learned",
                                                                       "CE", "CE_learned", "sincerity", "temptation", "settled"]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + cols + ["on_front"])
        for i, m in enumerate(names):
            w.writerow([m] + [f"{summ[m][c]:.4f}" for c in cols] + [int(i in front)])

    lines = []
    lines.append(f"{a.elections} elections, {a.voters} voters, {a.cands} candidates, {model_text(a)}, "
          f"{width_text(a)}{cand_text(a.cand_dispersion, a.cand_shift, a.cands_vote)}; {strategy_text({**vars(a), **p}, a.voters)}, "
          f"strategic share {a.strategic}, adaptive share {p['adaptive']}, scores 0..{a.max_score}"
          f"{f', nomination: exits {a.exits}, clones {a.clones}, race cost {a.race_cost}' if a.exits or a.clones else ''}; seed {a.seed}")
    nom = bool(a.exits or a.clones)
    lines.append(f"{'method':<26}" + (f"{'VSE°':>7}{'SLE°':>7}" if nom else "") + f"{'VSE':>7}{'SLE':>7}{'VSE*':>7}{'SLE*':>7}{'WME':>7}{'WME*':>7}{'CE':>7}{'CE*':>7}{'sincerity':>11}{'temptation':>12}{'settled':>9}  front")
    for m in sorted(names, key=lambda m: -summ[m]["VSE_learned"]):
        s = summ[m]
        lines.append(f"{m:<26}" + (f"{s['VSE_orig']*100:7.1f}{s['SLE_orig']*100:7.1f}" if nom else "") + f"{s['VSE']*100:7.1f}{s['SLE']*100:7.1f}{s['VSE_learned']*100:7.1f}{s['SLE_learned']*100:7.1f}"
              f"{s['WME']*100:7.1f}{s['WME_learned']*100:7.1f}"
              f"{s['CE']*100:7.1f}{s['CE_learned']*100:7.1f}"
              + (f"{s['sincerity']*100:10.1f}%" if not np.isnan(s['sincerity']) else f"{'—':>11}")
              + (f"{s['temptation']*100:11.1f}%" if not np.isnan(s['temptation']) else f"{'—':>12}")
              + f"{s['settled']*100:8.0f}%"
              f"  {'*' if names.index(m) in front else ''}")
    lines.append("0 = random ballot, 100 = best candidate; *: with learned ballots; front on VSE*, SLE*; temptation: lower is better"
                 + ("; °: honest on the field as drawn, without nomination (VSE, SLE: honest after nomination)" if nom else ""))
    with open(os.path.join(out, "table.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}/: elections.csv, summary.csv, table.txt, command.txt; analyse with: python analyze.py {out}")


if __name__ == "__main__":
    main()
