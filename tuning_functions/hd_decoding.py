"""Bayesian decoding of head direction from HD-cell ensembles across landmark transitions (pynapple decode_bayes).
Used by notebooks/HD_cells.ipynb and scripts/run_hd_decoding.py (HPC: scripts/hpc/hd_decoding.sh).

    from tuning_functions import hd_decoding as dec
    results = dec.transition_decoding(EXPERIMENTS, transitions, min_speed=3, db=db)
    dec.plot_decoding_errors(results, by="pool"); dec.plot_decoding_offsets(results)

Cells    For a transition A -> B and light condition: the units that are HD cells in A (hd_units: the notebook's
         is_hd, p_mvl and p_mi < ALPHA, mvl > MIN_MVL, stability_r > MIN_STABILITY) and tested in B, from the
         hd_cells.transition_tuning cache. The same cells decode A and B. Units recorded for less than
         MIN_UNIT_COVERAGE of a decoding epoch are dropped and the epoch is cut to when all the others are recorded
         (an unrecorded unit would read as silent); with fewer than MIN_CELLS left, status = "too few cells".
Epoch    The tuning's analysed time (hd_cells.analysis_epoch): sole-presence time of the configuration ∩ light
         condition ∩ valid head direction at >= min_speed.
Decoding nap.decode_bayes (uniform prior) in BIN_S bins, on tuning curves smoothed as for display (SMOOTH_SIGMA) with a
         FLOOR_HZ floor so no direction has zero rate; bins without spikes from the cells are dropped. Error = decoded
         - actual head direction (circular mean over the bin), -180..180 deg. Parts:
           within A / within B  2-fold cross-validation by halves of the epoch (curves of one half decode the other)
           A -> B               A's cached tuning curves decode B: a stable map gives errors like within B, a map
                                that rotated with the landmark gives a constant offset (offset_deg, R near 1); the
                                map's rotation B - A is -offset_deg (plot_decoding_offsets).
"""

import hashlib
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pynapple as nap
import xarray as xr

from behavioural_functions.escape_stats import FG
from tuning_functions import hd_cells as hd

BIN_S = 0.2                # decoding bins (s)
MIN_CELLS = 5              # fewer cells than this: not decoded
MIN_UNIT_COVERAGE = 0.9    # units recorded for less of the decoding epoch are dropped
MIN_MVL = 0.1              # hd_units: as the notebook's is_hd
MIN_STABILITY = 0.5
USE_MI = True
FLOOR_HZ = 0.01            # tuning-curve floor, so log(rate) is finite
CHUNK_S = 1800.0           # decode_bayes copies the counts once per direction bin: decode this much time at a time
PARTS = ["within A", "within B", "A → B"]
PART_COLOURS = {"within B": "#848383", "A → B": "#d95926"}   # outcome colours of hd_cells, CVD-checked on black
CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "hd_decoding"
EDGES = np.linspace(0, 2 * np.pi, hd.BINS + 1)
CENTRES = (EDGES[:-1] + EDGES[1:]) / 2


def hd_units(units, min_mvl=MIN_MVL, min_stability=MIN_STABILITY, use_mi=USE_MI, alpha=hd.ALPHA):
    """Boolean Series: HD cells among transition_tuning rows (the notebook's is_hd with these settings)."""
    ok = units["tested"].eq(True) & (units["p_mvl"] < alpha) & (units["mvl"] > min_mvl)
    if use_mi:
        ok &= units["p_mi"] < alpha
    if min_stability is not None:
        ok &= units["stability_r"] > min_stability
    return ok


def _tuning_array(curves, uids):
    """Smoothed, floored tuning curves (unit x head_direction, Hz) as decode_bayes takes them."""
    return xr.DataArray(np.maximum(hd._smooth(np.asarray(curves, dtype=float)), FLOOR_HZ),
                        coords={"unit": np.asarray(uids), "head_direction": CENTRES}, dims=("unit", "head_direction"))


def _chunks(ep, length=CHUNK_S):
    """ep split into IntervalSets of about `length` s each (whole intervals, long ones cut)."""
    pieces, current, total = [], [], 0.0
    for a, b in zip(ep.start, ep.end):
        while b - a > 0:
            take = min(b - a, length - total)
            current.append((a, a + take))
            total += take
            a += take
            if total >= length:
                pieces.append(current)
                current, total = [], 0.0
    if current:
        pieces.append(current)
    return [nap.IntervalSet(start=[s for s, _ in p], end=[e for _, e in p]) for p in pieces]


def _halves(ep):
    """ep cut into two IntervalSets of equal total length (first and second half in time)."""
    start, end = np.asarray(ep.start), np.asarray(ep.end)
    cum = np.cumsum(end - start)
    mid = cum[-1] / 2
    i = int(np.searchsorted(cum, mid))
    cut = end[i] - (cum[i] - mid)
    first = nap.IntervalSet(start=np.r_[start[:i], start[i]], end=np.r_[end[:i], cut])
    second = nap.IntervalSet(start=np.r_[cut, start[i + 1:]], end=np.r_[end[i], end[i + 1:]])
    return first, second


def _decode(tc, spikes, hd_tsd, ep, bin_s):
    """Signed errors (deg, -180..180) of the bins of ep with spikes: decoded - actual head direction."""
    errors = []
    for chunk in _chunks(ep):
        decoded, _ = nap.decode_bayes(tc, spikes, chunk, bin_s)
        counts = spikes.count(bin_s, chunk)   # same bins as decode_bayes uses
        h = hd_tsd.restrict(chunk)
        cos, sin = (nap.Tsd(t=h.index.values, d=f(h.values), time_support=chunk).bin_average(bin_s, chunk)
                    for f in (np.cos, np.sin))
        actual = pd.Series(np.arctan2(sin.values, cos.values), index=np.round(cos.index.values, 6))
        d = pd.DataFrame({"decoded": decoded.values, "spikes": counts.values.sum(axis=1)},
                         index=np.round(decoded.index.values, 6)).join(actual.rename("actual"), how="inner")
        d = d[(d["spikes"] > 0) & d["decoded"].notna() & d["actual"].notna()]
        errors.append(np.rad2deg(np.angle(np.exp(1j * (d["decoded"].values - d["actual"].values)))))
    return np.concatenate(errors) if errors else np.array([])


def _stats(errors):
    z = np.exp(1j * np.deg2rad(errors)).mean() if len(errors) else np.nan
    return {"n_bins": len(errors), "median_abs_err": float(np.median(np.abs(errors))) if len(errors) else np.nan,
            "offset_deg": float(np.rad2deg(np.angle(z))) if len(errors) else np.nan,
            "R": float(np.abs(z)) if len(errors) else np.nan,
            "error_hist": np.histogram(errors, bins=hd.BINS, range=(-180, 180))[0]}


def decode_part(sess, ep, uids, train=None, bin_s=BIN_S, min_cells=MIN_CELLS):
    """Decode ep of a loaded session with the cells uids: train = {uid: tuning curve (Hz per bin)} decodes all of ep,
    None = 2-fold cross-validation by halves of ep. Returns n_cells, decode_s, status and the error statistics."""
    full = ep.tot_length()
    keep = [u for u in uids if u in sess.coverage and full > 0
            and ep.intersect(sess.coverage[u]).tot_length() >= MIN_UNIT_COVERAGE * full]
    out = {"n_cells": len(keep), "decode_s": 0.0}
    if len(keep) < min_cells:
        return {**out, "status": "too few cells", **_stats(np.array([]))}
    for u in keep:
        ep = ep.intersect(sess.coverage[u])
    out["decode_s"] = ep.tot_length()
    spikes = sess.spikes[keep]
    if train is not None:
        errors = _decode(_tuning_array([train[u] for u in keep], keep), spikes, sess.hd, ep, bin_s)
    else:
        errors = []
        for test, fit in zip(_halves(ep), _halves(ep)[::-1]):
            tc = nap.compute_tuning_curves(spikes, sess.hd, bins=EDGES, epochs=fit, fs=sess.fs,
                                           feature_names=["head_direction"])
            errors.append(_decode(_tuning_array(tc.values, keep), spikes, sess.hd, test, bin_s))
        errors = np.concatenate(errors)
    return {**out, "status": "ok" if len(errors) else "no bins", **_stats(errors)}


def transition_decoding(experiments, transitions=None, lights=hd.LIGHTS, min_speed=None, n_shuffles=hd.N_SHUFFLES,
                        labels=hd.LABELS, min_mvl=MIN_MVL, min_stability=MIN_STABILITY, use_mi=USE_MI, bin_s=BIN_S,
                        min_cells=MIN_CELLS, cache_dir=CACHE_DIR, tuning_cache_dir=hd.CACHE_DIR, db=None,
                        verbose=True):
    """Decoding errors within A, within B and A -> B of every transition and light condition (module doc).

    Needs the hd_cells.transition_tuning results with the same tuning settings (computed if missing). Spikes are
    fetched again, one period at a time, so run it on the HPC; each period's results are saved to
    cache_dir/<experiment>__<settings hash>.pkl as soon as they are computed, so a finished run loads in seconds.
    Returns one row per transition, light and part (PARTS): the transition columns, light, part, n_cells (after the
    coverage check), decode_s, status, n_bins, median_abs_err (deg), offset_deg / R (circular mean and resultant
    length of the errors) and error_hist (counts in BINS bins over -180..180)."""
    db = hd._db(db)
    experiments = [experiments] if isinstance(experiments, str) else list(experiments)
    if transitions is None:
        transitions = hd.landmark_transitions(experiments, db=db)
    tuning, _ = hd.transition_tuning(experiments, transitions, lights=lights, min_speed=min_speed,
                                     n_shuffles=n_shuffles, labels=labels, cache_dir=tuning_cache_dir, db=db,
                                     verbose=verbose)
    tuning = tuning.assign(hd=hd_units(tuning, min_mvl, min_stability, use_mi))
    settings = {"lights": tuple(map(str, lights)), "min_speed": None if min_speed is None else float(min_speed),
                "n_shuffles": int(n_shuffles), "labels": tuple(map(str, labels or ())), "bins": int(hd.BINS),
                "min_hd_confidence": float(hd.MIN_HD_CONFIDENCE), "min_time_s": float(hd.MIN_TIME_S),
                "min_spikes": int(hd.MIN_SPIKES), "min_shift_s": float(hd.MIN_SHIFT_S), "alpha": float(hd.ALPHA),
                "min_mvl": float(min_mvl), "min_stability": None if min_stability is None else float(min_stability),
                "use_mi": bool(use_mi), "bin_s": float(bin_s), "min_cells": int(min_cells),
                "min_unit_coverage": float(MIN_UNIT_COVERAGE), "floor_hz": float(FLOOR_HZ),
                "smooth_sigma": float(hd.SMOOTH_SIGMA)}
    tag = hashlib.md5(repr(sorted(settings.items())).encode()).hexdigest()[:8]
    results = []
    for exp in experiments:
        t = transitions[transitions["experiment"] == exp]
        u = tuning[tuning["experiment"] == exp]
        by_period = {k: g.set_index("uid") for k, g in u.groupby(["landmark", "instance", "light"])}
        none = u.iloc[:0].set_index("uid")
        cells, train = {}, {}
        for tr in t.itertuples():
            key = tuple(getattr(tr, c) for c in hd.TRANSITION_KEY)
            for light in lights:
                a = by_period.get((tr.from_landmark, tr.from_instance, light), none)
                b = by_period.get((tr.to_landmark, tr.to_instance, light), none)
                uids = sorted(set(a.index[a["hd"]]) & set(b.index[b["tested"].eq(True)]))
                cells[key, light] = uids
                train[key, light] = {uid: a.loc[uid, "tuning_curve"] for uid in uids}
        needed = set(zip(t["from_landmark"], t["from_instance"])) | set(zip(t["to_landmark"], t["to_instance"]))
        seq = hd.landmark_sequence(exp, db).set_index(["landmark", "instance"])
        path = Path(cache_dir) / f"{exp}__{tag}.pkl"
        cache = pd.read_pickle(path) if path.exists() else {"rows": pd.DataFrame(), "periods": set()}
        todo = sorted(needed - cache["periods"], key=lambda k: seq.loc[k, "sole_start"])
        if verbose:
            print(f"{exp}: {len(needed)} periods, {len(needed) - len(todo)} decoded, {len(todo)} to decode -> {path}")
        for lm, inst in todo:
            t0 = time.time()
            sess = hd.load_session(exp, periods=(lm, int(inst)), labels=labels, db=db, verbose=verbose)
            rows = []
            for light in lights:
                ep = hd.analysis_epoch(sess, (lm, int(inst)), None if light == "all" else light, min_speed,
                                       seq.loc[(lm, inst), "sole"])[2]
                for tr in t.itertuples():
                    key = tuple(getattr(tr, c) for c in hd.TRANSITION_KEY)
                    base = {**dict(zip(hd.TRANSITION_KEY, key)), "type": tr.type, "pool": tr.pool, "light": light}
                    if (tr.from_landmark, tr.from_instance) == (lm, inst):
                        rows.append({**base, "part": "within A",
                                     **decode_part(sess, ep, cells[key, light], None, bin_s, min_cells)})
                    if (tr.to_landmark, tr.to_instance) == (lm, inst):
                        rows.append({**base, "part": "within B",
                                     **decode_part(sess, ep, cells[key, light], None, bin_s, min_cells)})
                        rows.append({**base, "part": "A → B",
                                     **decode_part(sess, ep, cells[key, light], train[key, light], bin_s, min_cells)})
            cache = {"rows": pd.concat([d for d in (cache["rows"], pd.DataFrame(rows)) if len(d)], ignore_index=True),
                     "periods": cache["periods"] | {(lm, inst)}}
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(cache, path)
            if verbose:
                print(f"  {lm} #{inst} decoded in {(time.time() - t0) / 60:.1f} min, saved")
            del sess
        results.append(cache["rows"])
    results = [d for d in results if len(d)]
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


# ---------------------------------------------------------------------------------------------------------------
# plots

def _paired(results, light):
    """One row per transition with both within B and A -> B decoded (status ok): their median errors and offsets."""
    r = results[(results["light"] == light) & (results["status"] == "ok")]
    p = r.pivot_table(index=hd.TRANSITION_KEY + ["type", "pool"], columns="part",
                      values=["median_abs_err", "offset_deg", "R", "n_cells"], aggfunc="first")
    if not len(p) or ("median_abs_err", "A → B") not in p or ("median_abs_err", "within B") not in p:
        return pd.DataFrame()
    p.columns = [f"{v} [{part}]" for v, part in p.columns]
    return p.dropna(subset=["median_abs_err [A → B]", "median_abs_err [within B]"]).reset_index()


def plot_decoding_errors(results, by="pool", lights=hd.LIGHTS):
    """Median decoding error per transition (dots joined by a line): within B (cross-validated, the baseline) and
    A -> B (A's tuning curves decoding B), grouped by pool (within / across category) or type; one panel per light
    condition, short bars = group medians, dashed = chance (90 deg). A stable HD map keeps A -> B near the baseline."""
    groups = hd.POOLS if by == "pool" else hd.TYPES
    ticks = {"within": "within\ncategory", "across": "across\ncategories"}
    fig, axes = plt.subplots(1, len(lights), figsize=(1.2 + 1.3 * len(groups) * len(lights), 4.4), sharey=True,
                             squeeze=False)
    for ax, light in zip(axes[0], lights):
        p = _paired(results, light)
        ax.axhline(90, color=FG, alpha=0.5, lw=1, ls="--")
        ax.text(len(groups) - 0.45, 92, "chance", ha="right", va="bottom", fontsize=7, color=FG, alpha=0.7)
        for xi, g in enumerate(groups):
            q = p[p[by] == g] if len(p) else p
            for _, row in q.iterrows():
                ax.plot([xi - 0.15, xi + 0.15], [row["median_abs_err [within B]"], row["median_abs_err [A → B]"]],
                        color=FG, alpha=0.35, lw=0.8)
            for dx, part in ((-0.15, "within B"), (0.15, "A → B")):
                v = q[f"median_abs_err [{part}]"].to_numpy() if len(q) else np.array([])
                ax.scatter(np.full(len(v), xi + dx), v, s=22, lw=0, color=PART_COLOURS[part], zorder=3,
                           label=part if xi == 0 else None)
                if len(v):
                    ax.plot([xi + dx - 0.1, xi + dx + 0.1], [np.median(v)] * 2, color=PART_COLOURS[part], lw=2.5)
            ax.text(xi, 183, f"n = {len(q)}" if len(q) else "no data", ha="center", va="bottom", fontsize=8, color=FG)
        ax.set_xticks(range(len(groups)), [ticks.get(g, g.replace(" → ", "\n→ ")) for g in groups], fontsize=8)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylim(0, 195)
        ax.set_yticks([0, 45, 90, 135, 180])
        ax.set_title({"all": "all time"}.get(light, light))
    axes[0, 0].set_ylabel("median |decoding error| (°)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    labels = [{"within B": "within B (cross-validated)", "A → B": "A → B (A's tuning curves)"}[x] for x in labels]
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def plot_decoding_offsets(results, lights=hd.LIGHTS):
    """Rotation of the HD map from A to B per transition = - the circular mean decoding error A -> B (cells whose
    preferred directions all turned by +90 deg are decoded 90 deg behind), on the same axis as
    hd_cells.plot_transition_shifts: a map that rotated sits at the rotation angle with R near 1, a stable one at 0;
    within B (grey) shows the decoder's own bias. One row per transition (time order within each experiment), one
    panel per light condition; right: cells, R of A -> B."""
    ok = results[results["status"] == "ok"]
    keys = list(ok[hd.TRANSITION_KEY].drop_duplicates().itertuples(index=False, name=None))
    row = {k: i for i, k in enumerate(keys)}
    fig, axes = plt.subplots(1, len(lights), figsize=(1.8 + 3.6 * len(lights), 1.6 + 0.24 * max(len(keys), 1)),
                             sharey=True, squeeze=False)
    for ax, light in zip(axes[0], lights):
        p = _paired(results, light)
        ax.axvline(0, color=FG, alpha=0.35, lw=0.8)
        for i in range(1, len(keys)):
            if keys[i][0] != keys[i - 1][0]:
                ax.axhline(i - 0.5, color=FG, alpha=0.35, lw=0.8)   # next experiment
        if len(p):
            y = np.array([row[k] for k in p[hd.TRANSITION_KEY].itertuples(index=False, name=None)])
            for part, size in (("within B", 14), ("A → B", 28)):
                ax.scatter(-p[f"offset_deg [{part}]"], y, s=size, lw=0, color=PART_COLOURS[part], zorder=3,
                           label=part)
            for yi, n, r in zip(y, p["n_cells [A → B]"], p["R [A → B]"]):
                ax.annotate(f"{int(n)}  R {r:.2f}", xy=(1.03, yi), xycoords=("axes fraction", "data"), va="center",
                            fontsize=7, color=FG, annotation_clip=False)
        ax.set_xlim(-180, 180)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xlabel("HD map rotation, B − A (°)")
        ax.set_title({"all": "all time"}.get(light, light))
    ax = axes[0, 0]
    ax.set_yticks(range(len(keys)), [hd._transition_name(k, short=True) for k in keys], fontsize=7)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    handles, labels = ax.get_legend_handles_labels()
    labels = [{"within B": "within B (cross-validated)", "A → B": "A → B; right: cells, R"}[x] for x in labels]
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    return fig
