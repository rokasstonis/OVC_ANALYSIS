"""Head-direction modulation inside object-vector fields: a quick first pass. Used by notebooks/OV_cells.ipynb and
scripts/run_ov_cells.py (HPC: scripts/hpc/ov_cells.sh).

    from tuning_functions import ov_field_hd as ovh
    fhd = ovh.field_hd(EXPERIMENTS, min_speed=3, db=db)            # cached per experiment
    ovh.plot_field_hd(fhd, experiment, identity, uid); ovh.plot_field_hd_summary(fhd, units, "ov_cell_score")

Field    The unit's OV field = peak of its object-centred map (ov_cells.ov_field_peaks: a distance and allocentric
         bearing from the object), placed at object + vector in each object position. In-field samples = the frames
         of that position's epoch (ov_cells.unit_epochs: head position, speed >= min_speed, the unit's recorded time)
         within ROI_CM of that spot, with a reliable head direction.
Ratio    Head direction in N_BINS bins (30 deg). Per bin: observed rate = spikes / time in field; expected rate = mean
         of the unit's 2D rate map (the position's smoothed Cartesian map, ov_cells._place_map) at the animal's
         position over the in-field samples in that bin, i.e. what position alone predicts for where the animal was
         when facing that way. ratio = observed / expected (bins with < MIN_BIN_S in field left out); its mean vector
         length (mvl) and preferred direction (pooled over positions: times, spikes and map values summed). The mvl
         is taken around the curve's mean (_vector), so directions never faced in the field don't make one up.
Null     The head-direction trace circularly shifted relative to position and spikes (kept aligned), by MIN_SHIFT_S ..
         T - MIN_SHIFT_S along each position's joined frames, N_SHUFFLES times: p_mvl, mvl_null_q (99th percentile).
         Slightly liberal: it also breaks any natural link between head direction and position.
Stable   Preferred direction per object position (pref_<p>, with >= MIN_BINS sampled bins) and in the first vs second
         half of each position's frames (pref_half1 / pref_half2): delta_positions = largest pairwise difference,
         delta_halves = their difference; stable = both <= STABLE_DEG (positions: if two or more are available).
         hd_modulated = p_mvl < ALPHA and stable. If the preferred direction isn't stable, don't trust the mvl.
Tested   >= MIN_FIELD_SPIKES spikes in field and >= MIN_BINS head-direction bins with >= MIN_BIN_S (pooled).
"""

import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from behavioural_functions.escape_stats import FG
from tuning_functions import hd_cells as hd
from tuning_functions import ov_cells as ov
from tuning_functions import spatial_score as sps

ROI_CM = 20.0
N_BINS = 12                # 30 deg head-direction bins (in-field sampling is sparse)
MIN_BIN_S = 1.0            # a head-direction bin counts with at least this much in-field time
MIN_BINS = 8               # sampled bins needed for an mvl (pooled, and per position / half for the stability check)
MIN_FIELD_SPIKES = 50
STABLE_DEG = 45.0
N_SHUFFLES = 200
ALPHA = 0.01
VERSION = 1
CENTRES = (np.arange(N_BINS) + 0.5) * 2 * np.pi / N_BINS
POSITION_COLOURS = {"1": "#3987e5", "2": "#d95926", "3": "#199e70"}   # CVD-checked on black


def _samples(epoch, centre):
    """In-field frames of one epoch (indices into its joined frames), their 2D-map value, spikes per frame, and
    the epoch's head-direction trace for shifting."""
    ctx = epoch.ctx
    frames = np.flatnonzero(np.hypot(ctx.smoothed_x - centre[0], ctx.smoothed_y - centre[1]) < ROI_CM)
    rate_map = ov._place_map(epoch)
    spikes = np.bincount(sps.match_spikes_to_position(epoch.spikes, ctx.pos_t), minlength=len(ctx.pos_t))
    return SimpleNamespace(frames=frames, map_val=rate_map[ctx.position_bin_iy[frames], ctx.position_bin_ix[frames]],
                           spikes=spikes[frames], hd=epoch.hd, n=len(ctx.pos_t),
                           dt=float(np.median(np.diff(ctx.pos_t))))


def _subset(s, keep):
    return SimpleNamespace(frames=s.frames[keep], map_val=s.map_val[keep], spikes=s.spikes[keep], hd=s.hd, n=s.n,
                           dt=s.dt)


def _ratio(samples, shifts):
    """(observed / expected per head-direction bin, sampled bins) pooled over `samples`, each with the head
    direction shifted by its `shift` frames."""
    time_s, spikes, map_sum, n = (np.zeros(N_BINS) for _ in range(4))
    for s, shift in zip(samples, shifts):
        h = s.hd[(s.frames - shift) % s.n]
        ok = np.isfinite(h)
        b = np.clip((h[ok] / (2 * np.pi) * N_BINS).astype(int), 0, N_BINS - 1)
        count = np.bincount(b, minlength=N_BINS)
        n += count
        time_s += count * s.dt
        spikes += np.bincount(b, weights=s.spikes[ok], minlength=N_BINS)
        map_sum += np.bincount(b, weights=s.map_val[ok], minlength=N_BINS)
    sampled = time_s >= MIN_BIN_S
    with np.errstate(invalid="ignore", divide="ignore"):
        expected = map_sum / n
        ratio = np.where(sampled & (expected > 0), spikes / time_s / expected, np.nan)
    return ratio, sampled


def _vector(ratio):
    """(mvl, preferred direction in deg 0..360) of a ratio curve over its sampled bins; NaN with < MIN_BINS.
    |sum (r - mean r) e^(i theta)| / sum r: the usual mean vector length when every bin is sampled (the mean term
    then sums to 0), but a flat curve sampled over part of the circle gives 0 instead of a spurious vector towards
    the sampled directions (in-field sampling often misses directions, e.g. near a wall)."""
    ok = np.isfinite(ratio)
    if ok.sum() < MIN_BINS:
        return np.nan, np.nan
    r = ratio[ok]
    z = np.sum((r - r.mean()) * np.exp(1j * CENTRES[ok]))
    return float(np.abs(z) / r.sum()), float(np.degrees(np.angle(z)) % 360)


def _circ_diff(a, b):
    return float(abs((a - b + 180) % 360 - 180))


def unit_field_hd(epochs, positions, vector, rng, n_shuffles=N_SHUFFLES):
    """The analysis (module doc) for one unit: epochs = ov_cells.unit_epochs(...), positions to use, vector = field
    - object (cm). Returns a dict of results and curves."""
    samples = {p: _samples(epochs[p], epochs[p].object_xy + vector) for p in positions}
    pooled = [samples[p] for p in positions]
    ratio, sampled = _ratio(pooled, [0] * len(pooled))
    field_spikes = int(sum(s.spikes[np.isfinite(s.hd[s.frames])].sum() for s in pooled))
    out = {"field_time_s": float(sum(np.isfinite(s.hd[s.frames]).sum() * s.dt for s in pooled)),
           "field_spikes": field_spikes, "bins_sampled": int(sampled.sum())}
    if field_spikes < MIN_FIELD_SPIKES or sampled.sum() < MIN_BINS:
        return {**out, "field_tested": False}
    mvl, pref = _vector(ratio)
    min_shift = [int(ov.MIN_SHIFT_S / s.dt) for s in pooled]
    null = np.array([_vector(_ratio(pooled, [rng.integers(m, max(s.n - m, m + 1)) for s, m in zip(pooled, min_shift)])[0])[0]
                     for _ in range(n_shuffles)])
    null = null[np.isfinite(null)]
    per_position = {p: _ratio([samples[p]], [0])[0] for p in positions}
    halves = [_ratio([_subset(s, (s.frames < s.n / 2) == first) for s in pooled], [0] * len(pooled))[0]
              for first in (True, False)]
    prefs = {p: _vector(r)[1] for p, r in per_position.items()}
    half_prefs = [_vector(r)[1] for r in halves]
    valid = [v for v in prefs.values() if np.isfinite(v)]
    delta_positions = max((_circ_diff(a, b) for i, a in enumerate(valid) for b in valid[i + 1:]), default=np.nan)
    delta_halves = _circ_diff(*half_prefs) if all(np.isfinite(half_prefs)) else np.nan
    stable = (np.isfinite(delta_halves) and delta_halves <= STABLE_DEG
              and (not np.isfinite(delta_positions) or delta_positions <= STABLE_DEG))
    p_mvl = (1 + int(np.sum(null >= mvl))) / (1 + len(null)) if len(null) else np.nan
    return {**out, "field_tested": True, "mvl": mvl, "preferred_deg": pref,
            "mvl_null_q": float(np.quantile(null, 1 - ALPHA)) if len(null) else np.nan, "p_mvl": p_mvl,
            **{f"pref_{p}": prefs.get(p, np.nan) for p in ov.POSITIONS},
            **{f"mvl_{p}": _vector(per_position[p])[0] if p in per_position else np.nan for p in ov.POSITIONS},
            "pref_half1": half_prefs[0], "pref_half2": half_prefs[1], "delta_halves": delta_halves,
            "delta_positions": delta_positions, "stable": bool(stable),
            "hd_modulated": bool(np.isfinite(p_mvl) and p_mvl < ALPHA and stable),
            "ratio": ratio.astype(np.float32), "ratio_halves": [r.astype(np.float32) for r in halves],
            "ratio_positions": {p: r.astype(np.float32) for p, r in per_position.items()}}


def field_hd_analysis(experiment, units=None, min_speed=None, labels=hd.LABELS, n_shuffles=N_SHUFFLES, seed=0,
                      cache_dir=ov.CACHE_DIR, db=None, verbose=True, data=None):
    """unit_field_hd for every tested unit of an experiment (both identities; filter by an OV criterion
    afterwards), cached in cache_dir/<experiment>__fieldhd__<hash>.pkl. units = the experiment's ov_cells units
    (loaded from the ov_cells cache if not given); data = ov_cells.load_ov_data(...) with head direction (loaded,
    or fetched again where it predates head direction, if not given). Returns one row per unit x identity."""
    settings = {**ov._settings(min_speed, labels, ov.N_SHUFFLES, 0), "fieldhd_n_shuffles": int(n_shuffles),
                "fieldhd_seed": int(seed), "roi_cm": ROI_CM, "n_bins": N_BINS, "min_bin_s": MIN_BIN_S,
                "min_bins": MIN_BINS, "min_field_spikes": MIN_FIELD_SPIKES, "stable_deg": STABLE_DEG,
                "fieldhd_version": VERSION}
    tag = hashlib.md5(repr(sorted(settings.items())).encode()).hexdigest()[:8]
    path = Path(cache_dir) / f"{experiment}__fieldhd__{tag}.pkl"
    if path.exists():
        if verbose:
            print(f"{experiment}: field head direction cached -> {path}")
        return pd.read_pickle(path)
    t0 = time.time()
    if units is None:
        units, _ = ov.ov_analysis(experiment, min_speed=min_speed, labels=labels, cache_dir=cache_dir, db=db,
                                  verbose=verbose)
    ovd = data if data is not None else ov.load_ov_data(experiment, min_speed, labels, cache_dir, db, verbose)
    if any("hd" not in d for d in ovd.data.values()):
        raise ValueError(f"the {experiment} data cache has no head direction: run ov_cells.load_ov_data (HPC: "
                         "scripts/hpc/ov_cells.sh) to load it again")
    peaks = ov.ov_field_peaks(units[(units["experiment"] == experiment) & units["tested"].eq(True)])
    rows = []
    for r in peaks.itertuples():
        base = {"experiment": experiment, "identity": r.identity, "uid": r.uid,
                "peak_distance_cm": r.peak_distance_cm, "peak_bearing_deg": r.peak_bearing_deg}
        if not np.isfinite(r.peak_distance_cm):
            rows.append({**base, "field_tested": False})
            continue
        epochs = ov.unit_epochs(ovd, r.identity, r.uid)
        positions = [p for p in r.positions.split(",") if p in epochs]
        theta = np.deg2rad(r.peak_bearing_deg)
        vector = r.peak_distance_cm * np.array([np.cos(theta), np.sin(theta)])
        rows.append({**base, **unit_field_hd(epochs, positions, vector, np.random.default_rng([seed, int(r.uid)]),
                                             n_shuffles)})
    out = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, path)
    if verbose:
        tested = out["field_tested"].eq(True)
        print(f"{experiment}: field head direction of {int(tested.sum())} of {len(out)} unit-identities, "
              f"{int(out.get('hd_modulated', pd.Series(dtype=bool)).eq(True).sum())} modulated, "
              f"{(time.time() - t0) / 60:.1f} min -> {path}")
    return out


def field_hd(experiments, **kwargs):
    """field_hd_analysis for several experiments, concatenated."""
    experiments = [experiments] if isinstance(experiments, str) else list(experiments)
    return pd.concat([field_hd_analysis(exp, **kwargs) for exp in experiments], ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------
# plots

def _polar(ax, ratio, **kw):
    r = np.asarray(ratio, dtype=float)
    ax.plot(np.r_[CENTRES, CENTRES[0]], np.r_[r, r[0]], **kw)


def plot_field_hd(fhd, experiment, identity, uid):
    """Observed / expected rate in the OV field vs head direction (0 = arena +x, counter-clockwise; 1 = what
    position predicts). Left: pooled over positions (white) and first / second half (dashed / dotted). Right: per
    object position. Gaps = bins with < MIN_BIN_S in field."""
    r = fhd[(fhd["experiment"] == experiment) & (fhd["identity"] == identity) & (fhd["uid"] == uid)]
    if not len(r) or not r["field_tested"].iloc[0]:
        raise ValueError(f"uid {uid} has no tested {identity} field in {experiment}")
    r = r.iloc[0]
    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "polar"}, figsize=(8.4, 4.4))
    _polar(axes[0], r["ratio"], color=FG, lw=2, label="pooled")
    for ratio, ls, label in zip(r["ratio_halves"], ("--", ":"), ("first half", "second half")):
        _polar(axes[0], ratio, color=FG, lw=1, ls=ls, label=label)
    for p, ratio in r["ratio_positions"].items():
        _polar(axes[1], ratio, color=POSITION_COLOURS.get(p, FG), lw=1.5, label=f"{identity} {p}")
    for ax in axes:
        _polar(ax, np.ones(N_BINS), color=FG, lw=0.6, alpha=0.4)   # observed = expected
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["0", "90", "180", "270"], fontsize=7)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(axis="y", labelsize=6)
        ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.25, -0.2), frameon=False)
    axes[0].set_title("pooled and halves", fontsize=9)
    axes[1].set_title("per object position", fontsize=9)
    fig.suptitle(f"{experiment} · {identity} · uid {uid}: field {r['peak_distance_cm']:.0f} cm at "
                 f"{r['peak_bearing_deg']:.0f}° from the object\nmvl {r['mvl']:.2f} (99th pct of shifts "
                 f"{r['mvl_null_q']:.2f}, p {r['p_mvl']:.3f}), preferred {r['preferred_deg']:.0f}°, Δ halves "
                 f"{r['delta_halves']:.0f}°, Δ positions {r['delta_positions']:.0f}° · "
                 f"{'stable' if r['stable'] else 'NOT stable'}", fontsize=9)
    fig.tight_layout()
    return fig


def plot_field_hd_summary(fhd, units=None, criterion=None):
    """Per identity: mvl of the in-field observed / expected curve vs its shift null (99th percentile); above the
    diagonal = beats its shifts. Filled = stable preferred direction, hollow = not. Only units passing `criterion`
    (a column of ov_cells units, e.g. "ov_cell_score") if given."""
    f = fhd[fhd["field_tested"].eq(True)]
    if units is not None and criterion is not None:
        keep = units[units[criterion].eq(True)][["experiment", "identity", "uid"]]
        f = f.merge(keep, on=["experiment", "identity", "uid"])
    identities = [i for i in ov.IDENTITIES if i in set(f["identity"])]
    fig, axes = plt.subplots(1, max(len(identities), 1), figsize=(4.4 * max(len(identities), 1), 4.2), squeeze=False)
    top = float(np.nanmax(f[["mvl", "mvl_null_q"]].to_numpy())) * 1.05 if len(f) else 1.0
    for ax, identity in zip(axes[0], identities):
        g = f[f["identity"] == identity]
        stable = g["stable"].eq(True).to_numpy()
        ax.plot([0, top], [0, top], color=FG, lw=0.8, alpha=0.5)
        ax.scatter(g["mvl_null_q"][stable], g["mvl"][stable], s=20, lw=0, color=ov.SUMMARY_COLOURS[0],
                   label="stable preferred direction")
        ax.scatter(g["mvl_null_q"][~stable], g["mvl"][~stable], s=20, lw=1, facecolors="none",
                   edgecolors=ov.SUMMARY_COLOURS[0], label="not stable")
        n_mod = int(g["hd_modulated"].eq(True).sum())
        ax.set_title(f"{identity}: {n_mod} of {len(g)} modulated (p < {ALPHA:g} and stable)", fontsize=9)
        ax.set_xlabel("mvl, 99th percentile of head-direction shifts")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    axes[0, 0].set_ylabel("mvl of observed / expected")
    label = f" ({criterion})" if criterion else ""
    fig.suptitle(f"Head-direction modulation inside the OV field{label}", fontsize=9)
    fig.tight_layout()
    return fig


def plot_field_hd_counts(fhd, units, criterion="ov_cell_score"):
    """Per identity, of the units passing `criterion` (a column of ov_cells units): how many had a tested field with
    an mvl above its head-direction shifts (p_mvl < ALPHA), a stable preferred direction, and both (hd_modulated)."""
    keep = units.loc[units["tested"].eq(True) & units[criterion].eq(True), ["experiment", "identity", "uid"]]
    f = keep.merge(fhd[["experiment", "identity", "uid", "field_tested", "p_mvl", "stable", "hd_modulated"]],
                   how="left")
    tested = f["field_tested"].eq(True)
    above = tested & (f["p_mvl"] < ALPHA)
    stable = tested & f["stable"].eq(True)
    criteria = {"OV cells": pd.Series(True, index=f.index), f"mvl > shifts\n(p < {ALPHA:g})": above, f"stable\n(≤ {STABLE_DEG:g}°)": stable,
                "mvl > shifts\n& stable": tested & f["hd_modulated"].eq(True)}
    identities = [i for i in ov.IDENTITIES if i in set(f["identity"])]
    fig, axes = plt.subplots(1, max(len(identities), 1), figsize=(1.0 + 1.1 * len(criteria) * max(len(identities), 1),
                                                                   4.2), squeeze=False, sharey=True)
    x = np.arange(len(criteria))
    for ax, identity in zip(axes[0], identities):
        mine = f["identity"].eq(identity)
        counts = [int((c & mine).sum()) for c in criteria.values()]
        ax.bar(x, counts, width=0.6, color=ov.SUMMARY_COLOURS[0])
        for xi, c in zip(x, counts):
            ax.text(xi, c, str(c), ha="center", va="bottom", fontsize=8, color=FG)
        ax.set_xticks(x, list(criteria), fontsize=8)
        ax.set_title(f"{identity}: {int(mine.sum())} unit-experiments ({criterion})", fontsize=9)
    axes[0, 0].set_ylabel("units")
    fig.suptitle("Head-direction modulation inside the OV field", fontsize=9)
    fig.tight_layout()
    return fig
