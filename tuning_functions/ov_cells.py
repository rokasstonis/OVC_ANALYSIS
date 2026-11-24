"""Object-vector (OV) cells: does a unit fire at a fixed distance and allocentric bearing from an object, so that its
field moves with the object? Two strategies, run on the same units and epochs (Andersson et al., 2021). Used by
notebooks/OV_cells.ipynb and scripts/run_ov_cells.py (HPC: scripts/hpc/ov_cells.sh).

    from tuning_functions import ov_cells as ov
    ov.epoch_periods("ProjectAeonOVC-2026-09-14_001")                       # the periods analysed
    units, fields = ov.ov_cells(EXPERIMENTS, min_speed=3, db=db)           # cached per experiment
    units = ov.compare_with_hd(units, hd_tuning, is_hd)                    # beside the HD-cell flags

Epochs   Per experiment and object identity (Shelter, Object): one epoch per position 1-3, pooling every instance of
         that position (only the time it was the only landmark present, hd_cells.landmark_sequence), and the empty
         arena (every "none" period). Frames: valid head position (Kinematics head_position, ear midpoint, cm) at
         speed >= min_speed. Maps are compared only across different positions, so a place cell can't score by
         matching the same position. Pooled instances are aligned on the object: positions shifted by (mean centre
         of the position - that instance's centre). Object location = registered centre (ObjectRegistration).
Units    UnitMatching global units keyed by uid = insertion_number * 100000 + global_unit, as hd_cells (join the two on
         experiment + uid). Each unit uses only the frames within its recorded time (hd_cells.load_session
         coverage); the frames of an epoch are joined end to end on a continuous clock, so the time-based functions
         of spatial_score / ov_score / confirmatory_tests (spike matching, circular shifts, ROI time) don't count
         the gaps. A unit is tested with >= MIN_SPIKES spikes in at least two position epochs.
Strategy 1  OV score (ov_score.py): distance x bearing (object -> animal) rate maps per position (DIST_BIN_CM x
         ANGLE_BIN_DEG bins, smoothed OV_SMOOTH_BINS), mean pairwise Pearson r over bins with >= MIN_OCCUPANCY_S in
         both maps, against N_SHUFFLES circular shifts per epoch: ov_cell_score = above their PERCENTILE.
         place_r = the same correlation of Cartesian rate maps (a place cell: high place_r, low ov_score).
Strategy 2  Bayesian fields (baysian_field_inference.py) + confirmatory tests (confirmatory_tests.py), for each
         variant: "paper" (the likelihood as published) and "corrected" (minus what a cell firing at its mean rate
         everywhere would give, so heavily visited places don't win). Per position P: fields with the prior at the
         object in P; empty-arena fields with the same prior; new = no empty field within NEW_FIELD_CM (not tested if
         the empty arena has < MIN_EMPTY_S or < MIN_SPIKES); each new field's vector (field - object) is moved onto
         every other position Q, where the ROI_RADIUS_CM circle at object_Q + vector must beat its circular shifts
         (p < ROI_ALPHA, with >= ROI_MIN_S in it and its centre in the arena). Confirmed = significant in every
         testable Q (at least one); ov_cell_bayes_<variant> = any confirmed field. place_rate_<Q> = the rate at the
         field's old room location in Q (high for a place field, not for an OV field).
Novelty  ov_score_novelty / add_ov_score_novelty, for the OV-score cells: the field (peak of the object-centred map)
         placed at object_P + vector in each position must have no field there in the empty arena (circle vs circular
         shifts, p >= ROI_ALPHA) and fire > FOLLOW_RATIO x the empty-arena rate there with the object present;
         ov_cell_novel = OV-score cell novel in every testable position. Needs the data cache (empty-arena spikes).
Room     ov_score_place_control / add_ov_score_place_control, for the OV-score cells: place_r against its own
         circular shifts (paired with the OV score's; ov_cell_not_place = place_r not significant or z_place < z_ov)
         and the follows-the-object check below applied to the map field (ov_cell_follows). Needs the data cache.
Follows  add_follow_flags (applied by ov_cells): a confirmed field follows the object if, in every other position Q
         where it was tested and the two circles don't overlap (objects >= 2 ROI_RADIUS_CM apart), the rate at
         object_Q + vector is > FOLLOW_RATIO x the rate at the field's old room location (place_rate_<Q>). Confirmation
         alone also passes cells that fire more wherever the object is but just as much where it was;
         ov_cell_bayes_follow_<variant> = any field confirmed and following.
"""

import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import pandas as pd
from scipy.ndimage import gaussian_filter

from behavioural_functions import exploration_patterns as expt
from behavioural_functions.escape_stats import FG
from tuning_functions import baysian_field_inference as bfi
from tuning_functions import confirmatory_tests as ct
from tuning_functions import hd_cells as hd
from tuning_functions import ov_score as ovs
from tuning_functions import spatial_score as sps
from utils.dj_queries import experiment_end, to_seconds

IDENTITIES = ("Shelter", "Object")
POSITIONS = ("1", "2", "3")
EMPTY = "empty"
LANDMARKS = r"(shelter|object) [123]"   # lower-case landmark names analysed
MIN_SPIKES = 100           # per epoch, for a unit to be tested in it
MIN_EMPTY_S = 600.0        # empty-arena time needed for the new-field criterion
DIST_BIN_CM = 5.0          # OV maps
ANGLE_BIN_DEG = 10.0
OV_SMOOTH_BINS = 1.5
MIN_OCCUPANCY_S = 0.5      # bins with less time in either map don't enter the correlations
PLACE_BIN_CM = 5.0         # Cartesian maps (place control, and the grid the Bayesian 1 cm grid spans)
PLACE_SMOOTH_BINS = 2.0
N_SHUFFLES = 200
MIN_SHIFT_S = 20.0
PERCENTILE = 99.0
FIELD_BIN_CM = 1.0         # Bayesian evaluation grid
SELECTOR_RADIUS_CM = 15.0
FLOOR = 1.1
LAMBDA_SCALE = 400.0       # prior variance (cm^2): sd 20 cm around the object
N_CANDIDATES = 50
MIN_SEPARATION_CM = 10.0
NEW_FIELD_CM = 2.0
ROI_RADIUS_CM = 15.0
ROI_MIN_S = 10.0
ROI_ALPHA = 0.01
FOLLOW_RATIO = 1.5         # follows the object: rate at object + vector > this x the rate at the field's old location
VARIANTS = ("paper", "corrected")
DATA_VERSION = 1
PLACE_MAP_VERSION = 2       # 2: room maps smoothed as counts / time (ov_analysis refreshes older results' maps)
CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "ov_cells"
ID_COLUMNS = ["subject", "insertion_number", "electrode_group", "global_unit", "label"]
SUMMARY_COLOURS = ("#00479e", "#d95926")   # OV cells / of which HD cells, CVD-checked on black
POPULATION_CMAP = LinearSegmentedColormap.from_list(   # plot_ov_population: white (min) to the OV-cell blue (max)
    "white_blue", ["white", SUMMARY_COLOURS[0]])
UNIT_COLOURS = (*SUMMARY_COLOURS, "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")   # plot_ov_overlay
LOG_POSTERIOR_RANGE = 30.0  # plot_bayes_fields colour scale: log10 posterior / peak from -this to 0 (thousands
                            # of spikes make the posterior extremely peaked)


# ---------------------------------------------------------------------------------------------------------------
# periods and data

def epoch_periods(experiment, db=None):
    """The periods analysed, in time order: identity ("Shelter" / "Object" / "empty"), position ("1".."3" /
    "empty"), landmark, instance, sole [(start, end)] (time the landmark was the only one present; the whole period
    for the empty arena), sole_h, object_xy (registered centre in cm, NaN for the empty arena)."""
    db = hd._db(db)
    seq = hd.landmark_sequence(experiment, db)
    seq = seq[seq["landmark"].str.lower().str.fullmatch(LANDMARKS)]
    periods = expt.landmark_periods(experiment, db)
    object_ids = periods.set_index(["landmark", "instance"])["object_ids"]
    objects = pd.DataFrame((db.behav.ObjectRegistration.Object & {"experiment_name": experiment})
                           .proj("object_onset", "centre_x_cm", "centre_y_cm").to_dicts()).set_index("object_id")
    rows = []
    for p in seq.itertuples():
        ids = [int(i) for i in object_ids.loc[(p.landmark, p.instance)]]
        centre = objects.loc[ids].sort_values("object_onset").iloc[-1]   # the period's last registration
        identity, position = p.landmark.split()
        rows.append({"identity": identity, "position": position, "landmark": p.landmark, "instance": int(p.instance),
                     "sole": p.sole, "sole_h": p.sole_h,
                     "object_xy": (float(centre["centre_x_cm"]), float(centre["centre_y_cm"]))})
    end = experiment_end(db, experiment)
    for p in periods[periods["landmark"] == "none"].itertuples():
        e = end if pd.isna(p.end) else p.end
        rows.append({"identity": EMPTY, "position": EMPTY, "landmark": "none", "instance": int(p.instance),
                     "sole": [(p.start, e)], "sole_h": (e - p.start).total_seconds() / 3600,
                     "object_xy": (np.nan, np.nan)})
    out = pd.DataFrame(rows)
    out["start"] = [w[0][0] for w in out["sole"]]
    return out.sort_values("start").drop(columns="start").reset_index(drop=True)


def _extract(sess, period, min_speed):
    """Analysed frames (t, x, y) of one loaded period and, per unit, its spike times and recorded time in them."""
    f = sess.frames
    t = f["t"].values
    sel = f["x"].notna().values & f["y"].notna().values
    if min_speed is not None:
        sel &= f["speed"].values >= min_speed
    in_sole = np.zeros(len(t), dtype=bool)
    for a, b in period["sole"]:
        a_s, b_s = to_seconds([a, b], sess.ref)
        in_sole |= (t >= a_s) & (t < b_s)
    sel &= in_sole
    ep = hd._frame_intervals(t, sel, sess.dt)
    spikes, coverage = {}, {}
    for uid in sess.spikes.keys():
        cov = sess.coverage[uid].intersect(ep)
        if cov.tot_length() > 0:
            spikes[int(uid)] = sess.spikes[uid].restrict(cov).index.values
            coverage[int(uid)] = (np.asarray(cov.start), np.asarray(cov.end))
    head = np.where(f["valid"].values, f["hd"].values, np.nan)   # rad 0..2pi, NaN where the ear axis is unreliable
    return {"identity": period["identity"], "position": period["position"], "landmark": period["landmark"],
            "instance": int(period["instance"]), "object_xy": period["object_xy"], "dt": float(sess.dt),
            "t": t[sel], "x": f["x"].values[sel], "y": f["y"].values[sel], "hd": head[sel], "spikes": spikes,
            "coverage": coverage}


def _data_path(experiment, min_speed, labels, cache_dir):
    settings = {"min_speed": None if min_speed is None else float(min_speed),
                "labels": tuple(map(str, labels or ())), "version": DATA_VERSION}
    tag = hashlib.md5(repr(sorted(settings.items())).encode()).hexdigest()[:8]
    return Path(cache_dir) / f"{experiment}__data__{tag}.pkl"


def load_ov_data(experiment, min_speed=None, labels=hd.LABELS, cache_dir=CACHE_DIR, db=None, verbose=True,
                 head_direction=True):
    """Frames and spikes of every analysed period of an experiment (epoch_periods), fetched one period at a time
    with hd_cells.load_session and cached in cache_dir/<experiment>__data__<hash>.pkl as each period is done (the
    slow part; run on the HPC). Periods cached before head direction was stored are fetched again unless
    head_direction=False (enough for everything but ov_field_hd). Returns a namespace: experiment, periods
    (epoch_periods), data {(landmark, instance): frames / head direction / spikes / coverage}, units (uid + IDs),
    arena_centre, arena_radius."""
    db = hd._db(db)
    periods = epoch_periods(experiment, db)
    path = _data_path(experiment, min_speed, labels, cache_dir)
    if path.exists():
        cache = pd.read_pickle(path)
    else:
        centre, radius = expt._arena(db, experiment)
        cache = {"data": {}, "units": pd.DataFrame(), "arena": (centre, radius)}
    # periods cached before head direction was stored are loaded again (same frames, so results stay valid)
    loaded = lambda d: d is not None and ("hd" in d or not head_direction)
    todo = [p for p in periods.to_dict("records") if not loaded(cache["data"].get((p["landmark"], p["instance"])))]
    if verbose:
        stale = sum((p["landmark"], p["instance"]) in cache["data"] for p in todo)
        print(f"{experiment}: {len(periods)} periods, {len(periods) - len(todo)} loaded, {len(todo)} to load "
              f"({sum(p['sole_h'] for p in todo):.1f} h{f'; {stale} cached without head direction' if stale else ''})"
              f" -> {path}")
    for p in todo:
        t0 = time.time()
        sess = hd.load_session(experiment, periods=(p["landmark"], p["instance"]), labels=labels, db=db,
                               verbose=verbose)
        cache["data"][(p["landmark"], p["instance"])] = _extract(sess, p, min_speed)
        ids = sess.units.reset_index()[["uid", *ID_COLUMNS]]
        cache["units"] = (pd.concat([cache["units"], ids]) if len(cache["units"]) else ids).drop_duplicates("uid")
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(cache, path)
        if verbose:
            print(f"  {p['landmark']} #{p['instance']} loaded in {(time.time() - t0) / 60:.1f} min, saved")
        del sess
    centre, radius = cache["arena"]
    return SimpleNamespace(experiment=experiment, periods=periods, data=cache["data"], units=cache["units"],
                           arena_centre=np.asarray(centre, dtype=float), arena_radius=float(radius))


def _unit_epoch(data, keys, uid, arena):
    """One unit's epoch from periods `keys` (instances of one position, or the empty arena): its frames within its
    recorded time, aligned on the object and joined end to end, its spikes on that joined clock, the
    SpatialContext over the arena square, and hd (head direction per frame, rad, NaN = unreliable; None if the data
    cache predates it). None if the unit has no frames there."""
    xs, ys, hds, spikes, offset = [], [], [], [], 0
    has_hd = all("hd" in data[k] for k in keys)
    objects = np.array([data[k]["object_xy"] for k in keys], dtype=float)
    centre = objects.mean(axis=0) if np.isfinite(objects).all() else np.array([np.nan, np.nan])
    dt = data[keys[0]]["dt"]
    for k, obj in zip(keys, objects):
        d = data[k]
        if uid not in d["spikes"]:
            continue
        start, end = d["coverage"][uid]
        i = np.searchsorted(start, d["t"], side="right") - 1
        inside = (i >= 0) & (d["t"] < end[np.clip(i, 0, None)])
        t = d["t"][inside]
        if len(t) < 2:
            continue
        shift = centre - obj if np.isfinite(centre).all() else np.zeros(2)
        xs.append(d["x"][inside] + shift[0])
        ys.append(d["y"][inside] + shift[1])
        if has_hd:
            hds.append(d["hd"][inside])
        spikes.append((offset + hd._closest_frame(t, d["spikes"][uid])) * dt)
        offset += len(t)
    if not offset:
        return None
    (cx, cy), r = arena
    t_join = np.arange(offset) * dt
    ctx = sps.prepare_spatial_context(np.concatenate(xs), np.concatenate(ys), t_join, PLACE_BIN_CM,
                                      x_range=(cx - r, cx + r), y_range=(cy - r, cy + r), position_smooth_window=None)
    return SimpleNamespace(ctx=ctx, spikes=np.sort(np.concatenate(spikes)), object_xy=centre, time_s=offset * dt,
                           hd=np.concatenate(hds) if has_hd else None)


def unit_epochs(ovd, identity, uid, min_spikes=MIN_SPIKES):
    """{position: epoch} for the positions of `identity` where the unit has >= min_spikes, plus EMPTY (any count;
    check before use). Epoch: ctx (SpatialContext), spikes (joined clock), object_xy, time_s."""
    arena = (ovd.arena_centre, ovd.arena_radius)
    out = {}
    for position in [*POSITIONS, EMPTY]:
        keys = [k for k, d in ovd.data.items() if d["position"] == position and
                (position == EMPTY or d["identity"] == identity)]
        e = _unit_epoch(ovd.data, keys, uid, arena) if keys else None
        if e is not None and (position == EMPTY or len(e.spikes) >= min_spikes):
            out[position] = e
    return out


# ---------------------------------------------------------------------------------------------------------------
# the two strategies for one unit

def _place_map(epoch, spikes=None):
    """Smoothed Cartesian rate map (Hz) of one epoch over the arena square (PLACE_BIN_CM bins): spike counts and time
    per bin smoothed separately (PLACE_SMOOTH_BINS) and divided, NaN where never visited. (Smoothing the rate with
    unvisited bins as 0, as spatial_score.compute_rate_map does, darkens every map alike at the arena wall, which
    alone correlates the maps of different positions.) spikes = other spike times on the epoch's clock (e.g.
    shifted) instead of its own."""
    ctx = epoch.ctx
    i = sps.match_spikes_to_position(epoch.spikes if spikes is None else spikes, ctx.pos_t)
    counts = sps.compute_spike_count_map(ctx.position_bin_ix[i], ctx.position_bin_iy[i], ctx.bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ctx.occupancy_map > 0, gaussian_filter(counts, PLACE_SMOOTH_BINS, mode="constant")
                        / gaussian_filter(ctx.occupancy_map, PLACE_SMOOTH_BINS, mode="constant"), np.nan)


def _epoch_part(epoch, part, arena):
    """The epoch restricted to a fraction (start, end) of its joined time, e.g. (0, 0.5) = its first half."""
    t = epoch.ctx.pos_t
    lo, hi = np.asarray(part, dtype=float) * epoch.time_s
    keep = (t >= lo) & (t < hi)
    (cx, cy), r = arena
    ctx = sps.prepare_spatial_context(epoch.ctx.smoothed_x[keep], epoch.ctx.smoothed_y[keep], t[keep] - lo,
                                      PLACE_BIN_CM, x_range=(cx - r, cx + r), y_range=(cy - r, cy + r),
                                      position_smooth_window=None)
    spikes = epoch.spikes[(epoch.spikes >= lo) & (epoch.spikes < hi)] - lo
    return SimpleNamespace(ctx=ctx, spikes=spikes, object_xy=epoch.object_xy,
                           time_s=keep.sum() * epoch.time_s / len(t), hd=None if epoch.hd is None else epoch.hd[keep])


def _refresh_place_maps(units, ovd):
    """place_maps, place_r and empty_place_map of the tested rows recomputed with the current _place_map (results
    from before PLACE_MAP_VERSION); nothing else changes."""
    place_maps = list(units["place_maps"]) if "place_maps" in units else [None] * len(units)
    place_r = units["place_r"].to_numpy(dtype=float).copy()
    empty = [None] * len(units)
    for k, r in enumerate(units.itertuples()):
        if not r.tested:
            continue
        epochs = unit_epochs(ovd, r.identity, r.uid)
        positions = r.positions.split(",")
        place = [_place_map(epochs[p]) for p in positions]
        place_maps[k] = [m.astype(np.float32) for m in place]
        place_r[k] = ovs.ov_score_from_maps(place, [epochs[p].ctx.occupancy_map for p in positions], MIN_OCCUPANCY_S)
        e = epochs.get(EMPTY)
        empty[k] = _place_map(e).astype(np.float32) if e is not None and e.time_s > 0 else None
    return units.assign(place_maps=pd.Series(place_maps, index=units.index, dtype=object), place_r=place_r,
                        empty_place_map=pd.Series(empty, index=units.index, dtype=object))


def _ov_score(epochs, positions, arena_radius, n_shuffles, rng):
    """Strategy 1 for one unit: OV score, its shuffle threshold / p, the place-map correlation and the maps."""
    ov_contexts = [ovs.prepare_ov_position(epochs[p].ctx, *epochs[p].object_xy, bin_size=DIST_BIN_CM,
                                           angle_bin_rad=np.deg2rad(ANGLE_BIN_DEG), heading_deg=None,
                                           max_distance=2 * arena_radius) for p in positions]
    res = ovs.compute_ov_spatial_score([epochs[p].spikes for p in positions], ov_contexts, n_shuffles=n_shuffles,
                                       min_shift_s=MIN_SHIFT_S, percentile=PERCENTILE,
                                       smooth_sd_bins=OV_SMOOTH_BINS, min_occupancy_s=MIN_OCCUPANCY_S, rng=rng)
    null = res.shuffle.shuffled[np.isfinite(res.shuffle.shuffled)]
    place = [_place_map(epochs[p]) for p in positions]
    place_r = ovs.ov_score_from_maps(place, [epochs[p].ctx.occupancy_map for p in positions], MIN_OCCUPANCY_S)
    return {"ov_score": res.ov_score, "ov_threshold": res.shuffle.threshold,
            "p_ov": (1 + int(np.sum(null >= res.ov_score))) / (1 + len(null)) if len(null) else np.nan,
            "ov_cell_score": bool(res.shuffle.is_significant), "place_r": place_r,
            "ov_maps": [m.astype(np.float32) for m in res.rate_maps],
            "ov_occupancy": [c.occupancy_map.astype(np.float32) for c in ov_contexts],
            "place_maps": [m.astype(np.float32) for m in place]}


def _likelihoods(epochs, keys, xx, yy):
    """Paper and occupancy-corrected likelihood maps of the epochs `keys` (they don't depend on the prior)."""
    out = {}
    for k in keys:
        ctx = epochs[k].ctx
        out[k] = bfi.compute_likelihood_map(bfi.spike_positions(epochs[k].spikes, ctx), xx, yy,
                                            radius=SELECTOR_RADIUS_CM, floor=FLOOR,
                                            frame_xy=np.column_stack([ctx.smoothed_x, ctx.smoothed_y]),
                                            frame_dt=np.full(len(ctx.pos_t), np.median(np.diff(ctx.pos_t))))
    return out


def _posterior(likelihood, variant, xx, yy, object_xy, in_arena):
    rel = likelihood["relative_likelihood" if variant == "paper" else "relative_likelihood_corrected"]
    return bfi.compute_posterior_map(rel, bfi.compute_prior_map(xx, yy, *object_xy, lambda_scale=LAMBDA_SCALE)) \
        * in_arena


def _bayes(epochs, positions, arena_centre, arena_radius, n_shuffles, rng):
    """Strategy 2 for one unit: fields of every position and variant, the new-field and ROI tests, and the
    per-variant counts."""
    xx, yy = bfi.bayesian_field_grid(epochs[positions[0]].ctx, bin_size=FIELD_BIN_CM)
    in_arena = np.hypot(xx - arena_centre[0], yy - arena_centre[1]) <= arena_radius
    empty = epochs.get(EMPTY)
    empty_ok = empty is not None and empty.time_s >= MIN_EMPTY_S and len(empty.spikes) >= MIN_SPIKES
    lik = _likelihoods(epochs, [*positions, *([EMPTY] if empty_ok else [])], xx, yy)
    fields, summary = [], {}
    for variant in VARIANTS:
        n_fields = n_new = n_confirmed = 0
        for P in positions:
            obj_p = epochs[P].object_xy
            found = bfi.find_bayesian_fields(_posterior(lik[P], variant, xx, yy, obj_p, in_arena), xx, yy,
                                             n_candidates=N_CANDIDATES, min_separation=MIN_SEPARATION_CM)
            if empty_ok:
                empty_fields = bfi.find_bayesian_fields(_posterior(lik[EMPTY], variant, xx, yy, obj_p, in_arena), xx,
                                                        yy, n_candidates=N_CANDIDATES, min_separation=MIN_SEPARATION_CM)
                new = ct.match_new_fields(found, empty_fields, NEW_FIELD_CM)
            else:
                new = [None] * len(found)
            for f, is_new in zip(found, new):
                v = np.array([f.x, f.y]) - obj_p
                row = {"variant": variant, "position": P, "field_x": f.x, "field_y": f.y, "vector_x": v[0],
                       "vector_y": v[1], "distance_cm": float(np.hypot(*v)),
                       "bearing_deg": float(np.degrees(np.arctan2(v[1], v[0])) % 360), "posterior": f.posterior,
                       "new": is_new,
                       "rate_in_field": ct.compute_roi_firing_rate(epochs[P].spikes, epochs[P].ctx, f.x, f.y,
                                                                   ROI_RADIUS_CM)["rate_hz"],
                       "empty_rate": ct.compute_roi_firing_rate(empty.spikes, empty.ctx, f.x, f.y,
                                                                ROI_RADIUS_CM)["rate_hz"] if empty_ok else np.nan}
                tests = []
                if is_new is not False:
                    for Q in positions:
                        if Q == P:
                            continue
                        c = epochs[Q].object_xy + v
                        roi = ct.roi_shuffle_test(epochs[Q].spikes, epochs[Q].ctx, *c, radius=ROI_RADIUS_CM,
                                                  n_shuffles=n_shuffles, min_shift_s=MIN_SHIFT_S,
                                                  percentile=PERCENTILE, rng=rng)
                        testable = (np.hypot(*(c - arena_centre)) <= arena_radius and roi["time_s"] >= ROI_MIN_S
                                    and np.isfinite(roi["p"]))
                        row |= {f"roi_rate_{Q}": roi["rate_hz"], f"roi_threshold_{Q}": roi["threshold_hz"],
                                f"roi_p_{Q}": roi["p"] if testable else np.nan, f"roi_time_{Q}": roi["time_s"],
                                f"place_rate_{Q}": ct.compute_roi_firing_rate(epochs[Q].spikes, epochs[Q].ctx, f.x,
                                                                              f.y, ROI_RADIUS_CM)["rate_hz"]}
                        if testable:
                            tests.append(roi["p"] < ROI_ALPHA)
                row["n_tested_positions"] = len(tests)
                row["confirmed"] = bool(tests) and all(tests) and is_new is not False
                fields.append(row)
                n_fields += 1
                n_new += bool(is_new)
                n_confirmed += row["confirmed"]
        summary |= {f"n_fields_{variant}": n_fields, f"n_new_{variant}": n_new,
                    f"n_confirmed_{variant}": n_confirmed, f"ov_cell_bayes_{variant}": n_confirmed > 0}
    summary["new_field_tested"] = empty_ok
    return fields, summary


# ---------------------------------------------------------------------------------------------------------------
# per experiment, cached

def _settings(min_speed, labels, n_shuffles, seed):
    names = ["MIN_SPIKES", "MIN_EMPTY_S", "DIST_BIN_CM", "ANGLE_BIN_DEG", "OV_SMOOTH_BINS", "MIN_OCCUPANCY_S",
             "PLACE_BIN_CM", "PLACE_SMOOTH_BINS", "MIN_SHIFT_S", "PERCENTILE", "FIELD_BIN_CM", "SELECTOR_RADIUS_CM",
             "FLOOR", "LAMBDA_SCALE", "N_CANDIDATES", "MIN_SEPARATION_CM", "NEW_FIELD_CM", "ROI_RADIUS_CM",
             "ROI_MIN_S", "ROI_ALPHA", "DATA_VERSION"]
    return {"min_speed": None if min_speed is None else float(min_speed), "labels": tuple(map(str, labels or ())),
            "n_shuffles": int(n_shuffles), "seed": int(seed), **{n.lower(): float(globals()[n]) for n in names}}


def ov_analysis(experiment, identities=IDENTITIES, min_speed=None, labels=hd.LABELS, n_shuffles=N_SHUFFLES, seed=0,
                cache_dir=CACHE_DIR, db=None, verbose=True, data=None):
    """Both strategies for every unit of an experiment, per identity; cached in cache_dir/<experiment>__<hash>.pkl
    (saved after each identity). data = load_ov_data(...) (loaded / fetched if not given). Returns (units, fields):
    units = one row per identity x uid (IDs, spikes / time per epoch, tested, OV score columns, place_r, Bayesian
    counts and flags, maps for plot_ov_maps); fields = one row per Bayesian field (module doc)."""
    tag = hashlib.md5(repr(sorted(_settings(min_speed, labels, n_shuffles, seed).items())).encode()).hexdigest()[:8]
    path = Path(cache_dir) / f"{experiment}__{tag}.pkl"
    cache = pd.read_pickle(path) if path.exists() else {"units": pd.DataFrame(), "fields": pd.DataFrame(), "done": [],
                                                        "place_map_version": PLACE_MAP_VERSION}
    # room maps / place_r of older results (zero-filled smoothing, no empty-arena map): recomputed once from the data
    # cache, if it is here (seconds; the OV score and Bayesian results don't change)
    if (len(cache["units"]) and cache.get("place_map_version", 1) < PLACE_MAP_VERSION
            and (data is not None or _data_path(experiment, min_speed, labels, cache_dir).exists())):
        data = data if data is not None else load_ov_data(experiment, min_speed, labels, cache_dir, db, False,
                                                          head_direction=False)
        cache["units"] = _refresh_place_maps(cache["units"], data)
        cache["place_map_version"] = PLACE_MAP_VERSION
        pd.to_pickle(cache, path)
        if verbose:
            print(f"{experiment}: room maps, place_r and empty-arena maps recomputed in {path}")
    todo = [i for i in identities if i not in cache["done"]]
    if verbose:
        print(f"{experiment}: {len(identities) - len(todo)} of {len(identities)} identities analysed -> {path}")
    if todo:
        ovd = data if data is not None else load_ov_data(experiment, min_speed, labels, cache_dir, db, verbose,
                                                         head_direction=False)
        ids = ovd.units.set_index("uid")
        for identity in todo:
            t0 = time.time()
            units, fields = [], []
            positions_any = sorted({d["position"] for d in ovd.data.values() if d["identity"] == identity})
            for uid in sorted(ids.index):
                epochs = unit_epochs(ovd, identity, uid)
                positions = [p for p in POSITIONS if p in epochs]
                row = {"experiment": experiment, "identity": identity, "uid": int(uid), **ids.loc[uid].to_dict(),
                       "positions": ",".join(positions), "n_positions": len(positions),
                       **{f"spikes_{p}": len(epochs[p].spikes) if p in epochs else 0 for p in [*POSITIONS, EMPTY]},
                       **{f"time_{p}": epochs[p].time_s if p in epochs else 0.0 for p in [*POSITIONS, EMPTY]}}
                too_short = any(epochs[p].time_s <= 2 * MIN_SHIFT_S for p in positions)
                row["tested"] = len(positions) >= 2 and not too_short
                if row["tested"]:
                    rng = np.random.default_rng([seed, int(uid)])
                    empty = epochs.get(EMPTY)
                    row |= {"object_xy": [tuple(epochs[p].object_xy) for p in positions],
                            "arena_centre": tuple(ovd.arena_centre), "arena_radius": ovd.arena_radius,
                            "empty_place_map": _place_map(empty).astype(np.float32)
                            if empty is not None and empty.time_s > 0 else None,
                            **_ov_score(epochs, positions, ovd.arena_radius, n_shuffles, rng)}
                    f, s = _bayes(epochs, positions, ovd.arena_centre, ovd.arena_radius, n_shuffles, rng)
                    row |= s
                    fields += [{"experiment": experiment, "identity": identity, "uid": int(uid), **x} for x in f]
                units.append(row)
            cache = {"units": pd.concat([d for d in (cache["units"], pd.DataFrame(units)) if len(d)],
                                        ignore_index=True),
                     "fields": pd.concat([d for d in (cache["fields"], pd.DataFrame(fields)) if len(d)],
                                         ignore_index=True),
                     "done": cache["done"] + [identity], "arena": (ovd.arena_centre, ovd.arena_radius),
                     "place_map_version": cache.get("place_map_version", 1)}
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(cache, path)
            if verbose:
                tested = sum(u["tested"] for u in units)
                print(f"  {identity} (positions {', '.join(positions_any)}): {tested} of {len(units)} units tested, "
                      f"{(time.time() - t0) / 60:.1f} min, saved")
    return cache["units"], cache["fields"]


def ov_cells(experiments, follow_ratio=FOLLOW_RATIO, **kwargs):
    """ov_analysis for several experiments, concatenated, with add_follow_flags applied: (units, fields)."""
    experiments = [experiments] if isinstance(experiments, str) else list(experiments)
    out = [ov_analysis(exp, **kwargs) for exp in experiments]
    keep = lambda frames: [d for d in frames if len(d)] or [pd.DataFrame()]
    units = pd.concat(keep([u for u, _ in out]), ignore_index=True)
    fields = pd.concat(keep([f for _, f in out]), ignore_index=True)
    return add_follow_flags(units, fields, follow_ratio) if len(units) and len(fields) else (units, fields)


def add_follow_flags(units, fields, ratio=FOLLOW_RATIO):
    """Does each Bayesian field follow the object? (units, fields) with, per field, n_follow_tested (other positions
    compared) and follows_object (True / False / NA if none could be compared): in every other position Q with a
    testable ROI (roi_p_<Q> not NaN), objects at least 2 * ROI_RADIUS_CM apart (else the circle at object_Q + vector
    and the one at the old location overlap) and a sampled old location, the rate at object_Q + vector
    (roi_rate_<Q>) > ratio x the rate at the field's old room location (place_rate_<Q>). Per unit and variant:
    n_follow_<variant> (fields confirmed and following) and ov_cell_bayes_follow_<variant> (any). Works on cached
    results; nothing is recomputed."""
    objects = {}
    for r in units[units["tested"].eq(True)].itertuples():
        for p, xy in zip(r.positions.split(","), r.object_xy):
            objects[(r.experiment, r.identity, r.uid, p)] = np.asarray(xy, dtype=float)
    n_tested, follows = [], []
    for r in fields.to_dict("records"):
        key = (r["experiment"], r["identity"], r["uid"])
        obj_p = objects.get((*key, r["position"]))
        checks = []
        for q in POSITIONS:
            obj_q = objects.get((*key, q))
            if (q == r["position"] or obj_p is None or obj_q is None or pd.isna(r.get(f"roi_p_{q}", np.nan))
                    or pd.isna(r.get(f"place_rate_{q}", np.nan)) or np.hypot(*(obj_q - obj_p)) < 2 * ROI_RADIUS_CM):
                continue
            checks.append(r[f"roi_rate_{q}"] > ratio * r[f"place_rate_{q}"])
        n_tested.append(len(checks))
        follows.append(all(checks) if checks else None)
    fields = fields.assign(n_follow_tested=n_tested, follows_object=pd.array(follows, dtype="boolean"))
    good = fields[fields["confirmed"].eq(True) & fields["follows_object"].fillna(False).astype(bool)]
    counts = good.groupby(["experiment", "identity", "uid", "variant"]).size()
    keys = list(zip(units["experiment"], units["identity"], units["uid"]))
    units = units.copy()
    for v in VARIANTS:
        units[f"n_follow_{v}"] = [int(counts.get((*k, v), 0)) for k in keys]
        units[f"ov_cell_bayes_follow_{v}"] = units[f"n_follow_{v}"].gt(0) & units["tested"].eq(True)
    return units, fields


def ov_field_peaks(units):
    """units with the peak of each tested unit's object-centred map (from the stored OV maps, no recompute):
    peak_distance_cm / peak_bearing_deg (bin centres; bearing object -> animal, 0 = arena +x, counter-clockwise) and
    peak_rate_hz of the mean of its per-position maps, over the bins with >= MIN_OCCUPANCY_S in every position (the
    bins the OV score compares), and peak_distance_cm_<p> / peak_bearing_deg_<p> of each position's own map over the
    same bins (similar across positions for an OV cell). Distances are from the object's registered centre."""
    out = units.copy()
    cols = ["peak_distance_cm", "peak_bearing_deg", "peak_rate_hz",
            *[f"peak_{v}_{p}" for p in POSITIONS for v in ("distance_cm", "bearing_deg")]]
    values = {c: np.full(len(out), np.nan) for c in cols}
    for i, r in enumerate(out.itertuples()):
        maps = getattr(r, "ov_maps", None)
        if not getattr(r, "tested", False) or not isinstance(maps, list):
            continue
        maps, occ = np.stack(maps).astype(float), np.stack(r.ov_occupancy)
        ok = (occ >= MIN_OCCUPANCY_S).all(axis=0)
        if not ok.any():
            continue
        n_angle = maps.shape[2]

        def peak(m):
            d, a = np.unravel_index(np.argmax(np.where(ok, m, -np.inf)), m.shape)
            return (d + 0.5) * DIST_BIN_CM, (a + 0.5) * 360 / n_angle, m[d, a]

        values["peak_distance_cm"][i], values["peak_bearing_deg"][i], values["peak_rate_hz"][i] = \
            peak(maps.mean(axis=0))
        for p, m in zip(r.positions.split(","), maps):
            values[f"peak_distance_cm_{p}"][i], values[f"peak_bearing_deg_{p}"][i], _ = peak(m)
    return out.assign(**values)


def bearing_curves(units, max_distance_cm=None, min_distance_cm=None):
    """Firing rate vs allocentric bearing (object -> animal, 0 = arena +x, counter-clockwise) of each tested unit,
    from its stored OV maps (no recompute): per position, the rates of the distance bins between min_distance_cm
    and max_distance_cm (default all; e.g. min 10 cm leaves out the head at / in the shelter, where the bearing
    is barely defined) weighted by the time in each, bearing bins with < MIN_OCCUPANCY_S left empty; then the mean
    over positions. Returns units with bearing_curve (Hz per ANGLE_BIN_DEG bin, centred on -180 + half a bin ..
    180), preferred_bearing_deg (the curve's peak, -180..180) and bearing_modulation ((max - min) / mean of the
    curve). The maps are smoothed (OV_SMOOTH_BINS), so the curves are too."""
    curves, preferred, modulation = [], [], []
    for r in units.itertuples():
        maps = getattr(r, "ov_maps", None)
        if not getattr(r, "tested", False) or not isinstance(maps, list):
            curves.append(None)
            preferred.append(np.nan)
            modulation.append(np.nan)
            continue
        maps, occ = np.stack(maps).astype(float), np.stack(r.ov_occupancy).astype(float)
        n_dist, n_angle = maps.shape[1:]
        lower, upper = np.arange(n_dist) * DIST_BIN_CM, (np.arange(n_dist) + 1) * DIST_BIN_CM
        keep = (lower >= (min_distance_cm or 0)) & (upper <= (max_distance_cm or np.inf))
        maps, occ = maps[:, keep], occ[:, keep]
        time = occ.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            per_position = np.where(time >= MIN_OCCUPANCY_S, (maps * occ).sum(axis=1) / time, np.nan)
        n_sampled = np.isfinite(per_position).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):   # mean over the positions where the bin was sampled
            mean = np.where(n_sampled > 0, np.nansum(per_position, axis=0) / n_sampled, np.nan)
        curve = np.roll(mean, -n_angle // 2)   # bins from -180 to 180
        ok = np.isfinite(curve).any()
        curves.append(curve)
        preferred.append(-180 + (np.nanargmax(curve) + 0.5) * 360 / n_angle if ok else np.nan)
        modulation.append((np.nanmax(curve) - np.nanmin(curve)) / np.nanmean(curve) if ok else np.nan)
    return units.assign(bearing_curve=curves, preferred_bearing_deg=preferred, bearing_modulation=modulation)


def plot_bearing_ranked(units, criterion="ov_cell_score", max_distance_cm=None, min_distance_cm=None,
                        normalise="minmax"):
    """Units passing `criterion` (a column of units, e.g. "ov_cell_score" or "ov_cell_bayes_follow_corrected"), one
    row each, ranked by preferred bearing; x = allocentric bearing of the animal from the object (-180..180, 0 =
    arena +x, counter-clockwise); colour = firing rate per unit, normalise "minmax" ((rate - min) / (max - min): the
    tuning shape, however weak) or "peak" (rate / max: also shows how deep the tuning is); empty = unsampled
    (bearing_curves, with the distance limits). One panel per identity; units from different experiments are pooled
    (a unit appears once per experiment)."""
    units = bearing_curves(units, max_distance_cm, min_distance_cm)
    chosen = units[units["tested"].eq(True) & units[criterion].eq(True) & units["bearing_curve"].notna()]
    identities = [i for i in IDENTITIES if i in set(units["identity"])]
    fig, axes = plt.subplots(1, len(identities), figsize=(4.6 * len(identities), 5.2), squeeze=False)
    for ax, identity in zip(axes[0], identities):
        mine = chosen[chosen["identity"] == identity].sort_values("preferred_bearing_deg")
        ax.set_title(f"{identity}: {len(mine)} units ({criterion})", fontsize=9)
        ax.set_xlabel("bearing of the animal from the object (°)")
        if not len(mine):
            ax.text(0.5, 0.5, "no units", ha="center", va="center", color=FG, transform=ax.transAxes)
            continue
        rows = np.stack(mine["bearing_curve"].to_numpy())
        top, bottom = np.nanmax(rows, axis=1, keepdims=True), np.nanmin(rows, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            rows = (rows - bottom) / (top - bottom) if normalise == "minmax" else rows / top
        im = ax.imshow(rows, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest",
                       extent=(-180, 180, len(mine) + 0.5, 0.5))
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_ylabel("unit rank (by preferred bearing)")
        label = "rate, min–max per unit" if normalise == "minmax" else "rate / unit peak"
        fig.colorbar(im, ax=ax, fraction=0.04).set_label(label, fontsize=8)
    lo = f"{min_distance_cm:g}" if min_distance_cm else "0"
    distance = "all distances" if not (min_distance_cm or max_distance_cm) else \
        f"distance {lo}–{max_distance_cm:g} cm" if max_distance_cm else f"distance ≥ {lo} cm"
    fig.suptitle(f"Firing vs bearing from the object (allocentric, 0 = arena +x, CCW; {distance}; mean over "
                 f"positions)", fontsize=9)
    fig.tight_layout()
    return fig


def _mean_ov_map(r, min_distance_cm=None, max_distance_cm=None):
    """(mean of a unit's per-position OV maps over the positions where each bin had >= MIN_OCCUPANCY_S, as
    bearing_curves; the time in those positions). NaN outside the distance limits and where no position sampled the
    bin. (None, None) if the unit has no maps."""
    maps = getattr(r, "ov_maps", None)
    if not getattr(r, "tested", False) or not isinstance(maps, list):
        return None, None
    maps, occ = np.stack(maps).astype(float), np.stack(r.ov_occupancy).astype(float)
    lower = np.arange(maps.shape[1]) * DIST_BIN_CM
    keep = (lower >= (min_distance_cm or 0)) & (lower + DIST_BIN_CM <= (max_distance_cm or np.inf))
    sampled = (occ >= MIN_OCCUPANCY_S) & keep[None, :, None]
    n = sampled.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.where(sampled, maps, 0).sum(axis=0) / n, np.nan)
    return mean, np.where(sampled, occ, 0).sum(axis=0)


def _scaled(x, normalise):
    """x / its max ("peak"), (x - min) / (max - min) ("minmax"), (x - mean) / sd ("z") or x (None), ignoring NaN."""
    if normalise is None:
        return x
    with np.errstate(invalid="ignore", divide="ignore"):
        if normalise == "z":
            return (x - np.nanmean(x)) / np.nanstd(x)
        top, bottom = np.nanmax(x), np.nanmin(x)
        return (x - bottom) / (top - bottom) if normalise == "minmax" else x / top


def ov_tuning_sharpness(units, min_distance_cm=None, max_distance_cm=None):
    """How sharply each tested unit is tuned in the object-centred frame, from its stored OV maps (no recompute),
    over the distance bins between min_distance_cm and max_distance_cm: polar_info = spatial information (bits /
    spike, Skaggs) of the mean of its per-position maps (each bin over the positions that sampled it for
    >= MIN_OCCUPANCY_S, weighted by the time there; high = firing confined to a few distance x bearing bins); bearing_mvl = mean
    vector length of its bearing curve (0 = flat, 1 = one bearing; unsampled bearings count as 0). Also adds
    bearing_curves' columns (bearing_curve, preferred_bearing_deg, bearing_modulation) with the same limits. The maps
    are smoothed (OV_SMOOTH_BINS), which lowers both a little."""
    out = bearing_curves(units, max_distance_cm, min_distance_cm)
    info = np.full(len(out), np.nan)
    for i, r in enumerate(out.itertuples()):
        mean, occ = _mean_ov_map(r, min_distance_cm, max_distance_cm)
        ok = np.isfinite(mean) if mean is not None else None
        if ok is None or not ok.any():
            continue
        p = occ[ok] / occ[ok].sum()
        mean_rate = np.sum(p * mean[ok])
        if mean_rate > 0:
            ratio = mean[ok] / mean_rate
            with np.errstate(divide="ignore", invalid="ignore"):
                info[i] = np.nansum(p * ratio * np.log2(ratio))   # 0 log 0 = 0
    mvl = np.full(len(out), np.nan)
    for i, c in enumerate(out["bearing_curve"]):
        if c is not None and np.isfinite(c).any():
            mvl[i] = hd._mean_vector(c, np.deg2rad(-180 + (np.arange(len(c)) + 0.5) * 360 / len(c)))[0]
    return out.assign(polar_info=info, bearing_mvl=mvl)


def select_ov_cells(units, criterion="ov_cell_score", rank_by="polar_info", top=None, min_value=None,
                    min_distance_cm=None, max_distance_cm=None):
    """The units to pool in plot_ov_population, ranked: tested, passing `criterion` (a column of units, e.g.
    "ov_cell_score", "ov_cell_not_place", "ov_cell_novel", "ov_cell_bayes_follow_corrected"; a boolean Series on
    units' index; or None = every tested unit), with rank_by >= min_value, then the `top` highest by rank_by per
    identity (None = all; experiments pooled). rank_by = a column of units (e.g. "ov_score", "z_ov") or one that
    ov_tuning_sharpness adds ("polar_info", "bearing_mvl", "bearing_modulation"), computed over the distance limits.
    Returns those rows with the sharpness columns."""
    units = ov_tuning_sharpness(units, min_distance_cm, max_distance_cm)
    keep = units["tested"].eq(True) & units[rank_by].notna()
    if criterion is not None:
        flag = units[criterion] if isinstance(criterion, str) else pd.Series(criterion, index=units.index)
        keep &= flag.astype("boolean").fillna(False).astype(bool)
    if min_value is not None:
        keep &= units[rank_by] >= min_value
    chosen = units[keep].sort_values(rank_by, ascending=False)
    return chosen if top is None else chosen.groupby("identity", sort=False).head(top)


def plot_ov_population(units, criterion="ov_cell_score", rank_by="polar_info", top=20, min_value=None,
                       min_distance_cm=10, max_distance_cm=None, normalise="peak", fg=FG):
    """Average object-centred tuning of the best-tuned units, per identity (select_ov_cells picks them, with the
    same arguments). Top: distance x bearing map (radius = distance of the animal from the object centre; bearing
    object -> animal, 0 = arena +x, counter-clockwise): the mean over units of each unit's mean map over positions
    (each bin over the positions that sampled it for >= MIN_OCCUPANCY_S), each unit scaled by normalise ("peak": rate / its max,
    "minmax", "z": (rate - its mean) / its sd over its bins, for contrast; or None: Hz); blank where fewer than half
    of the units were sampled or closer than min_distance_cm.
    Bottom: their bearing curves (thin, same scaling; with "z" the faint ring = each unit's mean) and the mean
    (thick). Units are not rotated onto each other:
    fields shared across units show as a hot spot, fields at different bearings as a ring. Units picked for sharp
    tuning give a sharp average by construction; what it shows is where around the object the fields sit.
    fg = colour of the axes, labels, titles and mean curve: FG (white) for a black background, e.g. "black" for a
    white one (the figure background stays transparent)."""
    chosen = select_ov_cells(units, criterion, rank_by, top, min_value, min_distance_cm, max_distance_cm)
    identities = [i for i in IDENTITIES if i in set(units["identity"])]
    fig, axes = plt.subplots(2, len(identities), figsize=(4.6 * len(identities), 9.0), squeeze=False,
                             subplot_kw={"projection": "polar"})
    label = {"peak": "rate / unit peak", "minmax": "rate, min–max per unit", "z": "rate z-score per unit",
             None: "rate (Hz)"}[normalise]
    for k, identity in enumerate(identities):
        mine = chosen[chosen["identity"] == identity]
        maps = [_mean_ov_map(r, min_distance_cm, max_distance_cm)[0] for r in mine.itertuples()]
        maps = [_scaled(m, normalise) for m in maps if m is not None and np.isfinite(m).any()]
        what = "every tested unit" if criterion is None else criterion if isinstance(criterion, str) else "selection"
        axes[0, k].set_title(f"{identity}: {len(maps)} units, {what}\n"
                             f"{'all' if top is None else f'top {top}'} by {rank_by}", fontsize=9)
        axes[1, k].set_title("bearing curves and their mean", fontsize=9)
        if not maps:
            for ax in axes[:, k]:
                ax.text(0.5, 0.5, "no units", ha="center", va="center", color=fg, transform=ax.transAxes)
                ax.set_axis_off()
            continue
        maps = np.stack(maps)
        n_sampled = np.isfinite(maps).sum(axis=0)
        mean = np.where(n_sampled >= len(maps) / 2, np.nansum(maps, axis=0) / np.maximum(n_sampled, 1), np.nan)
        n_d, n_a = mean.shape
        ax = axes[0, k]
        mesh = ax.pcolormesh(np.linspace(0, 2 * np.pi, n_a + 1), np.arange(n_d + 1) * DIST_BIN_CM, mean,
                             cmap=POPULATION_CMAP, shading="flat", antialiased=False)   # no seams between bins
        ax.set_ylim(0, (np.flatnonzero(np.isfinite(mean).any(axis=1)).max() + 1) * DIST_BIN_CM)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))   # distance rings (cm)
        ax.set_rlabel_position(67.5)
        cb = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.1)
        cb.set_label(f"mean {label}", fontsize=8, color=fg)
        cb.ax.tick_params(colors=fg)
        cb.outline.set_edgecolor(fg)
        ax = axes[1, k]
        curves = np.stack([_scaled(np.asarray(c, dtype=float), normalise) for c in mine["bearing_curve"]])
        theta = np.deg2rad(-180 + (np.arange(curves.shape[1]) + 0.5) * 360 / curves.shape[1])
        closed = lambda c: np.r_[c, c[:1]]
        for c in curves:
            ax.plot(closed(theta), closed(c), color=SUMMARY_COLOURS[0], lw=0.8, alpha=0.35)
        ax.plot(closed(theta), closed(np.nanmean(curves, axis=0)), color=fg, lw=2)
        if normalise == "z":
            ax.plot(closed(theta), np.zeros(len(theta) + 1), color=fg, lw=0.8, ls="--", alpha=0.6)   # unit mean
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        for ax in axes[:, k]:
            ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
            ax.set_xticklabels(["0", "90", "180", "270"], fontsize=7)
            ax.tick_params(axis="y", labelsize=6)
    for ax in axes.flat:
        ax.title.set_color(fg)
        ax.tick_params(colors=fg)
        ax.spines["polar"].set_color(fg)
    lo = f"{min_distance_cm:g}" if min_distance_cm else "0"
    distance = "all distances" if not (min_distance_cm or max_distance_cm) else \
        f"distance {lo}–{max_distance_cm:g} cm" if max_distance_cm else f"distance ≥ {lo} cm"
    fig.suptitle(f"Mean object-centred tuning ({distance}; {label})\nbearing of the animal from the object, "
                 f"0 = arena +x, CCW; radius = distance", fontsize=9, color=fg)
    fig.tight_layout()
    return fig


def _filled(m, fill_cm, bin_cm=PLACE_BIN_CM):
    """m (a room map over bin_cm bins) with its never-visited bins (NaN) set to the Gaussian-weighted mean
    (sd fill_cm) of the visited bins around them, for display; visited bins are unchanged, and bins with too few
    visited bins nearby stay NaN."""
    visited = np.isfinite(m)
    sd = fill_cm / bin_cm
    weight = gaussian_filter(visited.astype(float), sd, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        around = gaussian_filter(np.where(visited, m, 0.0), sd, mode="constant") / weight
    return np.where(visited, m, np.where(weight > 0.2, around, np.nan))


def object_centred_map(ovd, identity, uid, radius_cm=60.0, bin_cm=1.0, smooth_cm=5.0,
                       min_occupancy_s=MIN_OCCUPANCY_S, min_spikes=MIN_SPIKES):
    """Cartesian object-centred rate map (Hz) of one unit for one identity, from the data cache (ovd =
    load_ov_data(...)): the animal's position minus the object's (room axes: +x right, +y up; the object at 0, 0) in
    every position where the unit has >= min_spikes (unit_epochs; each instance aligned on its own object), spike
    counts and time summed over those positions, each smoothed (Gaussian, sd smooth_cm) and divided. Square grid of
    bin_cm bins over +-radius_cm; NaN where the smoothed time is below min_occupancy_s per PLACE_BIN_CM x PLACE_BIN_CM
    cm. Returns (map [y, x], bin centres), or (None, centres) if the unit has no such position."""
    edges = np.arange(-radius_cm, radius_cm + bin_cm / 2, bin_cm)
    centres = (edges[:-1] + edges[1:]) / 2
    epochs = {p: e for p, e in unit_epochs(ovd, identity, uid, min_spikes).items() if p != EMPTY}
    if not epochs:
        return None, centres
    return _rate_map(epochs.values(), edges, edges, smooth_cm, min_occupancy_s, origin=True), centres


def _rate_map(epochs, x_edges, y_edges, smooth_cm, min_occupancy_s, origin=False, prior_s=0.0):
    """Rate map (Hz, [y, x]) of epochs pooled: spike counts and time per bin summed over them, each smoothed
    (Gaussian, sd smooth_cm) and divided; NaN where the smoothed time < min_occupancy_s per PLACE_BIN_CM x
    PLACE_BIN_CM cm. origin=True: positions relative to each epoch's object_xy. prior_s > 0: prior_s (per PLACE_BIN_CM
    x PLACE_BIN_CM cm) of pseudo-time at the mean rate is added to every bin, which pulls barely visited bins
    towards the mean rate (no spurious peaks from a few spikes in little time) and leaves well-sampled bins as
    they are."""
    bin_cm = x_edges[1] - x_edges[0]
    counts = np.zeros((len(y_edges) - 1, len(x_edges) - 1))
    time_s = np.zeros_like(counts)
    for e in epochs:
        ctx = e.ctx
        x0, y0 = e.object_xy if origin else (0.0, 0.0)
        x, y = ctx.smoothed_x - x0, ctx.smoothed_y - y0
        time_s += np.histogram2d(y, x, [y_edges, x_edges])[0] * (e.time_s / len(ctx.pos_t))
        i = sps.match_spikes_to_position(e.spikes, ctx.pos_t)
        counts += np.histogram2d(y[i], x[i], [y_edges, x_edges])[0]
    sd, per_bin = smooth_cm / bin_cm, (bin_cm / PLACE_BIN_CM) ** 2
    smoothed_time = gaussian_filter(time_s, sd, mode="constant")
    prior = prior_s * per_bin
    mean_rate = counts.sum() / time_s.sum() if time_s.sum() > 0 else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = (gaussian_filter(counts, sd, mode="constant") + mean_rate * prior) / (smoothed_time + prior)
    return np.where(smoothed_time >= min_occupancy_s * per_bin, rate, np.nan)


def _overlay_layer(m, inside, baseline, floor, fill_cm, bin_cm):
    """One unit's map for an overlay: scaled from its baseline ("median" within `inside`, or 0 Hz) to its peak there,
    unsampled bins filled (fill_cm), then (m - floor) / (1 - floor) clipped to 0..1; NaN outside `inside`."""
    low = np.nanmedian(m[inside]) if baseline == "median" else 0.0
    m = (np.where(inside, m, np.nan) - low) / (np.nanmax(m[inside]) - low)
    m = m if fill_cm is None else np.where(inside, _filled(m, fill_cm, bin_cm), np.nan)
    return np.clip((m - floor) / (1 - floor), 0, 1)


def _overlay_image(layers, rgb, inside):
    """RGBA image of stacked overlay layers: each bin in the colour of the unit with the highest value there,
    opacity = that value; grey where no unit has data, transparent outside `inside`."""
    sampled = np.isfinite(layers).any(axis=0)
    value = np.where(np.isfinite(layers), layers, -1)
    image = np.dstack([rgb[value.argmax(axis=0)], np.clip(value.max(axis=0), 0, 1)])
    image[~sampled] = (0.5, 0.5, 0.5, 0.35)
    image[~inside] = 0
    return image


def _overlay_legend(fig, ovd, uids, rgb, fg, extra=None, ncol=None):
    shank = dict(zip(ovd.units["uid"], ovd.units["electrode_group"])) if "electrode_group" in ovd.units else {}
    labels = [f"uid {u}" + (f" ({shank[u]}" + (f", {extra[u]}" if extra else "") + ")" if u in shank else "")
              for u in uids]
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in rgb], labels, loc="lower center",
               ncol=ncol or len(uids), frameon=False, fontsize=9, labelcolor=fg)


def _scale_bar(ax, x_right, y, scale_cm, fg):
    ax.plot([x_right - scale_cm, x_right], [y, y], color=fg, lw=2, solid_capstyle="butt")
    ax.text(x_right - scale_cm / 2, y - 2, f"{scale_cm:g} cm", ha="center", va="top", fontsize=8, color=fg)


def _unit_rgb(uids, colours):
    uids = list(dict.fromkeys(uids))   # a repeated uid once
    if len(uids) > len(colours):
        raise ValueError(f"{len(uids)} units but {len(colours)} colours: pass more colours or fewer units")
    return uids, np.array([to_rgb(c) for c in colours[:len(uids)]])


def condition_rate_map(ovd, condition, uid, bin_cm=2.0, smooth_cm=6.0, min_occupancy_s=MIN_OCCUPANCY_S, prior_s=0.0):
    """Room rate map (Hz, [y, x]) of one unit in one condition ("Shelter 1", "Object 2", ... or "empty"), from the
    data cache (ovd = load_ov_data(...)): its moving frames in every instance of that condition within its recorded
    time (instances aligned on their mean object location, a shift of a few cm), as _rate_map over the arena square
    in bin_cm bins. Returns (map, x centres, y centres, n spikes, object_xy), or None if the unit was not recorded
    there. No minimum spike count: check n spikes."""
    keys = [k for k, d in ovd.data.items()
            if (d["position"] == EMPTY if condition == EMPTY else d["landmark"] == condition)]
    if not keys:
        raise ValueError(f"no periods of {condition!r}; conditions: "
                         f"{sorted({d['landmark'] for d in ovd.data.values()})}")
    (cx, cy), rad = ovd.arena_centre, ovd.arena_radius
    e = _unit_epoch(ovd.data, keys, uid, ((cx, cy), rad))
    if e is None:
        return None
    n = int(np.ceil(2 * rad / bin_cm))
    x_edges, y_edges = cx - rad + np.arange(n + 1) * bin_cm, cy - rad + np.arange(n + 1) * bin_cm
    m = _rate_map([e], x_edges, y_edges, smooth_cm, min_occupancy_s, prior_s=prior_s)
    return m, (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2, len(e.spikes), e.object_xy


def plot_condition_overlay(ovd, uids, condition="Shelter 1", bin_cm=1.0, smooth_cm=6.0, min_occupancy_s=0.05,
                           prior_s=0.5, floor=0.5, baseline="median", fill_cm=5.0, colours=UNIT_COLOURS,
                           show_landmark=True, scale_cm=20, fg=FG):
    """Chosen units' room rate maps in one condition, overlaid in the arena, for one experiment (ovd =
    load_ov_data(...)): condition_rate_map per unit (bins with smoothed time < min_occupancy_s per 5 x 5 cm left
    out; a condition lasts ~15-50 min, and the OV analysis' MIN_OCCUPANCY_S = 0.5 s would leave most of the arena
    out, so instead prior_s of pseudo-time at the unit's mean rate is added to every bin: barely visited bins are
    pulled towards the mean instead of giving spurious peaks next to unvisited patches; 0 = off),
    scaled from its baseline in the arena ("median": its median rate, so a unit firing everywhere shows only what
    rises above that; None: 0 Hz) to its peak, unsampled bins filled (fill_cm), not drawn below `floor` of the way
    from baseline to peak; each bin in the colour of the unit highest there (fixed by its place in `uids`), opacity =
    its value; grey = no unit has data. The legend gives each
    unit's spikes in the condition (the OV analysis needs >= MIN_SPIKES: fewer = a noisy map). show_landmark: x at
    the landmark. fg = colour of the wall, landmark, scale bar, legend and title (FG = white for a black background,
    e.g. "black" for a white one)."""
    uids, rgb = _unit_rgb(uids, colours)
    layers, n_spikes, missing, landmark, grid = [], {}, [], None, None
    for uid in uids:
        out = condition_rate_map(ovd, condition, uid, bin_cm, smooth_cm, min_occupancy_s, prior_s)
        if out is None or not np.isfinite(out[0]).any():
            missing.append(uid)
            layers.append(None)
            continue
        m, xc, yc, n_spikes[uid], landmark = out
        grid = (xc, yc)
        xx, yy = np.meshgrid(xc, yc)
        inside = np.hypot(xx - ovd.arena_centre[0], yy - ovd.arena_centre[1]) <= ovd.arena_radius
        layers.append(_overlay_layer(m, inside, baseline, floor, fill_cm, bin_cm))
    if grid is None:
        raise ValueError(f"none of {uids} was recorded in {condition}")
    layers = np.stack([np.full(inside.shape, np.nan) if l is None else l for l in layers])
    (cx, cy), rad = ovd.arena_centre, ovd.arena_radius
    fig, ax = plt.subplots(figsize=(5.4, 6.0))
    half = bin_cm / 2
    ax.imshow(_overlay_image(layers, rgb, inside), origin="lower", interpolation="nearest",
              extent=(grid[0][0] - half, grid[0][-1] + half, grid[1][0] - half, grid[1][-1] + half))
    ax.add_patch(plt.Circle((cx, cy), rad, fill=False, color=fg, lw=1, zorder=3))
    if show_landmark and landmark is not None and np.isfinite(landmark).all():
        ax.plot(*landmark, marker="x", color=fg, ms=9, mew=2, zorder=4)
    _scale_bar(ax, cx + rad, cy - rad - 6, scale_cm, fg)
    ax.set_xlim(cx - rad - 3, cx + rad + 3)
    ax.set_ylim(cy - rad - 14, cy + rad + 3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"{getattr(ovd, 'experiment', '')} · {condition}"
                 + (f"\n(not recorded: {', '.join(map(str, missing))})" if missing else ""), fontsize=10, color=fg)
    _overlay_legend(fig, ovd, uids, rgb, fg, {u: f"{n_spikes[u]} spikes" for u in n_spikes} | {u: "—" for u in missing},
                    ncol=1)
    fig.tight_layout(rect=(0, 0.04 * len(uids), 1, 1))
    return fig


def plot_ov_overlay(ovd, uids, identities=IDENTITIES, radius_cm=60.0, bin_cm=1.0, smooth_cm=5.0, floor=0.5,
                    baseline="median", fill_cm=5.0, colours=UNIT_COLOURS, scale_cm=20, fg=FG):
    """Chosen units' object-centred fields overlaid, one panel per identity (Shelter-centred, Object-centred), for
    one experiment (ovd = load_ov_data(...)). Each unit's object_centred_map (positions pooled, each aligned on its
    own object; room axes, the object = x at the centre) is scaled from its baseline within radius_cm ("median": its
    median rate there, so a unit firing everywhere shows only what rises above that; None: 0 Hz) to its peak there,
    its unsampled bins filled from their neighbours (fill_cm; None = not filled), then (map - floor) / (1 - floor):
    below `floor` of the way from baseline to peak it is not drawn. Each bin shows the unit with the highest value
    there, in that unit's colour (fixed by its place in `uids`), its opacity = that value; grey = no unit sampled.
    A unit not recorded with >= MIN_SPIKES in
    any position of an identity is left out of that panel (named in its title). The circle is radius_cm around the
    object (not a wall: the walls were 55-145 cm from the objects, depending on the position); bar = scale_cm.
    fg = colour of the circle, object, scale bar, legend and titles: FG (white) for a black background, e.g. "black"
    for a white one (the figure background stays transparent)."""
    uids, rgb = _unit_rgb(uids, colours)
    fig, axes = plt.subplots(1, len(identities), figsize=(4.6 * len(identities), 5.2), squeeze=False)
    for ax, identity in zip(axes[0], identities):
        layers, missing = [], []
        for uid in uids:
            m, centres = object_centred_map(ovd, identity, uid, radius_cm, bin_cm, smooth_cm)
            xx, yy = np.meshgrid(centres, centres)
            inside = np.hypot(xx, yy) <= radius_cm
            if m is None or not np.isfinite(m[inside]).any():
                missing.append(uid)
                layers.append(np.full(xx.shape, np.nan))
                continue
            layers.append(_overlay_layer(m, inside, baseline, floor, fill_cm, bin_cm))
        ax.imshow(_overlay_image(np.stack(layers), rgb, inside), origin="lower",
                  extent=(-radius_cm, radius_cm, -radius_cm, radius_cm), interpolation="nearest")
        ax.add_patch(plt.Circle((0, 0), radius_cm, fill=False, color=fg, lw=0.8, zorder=3))
        ax.plot(0, 0, marker="x", color=fg, ms=8, mew=1.8, zorder=4)
        _scale_bar(ax, radius_cm, -radius_cm - 6, scale_cm, fg)
        ax.set_xlim(-radius_cm - 2, radius_cm + 2)
        ax.set_ylim(-radius_cm - 14, radius_cm + 2)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"{identity}-centred" + (f"\n(not recorded: {', '.join(map(str, missing))})" if missing else ""),
                     fontsize=10, color=fg)
    _overlay_legend(fig, ovd, uids, rgb, fg)
    fig.suptitle(getattr(ovd, "experiment", ""), fontsize=9, color=fg)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return fig


def ov_score_novelty(units, ovd, criterion="ov_cell_score", ratio=FOLLOW_RATIO, n_shuffles=N_SHUFFLES, seed=0):
    """Field novelty for the map-defined OV fields of ovd.experiment's units passing `criterion`: the OV field =
    peak of the unit's object-centred map (ov_field_peaks), placed in the room at object_P + vector for each position
    P. In the empty arena, the ROI_RADIUS_CM circle at that spot is tested against circular shifts of the empty-arena
    spike train (roi_shuffle_test): a field already there without the object = p_empty < ROI_ALPHA. Novel in P = no
    empty-arena field there and the rate with the object > ratio x the empty-arena rate; NA if the spot is outside the
    arena or had < ROI_MIN_S in the empty arena. Needs the empty-arena spikes: ovd = load_ov_data(experiment, ...).
    Returns (per_position, per_unit): one row per unit x position (field_x / field_y, rate_object, rate_empty,
    p_empty, time_empty, novel) and one per unit (novel_all = novel in every testable position, novel_any,
    n_novel_tested)."""
    units = ov_field_peaks(units[units["experiment"] == ovd.experiment])
    chosen = units[units["tested"].eq(True) & units[criterion].eq(True) & units["peak_distance_cm"].notna()]
    rows = []
    for r in chosen.itertuples():
        epochs = unit_epochs(ovd, r.identity, r.uid)
        empty = epochs.get(EMPTY)
        theta = np.deg2rad(r.peak_bearing_deg)
        vector = r.peak_distance_cm * np.array([np.cos(theta), np.sin(theta)])
        rng = np.random.default_rng([seed, int(r.uid)])
        for p in r.positions.split(","):
            if p not in epochs:
                continue
            spot = epochs[p].object_xy + vector
            base = {"experiment": r.experiment, "identity": r.identity, "uid": r.uid, "position": p,
                    "peak_distance_cm": r.peak_distance_cm, "peak_bearing_deg": r.peak_bearing_deg,
                    "field_x": spot[0], "field_y": spot[1],
                    "rate_object": ct.compute_roi_firing_rate(epochs[p].spikes, epochs[p].ctx, *spot,
                                                              ROI_RADIUS_CM)["rate_hz"]}
            inside = np.hypot(*(spot - ovd.arena_centre)) <= ovd.arena_radius
            if empty is None or not inside or empty.time_s <= 2 * MIN_SHIFT_S:
                rows.append({**base, "rate_empty": np.nan, "p_empty": np.nan, "time_empty": 0.0, "novel": pd.NA})
                continue
            test = ct.roi_shuffle_test(empty.spikes, empty.ctx, *spot, radius=ROI_RADIUS_CM, n_shuffles=n_shuffles,
                                       min_shift_s=MIN_SHIFT_S, percentile=PERCENTILE, rng=rng)
            testable = test["time_s"] >= ROI_MIN_S and np.isfinite(test["p"])
            novel = (test["p"] >= ROI_ALPHA and base["rate_object"] > ratio * test["rate_hz"]) if testable else pd.NA
            rows.append({**base, "rate_empty": test["rate_hz"], "p_empty": test["p"], "time_empty": test["time_s"],
                         "novel": novel})
    per_position = pd.DataFrame(rows)
    if not len(per_position):
        return per_position, pd.DataFrame()
    per_position["novel"] = per_position["novel"].astype("boolean")
    g = per_position.groupby(["experiment", "identity", "uid"])["novel"]
    per_unit = pd.DataFrame({"n_novel_tested": g.count(),
                             "novel_all": g.apply(lambda s: bool(s.dropna().all()) if s.notna().any() else pd.NA),
                             "novel_any": g.apply(lambda s: bool(s.dropna().any()) if s.notna().any() else pd.NA)})
    per_unit[["novel_all", "novel_any"]] = per_unit[["novel_all", "novel_any"]].astype("boolean")
    return per_position, per_unit.reset_index()


def add_ov_score_novelty(units, experiments, min_speed=None, labels=hd.LABELS, cache_dir=CACHE_DIR, db=None,
                         **kwargs):
    """ov_score_novelty for every experiment (one data cache loaded at a time; load_ov_data fetches it if it isn't
    cached), merged into units: n_novel_tested, novel_all, novel_any (NA for units not checked) and ov_cell_novel
    (OV-score cell with a novel field in every testable position). Returns (units, per_position)."""
    experiments = [experiments] if isinstance(experiments, str) else list(experiments)
    per_position, per_unit = [], []
    for exp in experiments:
        ovd = load_ov_data(exp, min_speed, labels, cache_dir, db, verbose=False, head_direction=False)
        a, b = ov_score_novelty(units, ovd, **kwargs)
        per_position.append(a)
        per_unit.append(b)
        del ovd
    keep = lambda frames: [d for d in frames if len(d)] or [pd.DataFrame()]
    per_position, per_unit = pd.concat(keep(per_position), ignore_index=True), pd.concat(keep(per_unit), ignore_index=True)
    cols = ["n_novel_tested", "novel_all", "novel_any", "ov_cell_novel"]
    units = units.drop(columns=cols, errors="ignore")
    if len(per_unit):
        units = units.merge(per_unit, on=["experiment", "identity", "uid"], how="left")
        units["ov_cell_novel"] = (units["ov_cell_score"].eq(True)
                                  & units["novel_all"].astype("boolean").fillna(False).astype(bool))
    return units, per_position


def ov_score_place_control(units, ovd, criterion="ov_cell_score", ratio=FOLLOW_RATIO, n_shuffles=N_SHUFFLES,
                           seed=0):
    """Room or object? For ovd.experiment's units passing `criterion`:
    1. place_r against its own null: N circular shifts per epoch (as the OV score's), each shift applied to both the
       object-centred and the room maps (paired). place_threshold = PERCENTILE of the shifted place_r, p_place,
       place_cell = place_r above it; z_ov / z_place = (score - mean of its shifted scores) / their sd, how far
       each stands above its own null (raw r can't be compared: the room maps have more bins and more smoothing).
       ov_score is the stored one; only its null is recomputed here (other shifts than ov_analysis).
    2. Follows the object, as add_follow_flags for the Bayesian fields: field vector = peak of the object-centred
       map (ov_field_peaks); for each pair of positions P != Q with objects >= 2 * ROI_RADIUS_CM apart and both spots
       in the arena with >= ROI_MIN_S in Q: in Q, the rate at object_Q + vector > ratio x the rate at
       object_P + vector (where the field was with the object at P).
    Returns (pairs, per_unit): one row per unit x (P, Q) (rate_new, rate_old, follows) and one per unit
    (place_threshold, p_place, place_cell, z_ov, z_place, n_follow_tested, follows_object: all pairs, NA if none)."""
    units = ov_field_peaks(units[units["experiment"] == ovd.experiment])
    chosen = units[units["tested"].eq(True) & units[criterion].eq(True)]
    inside = lambda xy: np.hypot(*(xy - ovd.arena_centre)) <= ovd.arena_radius

    def z(x, null):
        null = null[np.isfinite(null)]
        return (x - null.mean()) / null.std() if len(null) > 1 and null.std() > 0 else np.nan

    pairs, per_unit = [], []
    for r in chosen.itertuples():
        epochs = unit_epochs(ovd, r.identity, r.uid)
        positions = [p for p in r.positions.split(",") if p in epochs]
        if len(positions) < 2:
            continue
        rng = np.random.default_rng([seed, int(r.uid)])
        ov_ctx = [ovs.prepare_ov_position(epochs[p].ctx, *epochs[p].object_xy, bin_size=DIST_BIN_CM,
                                          angle_bin_rad=np.deg2rad(ANGLE_BIN_DEG), heading_deg=None,
                                          max_distance=2 * ovd.arena_radius) for p in positions]
        ov_occ = [c.occupancy_map for c in ov_ctx]
        place_occ = [epochs[p].ctx.occupancy_map for p in positions]
        place_r = ovs.ov_score_from_maps([_place_map(epochs[p]) for p in positions], place_occ, MIN_OCCUPANCY_S)
        null_ov, null_place = np.full(n_shuffles, np.nan), np.full(n_shuffles, np.nan)
        for i in range(n_shuffles):
            shifted = []
            for p in positions:
                t = epochs[p].ctx.pos_t
                shift = rng.uniform(MIN_SHIFT_S, t[-1] - t[0] - MIN_SHIFT_S)
                shifted.append(sps.circular_shift_spike_times(epochs[p].spikes, t, shift))
            null_ov[i] = ovs.ov_score_from_maps(
                [ovs.compute_ov_rate_map(s, c, smooth_sd_bins=OV_SMOOTH_BINS, min_occupancy_s=MIN_OCCUPANCY_S)
                 ["rate_map"] for s, c in zip(shifted, ov_ctx)], ov_occ, MIN_OCCUPANCY_S)
            null_place[i] = ovs.ov_score_from_maps([_place_map(epochs[p], s) for p, s in zip(positions, shifted)],
                                                   place_occ, MIN_OCCUPANCY_S)
        finite = null_place[np.isfinite(null_place)]
        threshold = float(np.percentile(finite, PERCENTILE)) if len(finite) else np.nan
        checks = []
        if np.isfinite(r.peak_distance_cm):
            theta = np.deg2rad(r.peak_bearing_deg)
            vector = r.peak_distance_cm * np.array([np.cos(theta), np.sin(theta)])
            for q in positions:
                for p in positions:
                    new, old = epochs[q].object_xy + vector, epochs[p].object_xy + vector
                    if (p == q or np.hypot(*(epochs[q].object_xy - epochs[p].object_xy)) < 2 * ROI_RADIUS_CM
                            or not (inside(new) and inside(old))):
                        continue
                    a = ct.compute_roi_firing_rate(epochs[q].spikes, epochs[q].ctx, *new, ROI_RADIUS_CM)
                    b = ct.compute_roi_firing_rate(epochs[q].spikes, epochs[q].ctx, *old, ROI_RADIUS_CM)
                    if a["time_s"] < ROI_MIN_S or b["time_s"] < ROI_MIN_S:
                        continue
                    follows = bool(a["rate_hz"] > ratio * b["rate_hz"])
                    checks.append(follows)
                    pairs.append({"experiment": r.experiment, "identity": r.identity, "uid": r.uid,
                                  "field_from": p, "tested_in": q, "rate_new": a["rate_hz"], "rate_old": b["rate_hz"],
                                  "follows": follows})
        per_unit.append({"experiment": r.experiment, "identity": r.identity, "uid": r.uid,
                         "place_threshold": threshold,
                         "p_place": (1 + int(np.sum(finite >= place_r))) / (1 + len(finite)) if len(finite) else np.nan,
                         "place_cell": bool(place_r > threshold), "z_ov": z(r.ov_score, null_ov),
                         "z_place": z(place_r, null_place), "n_follow_tested": len(checks),
                         "follows_object": all(checks) if checks else pd.NA})
    per_unit = pd.DataFrame(per_unit)
    if len(per_unit):
        per_unit["follows_object"] = per_unit["follows_object"].astype("boolean")
    return pd.DataFrame(pairs), per_unit


def add_ov_score_place_control(units, experiments, min_speed=None, labels=hd.LABELS, cache_dir=CACHE_DIR, db=None,
                               **kwargs):
    """ov_score_place_control for every experiment (one data cache loaded at a time), merged into units (NA for
    units not checked), plus ov_cell_not_place (OV-score cell whose place_r isn't significant, or stands less far
    above its null than the OV score: z_place < z_ov) and ov_cell_follows (OV-score cell whose field follows the
    object in every testable pair). Returns (units, pairs)."""
    experiments = [experiments] if isinstance(experiments, str) else list(experiments)
    pairs, per_unit = [], []
    for exp in experiments:
        ovd = load_ov_data(exp, min_speed, labels, cache_dir, db, verbose=False, head_direction=False)
        a, b = ov_score_place_control(units, ovd, **kwargs)
        pairs.append(a)
        per_unit.append(b)
        del ovd
    keep = lambda frames: [d for d in frames if len(d)] or [pd.DataFrame()]
    pairs, per_unit = pd.concat(keep(pairs), ignore_index=True), pd.concat(keep(per_unit), ignore_index=True)
    cols = ["place_threshold", "p_place", "place_cell", "z_ov", "z_place", "n_follow_tested", "follows_object",
            "ov_cell_not_place", "ov_cell_follows"]
    units = units.drop(columns=cols, errors="ignore")
    if len(per_unit):
        units = units.merge(per_unit, on=["experiment", "identity", "uid"], how="left")
        score = units["ov_cell_score"].eq(True)
        room = units["place_cell"].astype("boolean").fillna(True).astype(bool)
        units["ov_cell_not_place"] = score & units["place_cell"].notna() & (~room | (units["z_ov"] > units["z_place"]))
        units["ov_cell_follows"] = score & units["follows_object"].astype("boolean").fillna(False).astype(bool)
    return units, pairs


def compare_with_hd(units, hd_tuning, is_hd):
    """units with hd_cell_identity (an HD cell, by is_hd, in any configuration of that identity, all time) and
    hd_cell_any (in any configuration) from hd_cells.transition_tuning rows; NaN = not in the HD analysis."""
    t = hd_tuning[hd_tuning["light"] == "all"].copy()
    t["hd"] = is_hd(t).eq(True)
    t["identity"] = t["landmark"].str.split().str[0]
    per_identity = t.groupby(["experiment", "identity", "uid"])["hd"].any().rename("hd_cell_identity").reset_index()
    anywhere = t.groupby(["experiment", "uid"])["hd"].any().rename("hd_cell_any").reset_index()
    return (units.drop(columns=["hd_cell_identity", "hd_cell_any"], errors="ignore")
            .merge(per_identity, on=["experiment", "identity", "uid"], how="left")
            .merge(anywhere, on=["experiment", "uid"], how="left"))


# ---------------------------------------------------------------------------------------------------------------
# plots

def _unit_row(units, experiment, identity, uid):
    r = units[(units["experiment"] == experiment) & (units["identity"] == identity) & (units["uid"] == uid)]
    if not len(r) or not r["tested"].iloc[0]:
        raise ValueError(f"uid {uid} not tested for {identity} in {experiment}")
    return r.iloc[0]


def plot_ov_maps(units, experiment, identity, uid, ovd=None, empty_part=None):
    """Top: distance x bearing rate maps (object -> animal; bearing 0 = arena +x, counter-clockwise) per position,
    bins with < MIN_OCCUPANCY_S blank. Bottom: Cartesian rate maps with the arena wall and the object (x), then the
    empty arena with every position's object location marked; the bottom row shares one colour scale. The empty
    arena map comes from the results, or (results from before it was stored) from ovd = load_ov_data(...).
    empty_part = (start, end) fraction of the empty-arena time to map instead, e.g. (0, 0.5) = its first half
    (needs ovd; the empty-arena periods are joined in time order)."""
    r = _unit_row(units, experiment, identity, uid)
    positions = r["positions"].split(",")
    n = len(positions)
    empty = r.get("empty_place_map")
    if empty_part is not None:
        if ovd is None:
            raise ValueError("empty_part needs ovd = load_ov_data(...)")
        e = unit_epochs(ovd, identity, uid).get(EMPTY)
        e = _epoch_part(e, empty_part, (ovd.arena_centre, ovd.arena_radius)) if e is not None else None
        empty = _place_map(e) if e is not None and e.time_s > 0 else None
    elif (empty is None or (np.isscalar(empty) and pd.isna(empty))) and ovd is not None:
        e = unit_epochs(ovd, identity, uid).get(EMPTY)
        empty = _place_map(e) if e is not None and e.time_s > 0 else None
    has_empty = isinstance(empty, np.ndarray)
    fig = plt.figure(figsize=(3.4 * (n + 1), 7.0))
    for i, (p, m, occ) in enumerate(zip(positions, r["ov_maps"], r["ov_occupancy"])):
        ax = fig.add_subplot(2, n + 1, i + 1, projection="polar")
        n_d, n_a = m.shape
        theta = np.linspace(0, 2 * np.pi, n_a + 1)
        rad = np.arange(n_d + 1) * DIST_BIN_CM
        shown = np.where(occ >= MIN_OCCUPANCY_S, m, np.nan)
        mesh = ax.pcolormesh(theta, rad, shown, cmap="viridis", shading="flat")
        ax.set_title(f"{identity} {p}", fontsize=9)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["0", "90", "180", "270"], fontsize=7)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))   # distance rings (cm)
        ax.set_rlabel_position(67.5)
        ax.tick_params(axis="y", labelsize=6)
        fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.1).ax.tick_params(labelsize=6)
    (cx, cy), rad = r["arena_centre"], r["arena_radius"]
    maps = list(r["place_maps"]) + ([empty] if has_empty else [])
    vmax = max(float(np.nanmax(m)) for m in maps)   # one scale, so the empty arena compares with the positions
    titles = [f"{identity} {p} (Hz)" for p in positions] + [
        "empty arena (Hz)" if empty_part is None else
        f"empty arena, {empty_part[0]:.0%}-{empty_part[1]:.0%} of its time (Hz)"]
    for i in range(n + 1):
        ax = fig.add_subplot(2, n + 1, n + 1 + i + 1)
        if i == n and not has_empty:
            ax.text(0.5, 0.5, "empty-arena map not in these results:\npass ovd=load_ov_data(...)", ha="center",
                    va="center", fontsize=8, color=FG, transform=ax.transAxes)
            ax.set_axis_off()
            continue
        m = maps[i]
        extent = (cx - rad, cx - rad + m.shape[1] * PLACE_BIN_CM, cy - rad, cy - rad + m.shape[0] * PLACE_BIN_CM)
        im = ax.imshow(m, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=vmax)
        ax.add_patch(plt.Circle((cx, cy), rad, fill=False, color=FG, lw=1))
        if i < n:
            ax.plot(*r["object_xy"][i], marker="x", color="#d95926", ms=9, mew=2)
        else:   # where the object stood in each position
            for p, obj in zip(positions, r["object_xy"]):
                ax.plot(*obj, marker="x", color=FG, ms=7, mew=1.5, alpha=0.7)
                ax.annotate(p, obj, xytext=(4, 4), textcoords="offset points", color=FG, fontsize=7)
        ax.set_aspect("equal")
        ax.set_title(titles[i], fontsize=9)
        ax.tick_params(labelsize=6)
        fig.colorbar(im, ax=ax, fraction=0.04).ax.tick_params(labelsize=6)
    flags = ", ".join(f"{name} {'yes' if r.get(col) else 'no'}" for name, col in
                      (("OV score", "ov_cell_score"), ("Bayes paper", "ov_cell_bayes_paper"),
                       ("Bayes corrected", "ov_cell_bayes_corrected")))
    fig.suptitle(f"{experiment} · {r['electrode_group']} unit {r['global_unit']} (uid {uid})\n"
                 f"OV score {r['ov_score']:.2f} (99th pct of shifts {r['ov_threshold']:.2f}, p {r['p_ov']:.3f}), "
                 f"place r {r['place_r']:.2f} · {flags}", fontsize=9)
    fig.tight_layout()
    return fig


def plot_bayes_fields(ovd, identity, uid, variant="corrected", fields=None):
    """Posterior of the field location per position (prior at that position's object) and in the empty arena
    (prior at the first position's object), recomputed from the data cache (load_ov_data), as log10 of its ratio
    to the peak (the posterior is very peaked; down to -LOG_POSTERIOR_RANGE). Circles = fields found;
    filled = new; star = confirmed (from `fields`, the ov_cells fields table, if given), filled if it also follows
    the object (add_follow_flags), hollow if not; dashed circles = the ROIs a confirmed field's vector gives in the
    other positions; x = object."""
    epochs = unit_epochs(ovd, identity, uid)
    positions = [p for p in POSITIONS if p in epochs]
    if not positions:
        raise ValueError(f"uid {uid} has no {identity} epoch with >= {MIN_SPIKES} spikes")
    xx, yy = bfi.bayesian_field_grid(epochs[positions[0]].ctx, bin_size=FIELD_BIN_CM)
    (cx, cy), rad = ovd.arena_centre, ovd.arena_radius
    in_arena = np.hypot(xx - cx, yy - cy) <= rad
    shown = [*positions, *([EMPTY] if EMPTY in epochs and len(epochs[EMPTY].spikes) else [])]
    lik = _likelihoods(epochs, shown, xx, yy)
    f = None
    if fields is not None:
        f = fields[(fields["experiment"] == ovd.experiment) & (fields["identity"] == identity) &
                   (fields["uid"] == uid) & (fields["variant"] == variant)]
    fig, axes = plt.subplots(1, len(shown), figsize=(3.6 * len(shown), 3.8), squeeze=False)
    extent = (xx[0, 0] - FIELD_BIN_CM / 2, xx[0, -1] + FIELD_BIN_CM / 2, yy[0, 0] - FIELD_BIN_CM / 2,
              yy[-1, 0] + FIELD_BIN_CM / 2)
    for ax, p in zip(axes[0], shown):
        obj = epochs[p].object_xy if p != EMPTY else epochs[positions[0]].object_xy
        post = _posterior(lik[p], variant, xx, yy, obj, in_arena)
        with np.errstate(divide="ignore"):
            shown_post = np.log10(post / post.max()) if post.max() > 0 else np.full(post.shape, np.nan)
        im = ax.imshow(np.where(in_arena, shown_post, np.nan), origin="lower", extent=extent, cmap="magma",
                       vmin=-LOG_POSTERIOR_RANGE, vmax=0)
        fig.colorbar(im, ax=ax, fraction=0.04).ax.tick_params(labelsize=6)
        ax.add_patch(plt.Circle((cx, cy), rad, fill=False, color=FG, lw=1))
        ax.plot(*obj, marker="x", color=FG if p == EMPTY else "#d95926", ms=9, mew=2)
        if f is not None and p != EMPTY:
            here = f[f["position"] == p]
            for row in here.itertuples():
                follows = getattr(row, "follows_object", True)
                follows = False if pd.isna(follows) else bool(follows)
                filled = (row.confirmed and follows) if row.confirmed else bool(row.new)
                ax.plot(row.field_x, row.field_y, marker="*" if row.confirmed else "o", ms=11 if row.confirmed else 6,
                        mfc=FG if filled else "none", mec=FG, ls="")
            for row in f[f["confirmed"] & (f["position"] != p)].itertuples():
                c = epochs[p].object_xy + np.array([row.vector_x, row.vector_y])
                ax.add_patch(plt.Circle(c, ROI_RADIUS_CM, fill=False, color=FG, lw=1, ls="--"))
        ax.set_title(f"{identity} {p}" if p != EMPTY else "empty arena", fontsize=9)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    fig.suptitle(f"{ovd.experiment} · uid {uid} · Bayesian field posterior ({variant})", fontsize=9)
    fig.tight_layout()
    return fig


def plot_field_distances(units, fields=None, criterion="ov_cell_score", variant="corrected"):
    """Distance of the field from the object, per identity: the map peak (ov_field_peaks) of the units passing
    `criterion` (bars), of every tested unit (grey outline: what the arena geometry and behaviour allow), and, if
    `fields` is given, the confirmed Bayesian fields of `variant` (orange outline; these sit closer to the object
    than the true field where the animal dwells there, see the module doc). DIST_BIN_CM bins."""
    if "peak_distance_cm" not in units:
        units = ov_field_peaks(units)
    identities = [i for i in IDENTITIES if i in set(units["identity"])]
    top = float(np.nanmax(units["peak_distance_cm"])) if units["peak_distance_cm"].notna().any() else 100.0
    edges = np.arange(0, top + DIST_BIN_CM, DIST_BIN_CM)
    fig, axes = plt.subplots(1, len(identities), figsize=(4.8 * len(identities), 3.8), squeeze=False)
    for ax, identity in zip(axes[0], identities):
        mine = units[units["identity"].eq(identity) & units["tested"].eq(True)]
        chosen = mine[mine[criterion].eq(True)]["peak_distance_cm"].dropna()
        ax.hist(mine["peak_distance_cm"].dropna(), bins=edges, histtype="step", color=FG, alpha=0.5, lw=1,
                label=f"all tested (n = {mine['peak_distance_cm'].notna().sum()})")
        ax.hist(chosen, bins=edges, color=SUMMARY_COLOURS[0], rwidth=0.9,
                label=f"{criterion} (n = {len(chosen)})")
        if fields is not None and len(fields):
            conf = fields[fields["identity"].eq(identity) & fields["variant"].eq(variant) & fields["confirmed"].eq(True)]
            ax.hist(conf["distance_cm"], bins=edges, histtype="step", color=SUMMARY_COLOURS[1], lw=1.5,
                    label=f"Bayesian confirmed fields, {variant} (n = {len(conf)})")
        if len(chosen):
            ax.axvline(chosen.median(), color=SUMMARY_COLOURS[0], ls="--", lw=1)
        ax.set_xlabel("field distance from the object centre (cm)")
        ax.set_title(identity, fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    axes[0, 0].set_ylabel("count")
    fig.tight_layout()
    return fig


def plot_ov_summary(units):
    """Per identity: OV cells by each criterion (OV score; OV score with a novel field, if add_ov_score_novelty was
    applied; OV score not explained by the room and OV score whose field follows the object, if
    add_ov_score_place_control was applied; Bayesian paper / corrected; OV score and Bayesian corrected; Bayesian corrected with a field that
    follows the object, if add_follow_flags was applied) and, if
    compare_with_hd was applied, how many of them are HD cells in that identity's
    configurations. n tested in each panel title."""
    missing = pd.Series(False, index=units.index)
    criteria = {"OV score": units["ov_cell_score"].eq(True)}
    if "ov_cell_novel" in units:
        criteria["OV score\n+ novel"] = units["ov_cell_novel"].eq(True)
    if "ov_cell_not_place" in units:
        criteria["OV score\nnot place"] = units["ov_cell_not_place"].eq(True)
        criteria["OV score\n+ follows"] = units["ov_cell_follows"].eq(True)
    criteria["Bayes\npaper"] = units.get("ov_cell_bayes_paper", missing).eq(True)
    criteria["Bayes\ncorrected"] = units.get("ov_cell_bayes_corrected", missing).eq(True)
    criteria["OV score &\nBayes corr."] = criteria["OV score"] & criteria["Bayes\ncorrected"]
    if "ov_cell_bayes_follow_corrected" in units:
        criteria["Bayes corr.\n+ follows"] = units["ov_cell_bayes_follow_corrected"].eq(True)
    hd_col = units["hd_cell_identity"].eq(True) if "hd_cell_identity" in units else None
    identities = [i for i in IDENTITIES if i in set(units["identity"])]
    fig, axes = plt.subplots(1, len(identities), figsize=(1.0 + 1.1 * len(criteria) * len(identities), 4.2),
                             squeeze=False, sharey=True)
    x = np.arange(len(criteria))
    for ax, identity in zip(axes[0], identities):
        mine = units["identity"].eq(identity) & units["tested"].eq(True)
        counts = [int((c & mine).sum()) for c in criteria.values()]
        ax.bar(x - 0.18 if hd_col is not None else x, counts, width=0.34 if hd_col is not None else 0.6,
               color=SUMMARY_COLOURS[0], label="OV cells")
        for xi, c in zip(x, counts):
            ax.text(xi - 0.18 if hd_col is not None else xi, c, str(c), ha="center", va="bottom", fontsize=8, color=FG)
        if hd_col is not None:
            both = [int((c & mine & hd_col).sum()) for c in criteria.values()]
            ax.bar(x + 0.18, both, width=0.34, color=SUMMARY_COLOURS[1], label="of which HD cells")
            for xi, c in zip(x, both):
                ax.text(xi + 0.18, c, str(c), ha="center", va="bottom", fontsize=8, color=FG)
        ax.set_xticks(x, list(criteria), fontsize=8)
        ax.set_title(f"{identity}: {int(mine.sum())} unit-experiments tested", fontsize=9)
    axes[0, 0].set_ylabel("units")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig
