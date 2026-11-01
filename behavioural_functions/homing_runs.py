"""Spontaneous homing runs to the shelter/object present (homing_runs) and to the previous shelter/object's location
after it was replaced (trace_homing_runs), adapted from Shamash et al., 2021. Used by notebooks/homing_runs.ipynb.

    from behavioural_functions.homing_runs import homing_runs, trace_homing_runs, flag_overlaps
    runs, frames = homing_runs(db, experiments)
    trace, trace_frames = trace_homing_runs(db, experiments)
    trace = flag_overlaps(trace, runs)

A homing run is rapid turning and running towards the landmark:
  1. speed towards the landmark          = -d distance_to_centre / dt        (cm/s, > 0 approaching)
     angular speed towards the landmark  = -d |egocentric_bearing_head| / dt (deg/s, > 0 turning towards it)
  2. seed frames: speed towards >= MIN_SPEED_CM_S or angular speed towards >= MIN_ANGULAR_SPEED_DEG_S, so the
     turn and the run that follows it join into one run (COMBINE = "and" needs both in the same frame)
  3. candidate sequences are every frame within PAD_S of a seed frame; untracked gaps > MAX_GAP_S split them
  4. a run ends where the head enters REACH_MARGIN_CM of the landmark polygon within a sequence, and starts at the
     farthest point from the landmark before that (since the sequence start or the previous run's end)
  5. kept if it starts >= START_DISTANCE_CM from the landmark, the distance drops by >= MIN_REDUCTION of that,
     and at most MAX_WALL_FRACTION of its frames are within WALL_MARGIN_CM of the arena wall
Distance = head (ear midpoint) to the landmark centre, as ovc_behav ObjectKinematics. Wall = the arena circle in
ObjectRegistration (from the registration file's arena_boundary); distance to it = radius - head distance from its
centre.

homing_runs: from the precomputed ObjectKinematics (radial_velocity, egocentric_bearing_head, distances), per
presence period of each shelter/object (registrations continuing at the same place are joined).
trace_homing_runs: ObjectKinematics only exists while an object is present, so the same variables are computed
here from Kinematics (head_position, head_direction) for the previous landmark's last polygon, over the presence
period of the landmark(s) registered after it, with the formulas and smoothing of ovc_behav (kinematics.py).

runs    one row per run: landmark, start/end, start/end distance, reduction, peak speeds towards, path efficiency,
        wall_fraction, light condition, time since the last sound onset
frames  the frames of each run (run_id), head position (cm), distance and speeds towards, for plotting
"""

import warnings

import numpy as np
import pandas as pd
from matplotlib.path import Path
from scipy.ndimage import gaussian_filter1d

from utils.dj_queries import experiment_end, kinematics_between, object_kinematics_between, sound_events, to_seconds

START_DISTANCE_CM =90.0         # run must start at least this far from the landmark centre
MIN_SPEED_CM_S = 20.0            # seed frames: speed towards the landmark, double the 10 cm/s of Shamash et al., 2021
MIN_ANGULAR_SPEED_DEG_S = 90.0   # seed frames: angular speed towards the landmark
COMBINE = "or"                   # seed = speed OR angular speed criterion ("and": both)
PAD_S = 1.0                      # frames within this long of a seed frame belong to the run
MIN_REDUCTION = 0.3              # distance must drop by this fraction of the start distance
MAX_GAP_S = 0.5                  # untracked gaps longer than this split a run
REACH_MARGIN_CM = 7.0            # run ends when the head is within this of the polygon edge (as escape_stats)
WALL_MARGIN_CM = 10.0            # frames with the head within this of the arena wall are along the wall
MAX_WALL_FRACTION = 0.5          # reject runs with more of their frames along the wall
TRACE_CLEAR_CM = 20.0            # a trace counts only if no landmark present has its centre within this of the trace's
SIGMA_FRAMES = 5                 # derivative smoothing, as ovc_behav kinematics.py
MAX_INTERP_GAP = 3               # frames bridged before differentiating, as ovc_behav kinematics.py
DETECT_DEFAULTS = {
    "start_distance": START_DISTANCE_CM, "min_speed": MIN_SPEED_CM_S, "min_angular_speed": MIN_ANGULAR_SPEED_DEG_S,
    "combine": COMBINE, "pad_s": PAD_S, "min_reduction": MIN_REDUCTION, "max_gap_s": MAX_GAP_S,
    "reach_margin": REACH_MARGIN_CM, "wall_margin": WALL_MARGIN_CM, "max_wall_fraction": MAX_WALL_FRACTION,
}


# ---------------------------------------------------------------------------------------------------------------
# variables (same definitions as ovc_behav geometry.py / kinematics.py)


def _wrap180(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def _fill_short_gaps(y, max_gap=MAX_INTERP_GAP):
    y = np.asarray(y, dtype=float).copy()
    nan = np.isnan(y)
    if not nan.any() or nan.all():
        return y
    idx = np.arange(len(y))
    filled = np.interp(idx, idx[~nan], y[~nan])
    edges = np.diff(np.concatenate([[0], nan.astype(int), [0]]))
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        if e - s <= max_gap and s > 0 and e < len(y):
            y[s:e] = filled[s:e]
    return y


def _derivative(y, t, sigma=SIGMA_FRAMES):
    """d y / dt: short gaps interpolated, np.gradient on t (s), then NaN-aware Gaussian smoothing."""
    if len(y) < 2:
        return np.full(len(y), np.nan)
    d = np.gradient(_fill_short_gaps(y), t)
    nan = np.isnan(d)
    num = gaussian_filter1d(np.where(nan, 0.0, d), sigma, mode="nearest")
    den = gaussian_filter1d((~nan).astype(float), sigma, mode="nearest")
    out = num / np.where(den > 1e-6, den, np.nan)
    out[nan] = np.nan
    return out


def _signed_distance_to_polygon(points, poly):
    """Distance from (T, 2) points to the polygon boundary, negative inside."""
    out = np.full(len(points), np.nan)
    ok = np.isfinite(points).all(axis=1)
    if not ok.any():
        return out
    p, a = points[ok][:, None, :], poly[None, :, :]
    ab = np.roll(poly, -1, axis=0)[None, :, :] - a
    s = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12), 0, 1)
    dist = np.sqrt((((a + s[..., None] * ab) - p) ** 2).sum(-1)).min(axis=1)
    out[ok] = np.where(Path(poly).contains_points(points[ok]), -dist, dist)
    return out


def towards_landmark(t, egocentric_bearing_head, radial_velocity):
    """(speed towards, angular speed towards) the landmark from the ObjectKinematics variables."""
    return -np.asarray(radial_velocity, dtype=float), -_derivative(np.abs(egocentric_bearing_head), t)


def landmark_variables(kin, polygon_cm, centre_cm):
    """ObjectKinematics' variables for any location from a Kinematics dataset (for locations no longer present):
    dict of arrays on the Kinematics frames: head (T, 2), distance_to_centre, distance_to_edge,
    egocentric_bearing_head, radial_velocity."""
    head = kin["head_position"].transpose("time", "space").values
    centre = np.asarray(centre_cm, dtype=float)
    rel = head - centre
    dist = np.hypot(rel[:, 0], rel[:, 1])
    allo = np.degrees(np.arctan2(-rel[:, 1], -rel[:, 0]))
    t = to_seconds(kin["time"].values, kin["time"].values[0])
    return {
        "head": head,
        "distance_to_centre": dist,
        "distance_to_edge": _signed_distance_to_polygon(head, np.asarray(polygon_cm, dtype=float)),
        "egocentric_bearing_head": _wrap180(allo - kin["head_direction"].values),
        "radial_velocity": _derivative(dist, t),
    }


# ---------------------------------------------------------------------------------------------------------------
# detection


def detect_runs(t, distance, edge, wall_distance, speed_towards, angular_speed_towards,
                start_distance=START_DISTANCE_CM, min_speed=MIN_SPEED_CM_S, min_angular_speed=MIN_ANGULAR_SPEED_DEG_S,
                combine=COMBINE, pad_s=PAD_S, min_reduction=MIN_REDUCTION, max_gap_s=MAX_GAP_S,
                reach_margin=REACH_MARGIN_CM, wall_margin=WALL_MARGIN_CM, max_wall_fraction=MAX_WALL_FRACTION):
    """[(first, last)] frame indices (inclusive) of homing runs; t in s, sorted (see module docstring).
    distance: to the landmark centre; edge: signed distance to its polygon; wall_distance: to the arena wall."""
    t = np.asarray(t, dtype=float)
    fast = np.nan_to_num(speed_towards, nan=-np.inf) >= min_speed
    turning = np.nan_to_num(angular_speed_towards, nan=-np.inf) >= min_angular_speed
    seed = fast & turning if combine == "and" else fast | turning
    if not seed.any():
        return []
    ts = t[seed]
    j = np.searchsorted(ts, t)
    before, after = ts[np.clip(j - 1, 0, len(ts) - 1)], ts[np.clip(j, 0, len(ts) - 1)]
    near = (np.abs(t - before) <= pad_s) | (np.abs(after - t) <= pad_s)
    # run boundaries: changes in `near`, and untracked gaps
    split = np.concatenate([[True], (np.diff(t) > max_gap_s) | (near[1:] != near[:-1])])
    starts = np.flatnonzero(split)
    ends = np.append(starts[1:] - 1, len(t) - 1)
    distance = np.asarray(distance, dtype=float)
    inside = np.nan_to_num(edge, nan=np.inf) <= reach_margin
    wall = np.asarray(wall_distance, dtype=float)
    runs = []
    for a, b in zip(starts, ends, strict=True):
        if not near[a]:
            continue
        lo = a
        for e in np.flatnonzero(inside[a + 1:b + 1] & ~inside[a:b]) + a + 1:  # entries into the reach margin
            d = distance[lo:e + 1]
            if np.isfinite(d).any():
                s = lo + int(np.nanargmax(d))  # farthest point before arriving
                w = wall[s:e + 1][np.isfinite(wall[s:e + 1])]
                if (distance[s] >= start_distance and distance[s] - distance[e] >= min_reduction * distance[s]
                        and (w <= wall_margin).mean() <= max_wall_fraction):
                    runs.append((s, e))
            lo = e + 1
    return runs


# ---------------------------------------------------------------------------------------------------------------
# landmarks and context


def _registrations(db, experiment_name):
    """Registered objects with onset/offset (NaT = until the end), centre, polygon and a 'landmark' label."""
    q = (db.behav.ObjectRegistration.Object & {"experiment_name": experiment_name}).proj(
        "identity", "position_category", "object_onset", "object_offset", "merged_into_next", "polygon_cm",
        "centre_x_cm", "centre_y_cm")
    rows = pd.DataFrame(q.to_dicts(order_by="object_onset"))
    rows["object_onset"] = pd.to_datetime(rows["object_onset"])
    rows["object_offset"] = pd.to_datetime(rows["object_offset"])
    rows["landmark"] = rows["identity"] + " " + rows["position_category"].astype(str)
    return rows


def _presence_chains(objects, end):
    """One row per presence period: registrations continuing at the same place (merged_into_next) joined.
    object_ids, landmark, identity, position_category, start, end (NaT -> `end`), last polygon / centre."""
    chains, open_chain = [], {}
    for o in objects.sort_values("object_onset").itertuples():
        place = (o.identity, o.position_category)
        chain = open_chain.pop(place, None)
        if chain is None or chain["end"] != o.object_onset:
            chain = {"object_ids": [], "landmark": o.landmark, "identity": o.identity,
                     "position_category": o.position_category, "start": o.object_onset}
            chains.append(chain)
        chain["object_ids"].append(int(o.object_id))
        chain["end"] = end if pd.isna(o.object_offset) else o.object_offset
        chain["polygon_cm"] = np.asarray(o.polygon_cm, dtype=float)
        chain["centre_cm"] = np.array([o.centre_x_cm, o.centre_y_cm])
        if o.merged_into_next:
            open_chain[place] = chain
    return pd.DataFrame(chains)


def _excluded(landmark, exclude_landmarks):
    return bool(exclude_landmarks) and any(x.lower() in landmark.lower() for x in exclude_landmarks)


def _context(db, experiment_name):
    """(light periods, sound onsets) to annotate runs with."""
    periods = pd.DataFrame((db.behav.LightPeriod.Period & {"experiment_name": experiment_name}).to_dicts())
    onsets = np.sort(pd.to_datetime(sound_events(db, experiment_name, with_light=False)["stim_onset"]).values)
    return periods, onsets


def _light_at(periods, t):
    if periods.empty:
        return "unknown"
    inside = periods[(periods["period_start"] <= t) & (periods["period_end"] > t)]
    return inside["condition"].iloc[0] if len(inside) else "unknown"


def _since_stimulus(onsets, start, end):
    """Seconds from the last sound onset before the run's end to its start (< 0: sound during the run)."""
    i = np.searchsorted(onsets, np.datetime64(end), side="right") - 1
    return float((np.datetime64(start) - onsets[i]) / np.timedelta64(1, "s")) if i >= 0 else np.nan


def _arena(db, experiment_name):
    """(centre (2,), radius) of the arena wall in cm, from ObjectRegistration."""
    cx, cy, r = (db.behav.ObjectRegistration & {"experiment_name": experiment_name}).fetch1(
        "arena_centre_x_cm", "arena_centre_y_cm", "arena_radius_cm")
    return np.array([cx, cy], dtype=float), float(r)


def _wall_distance(head, arena):
    centre, radius = arena
    return radius - np.hypot(head[:, 0] - centre[0], head[:, 1] - centre[1])


def _runs_table(base, times, head, dist, edge, speed, ang, bearing, arena, context, detect_kw, run_id0):
    """Detect runs in one series and describe them: (rows, frames)."""
    periods, onsets = context
    t = to_seconds(times, times[0])
    wall = _wall_distance(head, arena)
    rows, frames = [], []
    for k, (a, b) in enumerate(detect_runs(t, dist, edge, wall, speed, ang, **detect_kw)):
        sl = slice(a, b + 1)
        start, end = pd.Timestamp(times[a]), pd.Timestamp(times[b])
        ok = np.isfinite(head[sl]).all(axis=1)
        length = np.hypot(*np.diff(head[sl][ok], axis=0).T).sum() if ok.sum() > 1 else np.nan
        d = dist[sl][np.isfinite(dist[sl])]
        run_id = run_id0 + k
        rows.append({
            **base, "run_id": run_id, "start": start, "end": end, "duration_s": (end - start).total_seconds(),
            "start_distance": d[0], "end_distance": d[-1], "reduction": (d[0] - d[-1]) / d[0],
            "end_distance_to_edge": float(edge[b]),
            "wall_fraction": float((wall[sl][np.isfinite(wall[sl])] <= detect_kw["wall_margin"]).mean()),
            "path_efficiency": (d[0] - d[-1]) / length if length and length >= 1.0 else np.nan,
            "peak_speed_towards": float(np.nanmax(speed[sl])),
            "peak_angular_speed_towards": float(np.nanmax(ang[sl])),
            "heading_alignment": float(np.nanmean(np.cos(np.deg2rad(bearing[sl])))),
            "light_condition": _light_at(periods, start),
            "since_stimulus_s": _since_stimulus(onsets, start, end),
        })
        frames.append(pd.DataFrame({
            "run_id": run_id, "t": t[sl] - t[a], "x": head[sl, 0], "y": head[sl, 1], "distance_to_centre": dist[sl],
            "distance_to_wall": wall[sl], "speed_towards": speed[sl], "angular_speed_towards": ang[sl],
        }))
    return rows, frames


def _finish(rows, frames):
    runs = pd.DataFrame(rows)
    frames = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return runs, frames


# ---------------------------------------------------------------------------------------------------------------
# public


def homing_runs(db, experiments, exclude_landmarks=None, **detect_kw):
    """(runs, frames) of homing runs to each shelter/object while it is present, from ObjectKinematics.

    exclude_landmarks: substrings of the landmark label to skip (e.g. ["dario"]).
    detect_kw: overrides for detect_runs (start_distance, min_speed, min_angular_speed, combine, pad_s, ...).
    """
    detect_kw = {**DETECT_DEFAULTS, **detect_kw}
    rows, frames = [], []
    for exp in [experiments] if isinstance(experiments, str) else experiments:
        context, arena = _context(db, exp), _arena(db, exp)
        chains = _presence_chains(_registrations(db, exp), experiment_end(db, exp))
        n0 = len(rows)
        for c in chains.itertuples():
            if _excluded(c.landmark, exclude_landmarks):
                continue
            try:
                ok = object_kinematics_between(db, exp, c.object_ids, c.start, c.end)
            except OSError as e:
                warnings.warn(f"{exp} {c.landmark} {c.start}: {e}")
                continue
            if ok is None:
                continue
            t = to_seconds(ok["time"].values, c.start)
            speed, ang = towards_landmark(t, ok["egocentric_bearing_head"].values, ok["radial_velocity"].values)
            rel = ok["object_centred_position"].transpose("time", "space").values
            base = {"experiment_name": exp, "kind": "homing", "landmark": c.landmark, "identity": c.identity,
                    "position_category": c.position_category, "object_ids": c.object_ids,
                    "period_start": c.start, "period_end": c.end}
            r, f = _runs_table(base, ok["time"].values, rel + c.centre_cm, ok["distance_to_centre"].values,
                               ok["distance_to_edge"].values, speed, ang, ok["egocentric_bearing_head"].values,
                               arena, context, detect_kw, len(rows))
            rows += r
            frames += f
        print(f"{exp}: {len(rows) - n0} homing runs")
    return _finish(rows, frames)


def trace_homing_runs(db, experiments, exclude_landmarks=None, **detect_kw):
    """(runs, frames) of homing runs to the previous shelter/object's location while the next one is present.

    For each registration time, the traces are the landmarks removed for it (ended within ObjectRegistration's
    removal lead before it); the window is while the landmarks registered then are present. The variables are
    computed from Kinematics for the trace's last polygon. Pairs where a trace or a landmark present matches
    exclude_landmarks are skipped (e.g. ["sleep"] also avoids fetching whole nights). Traces whose place is taken by
    a landmark present (centres within TRACE_CLEAR_CM, e.g. a shelter replaced by an object at the same position)
    are skipped. current_landmarks: all landmarks present at the window start; trace_to_current_cm: distance from
    the trace centre to the nearest of them.
    """
    detect_kw = {**DETECT_DEFAULTS, **detect_kw}
    rows, frames = [], []
    for exp in [experiments] if isinstance(experiments, str) else experiments:
        context, arena = _context(db, exp), _arena(db, exp)
        chains = _presence_chains(_registrations(db, exp), experiment_end(db, exp))
        lead =pd.Timedelta(seconds=float((db.behav.ObjectRegistration & {"experiment_name": exp})
                                          .fetch1("removal_lead_s")) + 1)
        n0 = len(rows)
        for start in sorted(chains["start"].unique()):
            previous = chains[(chains["end"] < start) & (chains["end"] >= start - lead)]
            if previous.empty:
                continue  # landmarks added alongside, nothing removed
            current = chains[(chains["start"] <= start) & (chains["end"] > start)]
            if any(_excluded(x, exclude_landmarks) for x in [*current["landmark"], *previous["landmark"]]):
                continue
            current_centres = np.stack(current["centre_cm"].to_list())
            to_current = previous["centre_cm"].map(lambda c: float(np.hypot(*(current_centres - c).T).min()))
            previous = previous[to_current >= TRACE_CLEAR_CM]  # the trace's place is still empty
            if previous.empty:
                continue
            end = chains.loc[chains["start"] == start, "end"].max()
            try:
                kin = kinematics_between(db, exp, start, end)
            except OSError as e:
                warnings.warn(f"{exp} {start}: {e}")
                continue
            if kin is None:
                continue
            t = to_seconds(kin["time"].values, start)
            for p in previous.itertuples():
                v = landmark_variables(kin, p.polygon_cm, p.centre_cm)
                speed, ang = towards_landmark(t, v["egocentric_bearing_head"], v["radial_velocity"])
                base = {"experiment_name": exp, "kind": "trace", "landmark": p.landmark, "identity": p.identity,
                        "position_category": p.position_category, "object_ids": p.object_ids,
                        "period_start": start, "period_end": end,
                        "current_landmarks": " + ".join(sorted(current["landmark"])),
                        "trace_to_current_cm": float(np.hypot(*(current_centres - p.centre_cm).T).min())}
                r, f = _runs_table(base, kin["time"].values, v["head"], v["distance_to_centre"],
                                   v["distance_to_edge"], speed, ang, v["egocentric_bearing_head"], arena,
                                   context, detect_kw, len(rows))
                rows += r
                frames += f
        print(f"{exp}: {len(rows) - n0} trace homing runs")
    return _finish(rows, frames)


def flag_overlaps(runs, other):
    """Copy of `runs` with overlaps_other: True if a run overlaps in time with a run in `other` of the same
    experiment (e.g. a trace run that is also a homing run to the current landmark)."""
    out = runs.copy()
    out["overlaps_other"] = False
    for exp, g in out.groupby("experiment_name"):
        o = other[other["experiment_name"] == exp] if len(other) else other
        for i, r in g.iterrows():
            out.loc[i, "overlaps_other"] = bool(len(o) and ((o["start"] <= r["end"]) & (o["end"] >= r["start"])).any())
    return out
