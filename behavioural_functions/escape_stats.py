"""Escape statistics per sound stimulus from the ovc_behav Kinematics / ObjectKinematics tables, and plots across
landmark (shelter / object) and light conditions. Used by notebooks/escape_stats.ipynb.

    from behavioural_functions.escape_stats import compute_escape_stats
    trials, landmarks, frames = compute_escape_stats(db, experiments)

trials     one row per stimulus: light condition at onset, landmarks present, baseline speed, peak centroid speed
           and peak |angular head velocity| within response_s of onset, tracked fraction of that window
landmarks  one row per (stimulus, shelter/object present at onset): distance at onset, reached (head inside the
           polygon within success_s), latency, heading alignment and path efficiency of the escape
frames     the escape frames of each landmark row (distance to the landmark, alignment), for alignment-by-distance
           profiles

The escape runs from onset to arrival when the landmark is reached, otherwise from onset to response_s.
    heading_alignment  mean cos(movement direction - bearing to the landmark centre) over the escape frames with a
                       movement direction (speed >= 5 cm/s): 1 = running straight at it, 0 = perpendicular, -1 = away
    path_efficiency    (distance to centre at the start - at the end) / path length of the head: 1 = straight line
                       to it, 0 = no net approach, < 0 = net retreat
Times are HARP; distances cm; angles from ovc_behav (deg, egocentric 0 = ahead).

TODO: when multiple threats were presented within 10 secs, only consider the last one.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.dj_queries import kinematics_between, object_kinematics_between, sound_events, to_seconds

SUCCESS_S = 20.0          # reached = head inside the landmark polygon within this many seconds of onset
RESPONSE_S = 10.0         # window for peak speed / angular velocity, and the escape window when not reached
BASELINE_S = 1.0          # baseline speed window before onset
REACH_MARGIN_CM = 0.0     # reached when distance_to_edge <= this; raise it if the shelter roof hides the head
ONSET_TOLERANCE_S = 0.5   # the last tracked frame up to this long before onset gives the value at onset
MIN_MOVING_FRAMES = 5     # escape frames with a movement direction needed for heading_alignment
LIGHT_ORDER = ["light", "dark", "unknown"]
LIGHT_COLOURS = {"light": "#E69F00", "dark": "#222222", "unknown": "#999999"}
TRIAL_KEY = ["experiment_name", "stim_onset"]
LANDMARK_KEY = TRIAL_KEY + ["object_id"]


# ---------------------------------------------------------------------------------------------------------------
# computing


def _objects(db, experiment_name):
    """Registered shelters/objects with presence interval and a 'landmark' label ('Shelter 1', 'Object 2', ...)."""
    q = (db.behav.ObjectRegistration.Object & {"experiment_name": experiment_name}).proj(
        "identity", "position_category", "object_onset", "object_offset"
    )
    rows = pd.DataFrame(q.to_dicts())
    if rows.empty:
        return pd.DataFrame(columns=["object_id", "identity", "position_category", "landmark", "object_onset",
                                     "object_offset"])
    rows["object_onset"] = pd.to_datetime(rows["object_onset"])
    rows["object_offset"] = pd.to_datetime(rows["object_offset"])
    rows["landmark"] = rows["identity"] + " " + rows["position_category"].astype(str)
    return rows


def _present(objects, t):
    """Objects present at time t (offset NaT = until the end)."""
    on = objects["object_onset"] <= t
    off = objects["object_offset"].isna() | (objects["object_offset"] > t)
    return objects[on & off]


def _nanmean(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def _peak(t, x):
    """(max, its time) of x, NaN if x has no finite value."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).any():
        return np.nan, np.nan
    i = int(np.nanargmax(x))
    return float(x[i]), float(t[i])


def _at_onset(t, x):
    """Last finite value of x in [-ONSET_TOLERANCE_S, 0] s."""
    idx = np.flatnonzero((t <= 0) & (t >= -ONSET_TOLERANCE_S) & np.isfinite(x))
    return float(x[idx[-1]]) if idx.size else np.nan


def _path_efficiency(rel_xy, centre):
    """(first - last distance to centre) / path length over the frames with a position."""
    ok = np.isfinite(rel_xy).all(axis=1) & np.isfinite(centre)
    if ok.sum() < 2:
        return np.nan
    length = np.hypot(*np.diff(rel_xy[ok], axis=0).T).sum()
    return float((centre[ok][0] - centre[ok][-1]) / length) if length >= 1.0 else np.nan


def _trial_base(experiment_name, stim, present):
    return {
        "experiment_name": experiment_name,
        "stim_onset": pd.Timestamp(stim.stim_onset),
        "sound_name": stim.sound_name,
        "light_condition": stim.light_condition or "unknown",
        "landmarks": " + ".join(sorted(present["landmark"])) or "none",        # e.g. "Object 2 + Shelter 1"
        "landmark_set": " + ".join(sorted(set(present["identity"]))) or "none",  # e.g. "Object + Shelter"
    }


def _landmark_stats(db, experiment_name, onset, obj, base, success_s, response_s):
    """One landmarks row and its escape frames."""
    window = max(success_s, response_s)
    row = {**base, "object_id": int(obj.object_id), "landmark": obj.landmark, "landmark_identity": obj.identity,
           "position_category": obj.position_category}
    ok = object_kinematics_between(db, experiment_name, obj.object_id, onset - pd.Timedelta(seconds=ONSET_TOLERANCE_S),
                                   onset + pd.Timedelta(seconds=window))
    if ok is None:
        return row, None
    t = to_seconds(ok["time"].values, onset)
    edge = ok["distance_to_edge"].values
    centre = ok["distance_to_centre"].values
    alignment = np.cos(np.deg2rad(ok["egocentric_bearing_movement"].values))   # NaN where not moving
    rel_xy = ok["object_centred_position"].values

    edge0 = _at_onset(t, edge)
    row["distance_to_edge_at_onset"] = edge0
    row["distance_to_centre_at_onset"] = _at_onset(t, centre)
    row["inside_at_onset"] = bool(edge0 <= REACH_MARGIN_CM) if np.isfinite(edge0) else None

    post = (t >= 0) & (t <= success_s)
    hit = np.flatnonzero(post & (edge <= REACH_MARGIN_CM))
    row["reached"] = bool(hit.size)
    row["latency_s"] = float(t[hit[0]]) if hit.size else np.nan
    row["min_distance_to_edge"] = float(np.nanmin(edge[post])) if np.isfinite(edge[post]).any() else np.nan

    escape = (t >= 0) & (t <= (row["latency_s"] if hit.size else response_s))
    moving = escape & np.isfinite(alignment)
    row["n_moving_frames"] = int(moving.sum())
    row["heading_alignment"] = float(alignment[moving].mean()) if moving.sum() >= MIN_MOVING_FRAMES else np.nan
    row["path_efficiency"] = _path_efficiency(rel_xy[escape], centre[escape])

    frames = pd.DataFrame({
        **{k: row[k] for k in LANDMARK_KEY + ["landmark", "landmark_identity", "light_condition"]},
        "t": t[moving], "distance_to_centre": centre[moving], "distance_to_edge": edge[moving],
        "alignment": alignment[moving],
    })
    return row, frames


def _trial_stats(db, experiment_name, onset, base, response_s):
    """Trial-level speed / angular velocity stats."""
    kin = kinematics_between(db, experiment_name, onset - pd.Timedelta(seconds=BASELINE_S),
                             onset + pd.Timedelta(seconds=response_s))
    if kin is None:
        return {**base, "tracked_fraction": 0.0}
    t = to_seconds(kin["time"].values, onset)
    speed = kin["speed"].values
    ahv = np.abs(kin["angular_head_velocity"].values)
    resp = (t >= 0) & (t <= response_s)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else np.nan
    row = {**base, "tracked_fraction": min(1.0, np.isfinite(speed[resp]).sum() * dt / response_s) if resp.any() else 0.0}
    row["baseline_speed"] = _nanmean(speed[(t < 0) & (t >= -BASELINE_S)])
    row["peak_speed"], row["peak_speed_latency_s"] = _peak(t[resp], speed[resp])
    row["peak_angular_velocity"], row["peak_angular_velocity_latency_s"] = _peak(t[resp], ahv[resp])
    return row


def compute_escape_stats(db, experiments, success_s=SUCCESS_S, response_s=RESPONSE_S, sound_names=None):
    """(trials, landmarks, frames) DataFrames for every sound stimulus of `experiments` (see module docstring).

    sound_names: keep only these stimuli (None = all). A chunk whose stored file can't be read is skipped with a
    warning and its trial gets an 'error' entry.
    """
    trials, landmarks, frames = [], [], []
    for exp in [experiments] if isinstance(experiments, str) else experiments:
        events = sound_events(db, exp)
        if sound_names is not None:
            events = events[events["sound_name"].isin(sound_names)]
        objects = _objects(db, exp)
        print(f"{exp}: {len(events)} stimuli")
        for stim in events.itertuples():
            onset = pd.Timestamp(stim.stim_onset)
            present = _present(objects, onset)
            base = _trial_base(exp, stim, present)
            try:
                trials.append(_trial_stats(db, exp, onset, base, response_s))
                for obj in present.itertuples():
                    row, fr = _landmark_stats(db, exp, onset, obj, base, success_s, response_s)
                    landmarks.append(row)
                    if fr is not None and len(fr):
                        frames.append(fr)
            except OSError as e:
                warnings.warn(f"{exp} {onset}: {e}")
                trials.append({**base, "error": str(e)})
    trials = pd.DataFrame(trials)
    landmarks = pd.DataFrame(landmarks)
    frames = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return trials, landmarks, frames


def keep_tracked(trials, landmarks, frames, min_tracked=0.8):
    """Drop stimuli whose response window is tracked for less than `min_tracked` (fraction of frames)."""
    good = trials.loc[trials["tracked_fraction"] >= min_tracked, TRIAL_KEY]
    keep = lambda df: df.merge(good, on=TRIAL_KEY) if len(df) else df  # noqa: E731
    return keep(trials), keep(landmarks), keep(frames)


# ---------------------------------------------------------------------------------------------------------------
# summaries


def _wilson(k, n, z=1.96):
    """Wilson 95% interval of a proportion k/n."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - half, centre + half


def success_rate(landmarks, by=("landmark_identity", "light_condition"), exclude_inside=True):
    """Reached fraction per group with Wilson 95% CI. exclude_inside drops trials starting inside the landmark
    (or untracked at onset), for which reaching it means nothing."""
    d = landmarks[landmarks["reached"].notna()]
    if exclude_inside:
        d = d[d["inside_at_onset"].eq(False)]
    out = d.groupby(list(by))["reached"].agg(n="size", n_reached="sum").reset_index()
    out["rate"] = out["n_reached"] / out["n"]
    out["ci_low"], out["ci_high"] = _wilson(out["n_reached"], out["n"])
    return out


def alignment_profile(frames, bins=np.arange(0, 101, 10), by="landmark_identity", hue="light_condition",
                      distance="distance_to_centre"):
    """Heading alignment vs current distance to the landmark: each escape is averaged within distance bins first,
    then mean +- SEM across escapes per (by, hue, bin)."""
    if frames.empty:
        return pd.DataFrame()
    d = frames.assign(bin=pd.cut(frames[distance], bins))
    per_trial = d.groupby([by, hue] + LANDMARK_KEY + ["bin"], observed=True)["alignment"].mean().reset_index()
    out = per_trial.groupby([by, hue, "bin"], observed=True)["alignment"].agg(["mean", "sem", "count"]).reset_index()
    out["distance"] = out["bin"].apply(lambda b: b.mid).astype(float)
    return out


# ---------------------------------------------------------------------------------------------------------------
# plots


def _levels(values, order=None):
    present = [v for v in pd.unique(pd.Series(values).dropna())]
    if order:
        return [o for o in order if o in present] + sorted((v for v in present if v not in order), key=str)
    return sorted(present, key=str)


def _colours(levels):
    tab = plt.get_cmap("tab10")
    return {h: LIGHT_COLOURS.get(h, tab(i % 10)) for i, h in enumerate(levels)}


def _offsets(n, width=0.8):
    step = width / max(n, 1)
    return (np.arange(n) - (n - 1) / 2) * step, step


def plot_success_rate(landmarks, by="landmark_identity", hue="light_condition", ax=None, exclude_inside=True):
    """Bars of reached fraction (Wilson 95% CI) per `by` level, split by `hue`; n above each bar."""
    ax = ax or plt.gca()
    rates = success_rate(landmarks, by=(by, hue), exclude_inside=exclude_inside)
    cats, hues = _levels(rates[by]), _levels(rates[hue], LIGHT_ORDER)
    colours, (offs, step) = _colours(hues), _offsets(len(hues))
    for off, h in zip(offs, hues):
        r = rates[rates[hue] == h].set_index(by).reindex(cats)
        x = np.arange(len(cats)) + off
        ax.bar(x, r["rate"], width=step * 0.9, color=colours[h], label=h)
        ax.errorbar(x, r["rate"], yerr=[r["rate"] - r["ci_low"], r["ci_high"] - r["rate"]], fmt="none", ecolor="0.4")
        for xi, n, hi in zip(x, r["n"], r["ci_high"]):
            if pd.notna(n):
                ax.text(xi, hi + 0.02, f"n={int(n)}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(cats)), cats)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("reached within window")
    ax.legend(frameon=False)
    return ax


def plot_by_condition(df, metric, by="landmark_set", hue="light_condition", ax=None, ylabel=None, seed=0):
    """Points per trial plus mean +- SEM per (by, hue)."""
    ax = ax or plt.gca()
    d = df[df[metric].notna()]
    cats, hues = _levels(d[by]), _levels(d[hue], LIGHT_ORDER)
    colours, (offs, step) = _colours(hues), _offsets(len(hues))
    rng = np.random.default_rng(seed)
    for off, h in zip(offs, hues):
        label = h
        for i, c in enumerate(cats):
            y = d.loc[(d[by] == c) & (d[hue] == h), metric].to_numpy(float)
            if not y.size:
                continue
            x = i + off
            ax.scatter(x + rng.uniform(-step * 0.25, step * 0.25, y.size), y, s=12, color=colours[h], alpha=0.5,
                       label=label)
            label = None
            sem = y.std(ddof=1) / np.sqrt(y.size) if y.size > 1 else 0
            ax.errorbar(x, y.mean(), yerr=sem, fmt="_", color="k", markersize=14, capsize=3, zorder=3)
    ax.set_xticks(np.arange(len(cats)), cats)
    ax.set_ylabel(ylabel or metric)
    ax.legend(frameon=False)
    return ax


def plot_directness_vs_distance(landmarks, metric="heading_alignment", distance="distance_to_centre_at_onset",
                                by="landmark_identity", hue="light_condition", bins=6, exclude_inside=True,
                                axes=None):
    """One panel per `by` level: `metric` per escape vs distance to the landmark at onset, coloured by `hue`, with
    mean +- SEM per distance bin (`bins`: count or edges)."""
    d = landmarks[landmarks[metric].notna() & landmarks[distance].notna()]
    if exclude_inside:
        d = d[d["inside_at_onset"].eq(False)]
    cats, hues = _levels(d[by]), _levels(d[hue], LIGHT_ORDER)
    colours = _colours(hues)
    if axes is None:
        _, axes = plt.subplots(1, max(len(cats), 1), figsize=(4.5 * max(len(cats), 1), 3.5), sharey=True,
                               squeeze=False)
        axes = axes.ravel()
    for ax, c in zip(axes, cats):
        x = d.loc[d[by] == c, distance]
        edges = np.linspace(x.min(), x.max(), bins + 1) if np.isscalar(bins) else np.asarray(bins)
        for h in hues:
            g = d[(d[by] == c) & (d[hue] == h)]
            ax.scatter(g[distance], g[metric], s=14, color=colours[h], alpha=0.5, label=h)
            binned = g.groupby(pd.cut(g[distance], edges, include_lowest=True), observed=True)[metric].agg(["mean", "sem"])
            ax.errorbar([b.mid for b in binned.index], binned["mean"], yerr=binned["sem"].fillna(0), color=colours[h],
                        lw=2, capsize=3)
        ax.set_title(c)
        ax.set_xlabel(distance.replace("_", " ") + " (cm)")
        if metric in ("heading_alignment", "path_efficiency"):
            ax.axhline(0, color="0.7", lw=0.8)
    axes[0].set_ylabel(metric.replace("_", " "))
    axes[0].legend(frameon=False)
    return axes


def plot_alignment_profile(frames, bins=np.arange(0, 101, 10), by="landmark_identity", hue="light_condition",
                           distance="distance_to_centre", axes=None):
    """One panel per `by` level: heading alignment vs current distance to the landmark during escapes
    (see alignment_profile)."""
    prof = alignment_profile(frames, bins=bins, by=by, hue=hue, distance=distance)
    if prof.empty:
        return axes
    cats, hues = _levels(prof[by]), _levels(prof[hue], LIGHT_ORDER)
    colours = _colours(hues)
    if axes is None:
        _, axes = plt.subplots(1, len(cats), figsize=(4.5 * len(cats), 3.5), sharey=True, squeeze=False)
        axes = axes.ravel()
    for ax, c in zip(axes, cats):
        for h in hues:
            p = prof[(prof[by] == c) & (prof[hue] == h)]
            ax.errorbar(p["distance"], p["mean"], yerr=p["sem"].fillna(0), color=colours[h], lw=2, capsize=3,
                        marker="o", ms=3, label=h)
        ax.axhline(0, color="0.7", lw=0.8)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(c)
        ax.set_xlabel(distance.replace("_", " ") + " (cm)")
    axes[0].set_ylabel("heading alignment (cos)")
    axes[0].legend(frameon=False)
    return axes
