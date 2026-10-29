
# --------------------------------------------------------------------------
# 7. Confirmatory tests
# --------------------------------------------------------------------------
#
# Andersson et al., 2021 use two confirmatory criteria on top of Bayesian
# field detection (see 'Definition of OV cells' and 'Firing rate inside a
# circular ROI' in Methods):
#
#   (a) "Pre-selection criterion for new fields" — the Bayesian algorithm is
#       run on both the 'Empty Box' (no-object) and 'Object' trials
#       separately, and fields are matched between the two by centre
#       distance (< 2 cm = same field). The cell must have at least one new
#       field in the 'Object' trial that wasn't already present in the
#       'Empty Box' trial. Given you already have `infer_bayesian_fields`
#       for both trials, this reduces to comparing the two fields lists by
#       distance — not implemented as a separate function here since it's a
#       direct reuse of what you already have; ask if you'd like it as a
#       named helper.
#
#   (b) "Firing rate inside a circular ROI" — implemented below as
#       `compute_roi_firing_rate` / `confirm_field_across_epochs`: take the
#       field's vector coordinates (field - object, from the reference
#       trial where it was detected), transfer that vector onto each other
#       epoch's own object location, and compare the firing rate in a
#       15 cm-radius circle there across epochs. A true OV field gives a
#       similar rate in every epoch.
from typing import Sequence
from spatial_score import SpatialContext


def compute_roi_firing_rate(
    spike_times: np.ndarray,
    spatial_context: SpatialContext,
    center_x: float,
    center_y: float,
    radius: float = 15.0,
) -> dict:
    """Firing rate (Hz) inside a circular ROI of `radius` (15 cm in
    Andersson et al., 2021) centred at (center_x, center_y):
    n_spikes_in_roi / time_spent_in_roi.
 
    This is the paper's general-purpose "measure (1)" of OV responsiveness
    (also used directly to compare responses across object variants, not
    just for cross-epoch confirmation) — `confirm_field_across_epochs`
    below just calls this once per epoch at the vector-transferred ROI centre.
    """
    dx = spatial_context.smoothed_x - center_x
    dy = spatial_context.smoothed_y - center_y
    in_roi = (dx**2 + dy**2) < radius**2
 
    dt = np.diff(spatial_context.pos_t)
    dt = np.append(dt, dt[-1] if len(dt) else 0.0)
    time_in_roi = float(dt[in_roi].sum())
 
    idx = match_spikes_to_position(spike_times, spatial_context.pos_t)
    n_spikes_in_roi = int(np.sum(in_roi[idx]))
 
    rate_hz = n_spikes_in_roi / time_in_roi if time_in_roi > 0 else np.nan
    return {"n_spikes": n_spikes_in_roi, "time_s": time_in_roi, "rate_hz": rate_hz}
 
 
def confirm_field_across_epochs(
    field_x: float,
    field_y: float,
    reference_object_xy: tuple[float, float],
    spike_times_per_epoch: Sequence[np.ndarray],
    spatial_contexts_per_epoch: Sequence[SpatialContext],
    object_xy_per_epoch: Sequence[tuple[float, float]],
    radius: float = 15.0,
) -> dict:
    """Confirm a Bayesian-inferred field by checking whether its ROI firing
    rate is consistent across different object-position epochs (Andersson
    et al., 2021):
 
    1. From the field's location in the reference trial (where it was
       originally detected via `infer_bayesian_fields`) and that trial's
       object location, compute the object-relative "vector coordinates":
       vector = (field_x, field_y) - reference_object_xy.
    2. For each epoch, transfer that vector onto the epoch's own object
       location to get an ROI centre: roi_center = epoch_object_xy + vector.
    3. Compute the firing rate inside a `radius`-cm circle (15 cm in the
       paper) around that ROI centre: n_spikes_in_roi / time_in_roi.
 
    A true object-vector field gives a similar firing rate across all
    epochs, regardless of where the object actually was in each one.
    Include the reference epoch itself in the input lists if you want its
    rate in the comparison too.
    """
    vector_x = field_x - reference_object_xy[0]
    vector_y = field_y - reference_object_xy[1]
 
    roi_centers = []
    rates = []
    for spikes, ctx, (obj_x, obj_y) in zip(spike_times_per_epoch, spatial_contexts_per_epoch, object_xy_per_epoch):
        center_x = obj_x + vector_x
        center_y = obj_y + vector_y
        result = compute_roi_firing_rate(spikes, ctx, center_x, center_y, radius=radius)
        roi_centers.append((center_x, center_y))
        rates.append(result["rate_hz"])
 
    rates = np.array(rates, dtype=float)
    mean_rate = float(np.nanmean(rates))
    return {
        "vector": (vector_x, vector_y),
        "roi_centers": roi_centers,
        "firing_rates_hz": rates,
        "mean_rate_hz": mean_rate,
        "std_rate_hz": float(np.nanstd(rates)),
        "cv": float(np.nanstd(rates) / mean_rate) if mean_rate > 0 else np.nan,
    }
