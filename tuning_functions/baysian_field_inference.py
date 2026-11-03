'''
Bayesian field inference for object-vector cells like in Andersson et al., 2021.
This is the first method used to find the object-vector cells in Andersson et al., 2021. So that the feilds could be found even with lower firing rate and in teh presence of background noise.

the principle of the bayesian framework for field detection is calculating the probability distribution of the firing fields (influenced by the non-zero floor firing rate of the cells across the environmet).
then the firing fields are inferred by by finding peaks in the probability distribution and then testing whether these fields are present in the no-object trians and if they are moving together with the object in the object trials.
The goal is to find the probability distribution of cell's firing field across many loactions. 
P(field_x_y | spikes) = P(spikes | field_x_y) * P(field_x_y) / P(spikes)

The steps described in the paper were:
-   All discretised position bins in the environmet can be represented as pos=[(pos1), (pos2), ... , (posn)]=[(x1,y1), (x2,y2), ... , (xn,yn)] and the spike data represented as D=[(d1), (d2), ... , (dn)]=[(x1^spikes), (x2^spikes), ... , (xn^spikes)], where where the first column represents the x-coordinate at which each spike occurred and the second column represents the y-coordinate. 
    To this spike data a selector function is applied that picks out a subset of all spikes, i.e., the function will select spikes that occurred in a circle (of radius r) centred around pos1=(x1, y1) for the first iteration of the algorithm.
    This produces a reduced spike matrix \(\^{\mathbf{D}}\)=[(\(\^{\mathbf{d}}\)s), ...,(\(\^{\mathbf{d}}\)s+m)], where \(\^{\mathbf{d}}\)i = di for all such that sqrt((di - pos1)(di-pos1)T) < r.
-   Using the circle around pos1 for the first iteration of the algorithm, the likelihood is calculated as L(pos1) = (b + exp^(-(\(\^{\mathbf{d}}\)s - pos1)*Σ⁻¹/2*(\(\^{\mathbf{d}}\)s - pos1)T))*(b + exp^(-(\(\^{\mathbf{d}}\)s+1 - pos1)*Σ⁻¹/2*(\(\^{\mathbf{d}}\)s+1 - pos1)T))*...*(b + exp^(-(\(\^{\mathbf{d}}\)s+m - pos1)*Σ⁻¹/2*(\(\^{\mathbf{d}}\)s+m - pos1)T))
    , where b=1.1 is a constant that implements the uniform non-zero floor, T denotes the transpose and is the inverse of the covariance matrix, which was the identity matrix. In the paper they mention that in practive they calculated the log likelihood log(L(pos1)), evaluated it as exp(log(L(pos1)))-max(log(L(pos1))) to avoid numerical underflow, yielding the same result as L(pos1) but with better numerical stability.
    The algorithm is ran for every discretised position bin in the environment, yielding a likelihood map of the entire environment.
-   As prior, a Gaussian centred at the object location is chosen, so for pos1 the prior probability is P(pos1) = exp^(-((pos1 - pos_object)*Λ/2*(pos1 - pos_object)T)), where Λ=400*((1,0), (0,1)).
- The field is then extracted from the probability distribution by finding the local maximum field_x_y=argmax(P(field_x_y | D)). To account for multiple fields, the 50 probability values that maximised the posterior are foundand sorted in descending orde
- To remove close neighbours of these multiple fields, the algorithm then removes the probability values that are within 10cm of a field using M_i_j = d(field_i, field_j)=swrt((field_i - field_j)(field_i - field_j)T) < 10.
- If a probability value was larger than all its neighbours, that probability value (and the associated x, y coordinates) was taken as an estimated field position.

The point of having the two field detection algorithms is that the bayesian framework is more sensitive to low firing rate cells, but it is also more prone to false positives. The field novelty test is more conservative and is used to confirm the results of the bayesian framework;
however, it suffers from the reliability of detecting fields closer to the borders as animals inherently cannot explore the boundaries with as much bearing sampling. 
'''

"""
bayesian_field_inference.py
============================
 
Bayesian field inference for object-vector cells (Andersson et al., 2021).
 
This is the *first* of the two field-detection methods used in that paper:
a Bayesian framework that can find fields even at low firing rates and in
the presence of background (floor) firing, by computing a full posterior
probability distribution over candidate field locations rather than
thresholding a rate map directly. The second method (a more conservative "ov_score" cross-epoch correlation test)
is then used to *confirm* candidates found here — the Bayesian method is more sensitive but more prone to false
positives; the confirmatory test is more conservative but less reliable
near the arena borders, where sampling of all distances/bearings is
inherently sparser.
 
Builds on `spatial_score.SpatialContext` for the position/bin machinery
(smoothed trace, bin edges) rather than re-deriving them.
 
Algorithm
---------
Candidate field locations are the environment's discretised position bins,
pos = [(x1,y1), ..., (xn,yn)] — here, the bin centres of the
`SpatialContext`'s Cartesian grid. Spike data D = [(x1_spike, y1_spike), ...]
are the continuous (x, y) positions at each spike time.
 
1.  **Selector + likelihood.** For each candidate bin pos_i, a circular
    selector picks out the spikes within radius `r` of pos_i. The
    likelihood of the field being centred at pos_i is the product, over
    those selected spikes d_j, of:
 
        b + exp(-0.5 * (d_j - pos_i) @ Sigma^-1 @ (d_j - pos_i)^T)
 
    with b = 1.1 (the uniform non-zero floor) and Sigma^-1 = inverse of the covariance matrix, 
    which was the identity matrix. In practice this is computed as a log-likelihood (sum of logs, not a
    product of raw terms) and then rescaled as
    exp(log L(pos_i) - max_i log L(pos_i)) for numerical stability — this
    preserves the relative shape of L across bins without over/underflow.
 
2.  **Prior.** A Gaussian centred at the object location:
 
        P(pos_i) = exp(-0.5 * (pos_i - pos_object) @ Lambda @ (pos_i - pos_object)^T)
 
    with Lambda = 400 * I. I.e., the conjugate distribution of the likelihood, which is also Gaussian, is used as the prior.
    This is the property of Gaussian distriutions: Gaussiands are conjugate to themselves, so the posterior is also Gaussian.
 
3.  **Posterior.** P(pos_i | D) ∝ (relative) likelihood x prior, normalised
    to sum to 1 across all candidate bins (P(D) is just the normalising
    constant, constant across bins, so doesn't affect peak-finding).
 
4.  **Field extraction.** The 50 posterior values that maximise P(pos_i | D)
    are found and sorted descending. Values within 10 cm of an
    already-accepted, higher-ranked field are dropped (near-duplicate
    peaks). A remaining candidate is only kept as an estimated field
    position if it's also a local maximum of the posterior map (>= all its
    immediate grid neighbours).
 
Confirmatory tests
-------------------
Andersson et al., 2021 confirm Bayesian-detected fields with (a) a
new-field check against a no-object trial (run field detection on both,
match fields by <2cm centre distance) and (b) an ROI firing-rate
consistency check across object-position epochs — see section 7 below
(`compute_roi_firing_rate` / `confirm_field_across_epochs`) for the latter,
implemented to match the paper's Methods exactly.
 
Conventions
-----------
- Position is taken from a `spatial_score.SpatialContext`.
- `radius` (selector radius, 15 cm), `field_bin_size` (evaluation grid,
  1 cm — independent of `spatial_context`'s own, typically coarser,
  rate-map bins), `floor` (b=1.1), and `lambda_scale` (Lambda=400*I, in the
  prior's *inverse*) all default to the paper's values. `covariance`
  (Sigma) defaults to identity but is exposed as an override.
"""
 
from dataclasses import dataclass
from typing import Optional, Sequence
 
import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
from tqdm import tqdm

from tuning_functions.spatial_score import SpatialContext, match_spikes_to_position

# --------------------------------------------------------------------------
# 1. Candidate bin centres + continuous spike positions
# --------------------------------------------------------------------------
 
def spatial_context_bin_centers(spatial_context: SpatialContext) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) bin-centre coordinate grids for every Cartesian bin in
    `spatial_context.bins` — the discretised candidate field locations,
    reusing the same discretisation as the rest of the pipeline rather than
    defining a separate grid. Shapes match `spatial_context.occupancy_map`
    (n_bins_y, n_bins_x)."""
    bins = spatial_context.bins
    x_centers = (bins.x_edges[:-1] + bins.x_edges[1:]) / 2.0
    y_centers = (bins.y_edges[:-1] + bins.y_edges[1:]) / 2.0
    xx, yy = np.meshgrid(x_centers, y_centers, indexing="xy")
    return xx, yy

def bayesian_field_grid(
    spatial_context: SpatialContext,
    bin_size: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) bin-centre coordinate grids for the Bayesian field-detection
    algorithm, at `bin_size` (1 cm in Andersson et al., 2021) — deliberately
    finer than `spatial_context`'s own rate-map bins (2 cm in the paper, but
    whatever `bin_size` your `SpatialContext` was built with), since
    field-localisation precision and the 10cm-separation/local-max peak
    criteria assume this finer grid. Spans the same x/y range as
    `spatial_context.bins`, independent of that grid's own resolution.
    """
    x_edges = spatial_context.bins.x_edges
    y_edges = spatial_context.bins.y_edges
    x_min, x_max = x_edges[0], x_edges[-1]
    y_min, y_max = y_edges[0], y_edges[-1]
 
    n_x = max(1, int(np.round((x_max - x_min) / bin_size)))
    n_y = max(1, int(np.round((y_max - y_min) / bin_size)))
    x_centers = x_min + (np.arange(n_x) + 0.5) * bin_size
    y_centers = y_min + (np.arange(n_y) + 0.5) * bin_size
 
    xx, yy = np.meshgrid(x_centers, y_centers, indexing="xy")
    return xx, yy

def spike_positions(spike_times: np.ndarray, spatial_context: SpatialContext) -> np.ndarray:
    """(n_spikes, 2) array of *continuous* (x, y) positions at each spike time
    (nearest-neighbour matched to the smoothed trace) — the spike data D. 
    """
    idx = match_spikes_to_position(spike_times, spatial_context.pos_t)
    x = spatial_context.smoothed_x[idx]
    y = spatial_context.smoothed_y[idx]
    return np.column_stack([x, y])

# --------------------------------------------------------------------------
# 2. Likelihood map
# --------------------------------------------------------------------------
 
def _neighbor_lists(spike_xy: np.ndarray, query_points: np.ndarray, radius: float) -> list:
    """For each query point, indices of spike_xy within Euclidean `radius`
    (the paper's circular selector function)."""
    if len(spike_xy) == 0:
        return [[] for _ in range(len(query_points))]
    tree = cKDTree(spike_xy)
    return tree.query_ball_point(query_points, r=radius)
 
 
def _log_likelihood_from_neighbors(
    spike_xy: np.ndarray,
    query_point: np.ndarray,
    neighbor_idx: Sequence[int],
    floor: float,
    precision: np.ndarray,
) -> float:
    """Per-spike term:  b + exp(-0.5 * (d_hat - pos) @ Sigma^-1 @ (d_hat - pos)^T). 
    `precision` = Sigma^-1.
    The function uses einsum for computationally efficient way of calculating 
    np.array([d_hat_i @ precision @ d_hat_i for d_hat_i in d_hat]) - for individual spikes.

    Returns log-likelihood for the query point, given the selected spikes.
    If no spikes are within `radius`, returns 0.0 (empty product = 1 -> log = 0, no local evidence either way).
    """
    if len(neighbor_idx) == 0:
        return 0.0  # empty product = 1 -> log = 0 (no local evidence either way)
    d = spike_xy[neighbor_idx] - query_point
    maha_sq = np.einsum("ij,jk,ik->i", d, precision, d)
    terms = floor + np.exp(-0.5 * maha_sq)
    return float(np.sum(np.log(terms)))
 
 
def _kernel_sum_map(
    points_xy: np.ndarray,
    weights: Optional[np.ndarray],
    xx: np.ndarray,
    yy: np.ndarray,
    radius: float,
    floor: float,
    precision: np.ndarray,
    upsample: int = 3,
) -> np.ndarray:
    """sum_j w_j * log(b + exp(-0.5 * (p_j - pos) @ Sigma^-1 @ (p_j - pos)^T)) over the points within `radius` of
    each grid point pos, as one FFT convolution: the points are histogrammed on a grid `upsample` times finer than
    xx/yy (odd, so each grid point is a fine-cell centre) and convolved with the per-point term. Equal to the
    point-by-point sum up to moving each point to its fine-cell centre (<= half a fine cell, 1/6 cm by default)."""
    if upsample % 2 != 1:
        raise ValueError("upsample must be odd")
    step = float(xx[0, 1] - xx[0, 0]) if xx.shape[1] > 1 else float(yy[1, 0] - yy[0, 0])
    h = step / upsample
    x0, y0 = xx[0, 0] - step / 2, yy[0, 0] - step / 2
    ny, nx = xx.shape[0] * upsample, xx.shape[1] * upsample
    hist = np.histogram2d(points_xy[:, 1], points_xy[:, 0], bins=[ny, nx],
                          range=[[y0, y0 + ny * h], [x0, x0 + nx * h]], weights=weights)[0]
    m = int(np.ceil(radius / h))
    ox, oy = np.meshgrid(np.arange(-m, m + 1) * h, np.arange(-m, m + 1) * h, indexing="xy")
    d = np.stack([ox, oy], axis=-1)
    maha_sq = np.einsum("...i,ij,...j->...", d, precision, d)
    kernel = np.where(ox**2 + oy**2 < radius**2, np.log(floor + np.exp(-0.5 * maha_sq)), 0.0)
    total = fftconvolve(hist, kernel, mode="same")   # symmetric kernel: convolution = correlation
    return total[upsample // 2::upsample, upsample // 2::upsample]


def compute_likelihood_map(
    spike_xy: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    radius: float,
    floor: float = 1.1,
    covariance: Optional[np.ndarray] = None,
    frame_xy: Optional[np.ndarray] = None,
    frame_dt: Optional[np.ndarray] = None,
    method: str = "fft",
) -> dict:
    """Log-likelihood map (and its numerically-stable relative-likelihood)
    that the firing field is centred at each candidate bin.

    method "fft" (default) evaluates the paper's sum for every grid point at once (_kernel_sum_map); "exact" is the
    original per-grid-point loop (slow: one Python call per bin; kept as the reference).

    Occupancy correction (frame_xy = (n_frames, 2) positions, frame_dt = their durations): the paper's likelihood
    sums over spikes only, so it is highest where the animal spent most time, whatever the cell's tuning. With frames
    given, 'log_likelihood_corrected' also subtracts what a cell firing at its mean rate r everywhere would add:
    log L(pos) - r * sum_frames dt * log(b + exp(-0.5 * (frame - pos) @ Sigma^-1 @ (frame - pos)^T)), i.e. the
    excess of spikes near pos over what the time spent there predicts; its relative map is
    'relative_likelihood_corrected'.

    Returns dict with 'log_likelihood' (raw, same shape as xx/yy) and
    'relative_likelihood' = exp(log_likelihood - log_likelihood.max()) (+ the corrected pair if frames are given).
    """
    precision = np.eye(2) if covariance is None else np.linalg.inv(np.asarray(covariance, dtype=float))
    grid_shape = xx.shape
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    def kernel_sum(points, weights):
        if len(points) == 0:
            return np.zeros(grid_shape)
        if method == "fft":
            return _kernel_sum_map(points, weights, xx, yy, radius, floor, precision)
        neighbor_lists = _neighbor_lists(points, grid_points, radius)
        w = np.ones(len(points)) if weights is None else np.asarray(weights, dtype=float)
        return np.array([
            float(np.sum(w[idx] * np.log(floor + np.exp(-0.5 * np.einsum(
                "ij,jk,ik->i", points[idx] - grid_points[i], precision, points[idx] - grid_points[i])))))
            if len(idx) else 0.0
            for i, idx in enumerate(neighbor_lists)
        ]).reshape(grid_shape)

    log_likelihood = kernel_sum(np.asarray(spike_xy, dtype=float).reshape(-1, 2), None)
    out = {"log_likelihood": log_likelihood,
           "relative_likelihood": np.exp(log_likelihood - np.nanmax(log_likelihood))}
    if frame_xy is not None:
        frame_dt = np.asarray(frame_dt, dtype=float)
        mean_rate = len(spike_xy) / frame_dt.sum() if frame_dt.sum() > 0 else 0.0
        corrected = log_likelihood - mean_rate * kernel_sum(np.asarray(frame_xy, dtype=float), frame_dt)
        out["log_likelihood_corrected"] = corrected
        out["relative_likelihood_corrected"] = np.exp(corrected - np.nanmax(corrected))
    return out

# --------------------------------------------------------------------------
# 3. Prior
# --------------------------------------------------------------------------
 
def compute_prior_map(
    xx: np.ndarray,
    yy: np.ndarray,
    obj_x: float,
    obj_y: float,
    lambda_scale: float = 400.0,
) -> np.ndarray:
    """Gaussian prior centred at the object location:
 
    P(pos_i) = exp(-0.5 * (pos_i - pos_object) @ Lambda^-1 @ (pos_i - pos_object)^T)
    Given the Lambda = lambda_scale * I, precision = 1/Lambda, this simplifies to:
    np.exp(-0.5 * precision * (x_of_(pos_i - pos_object)**2 + y_of_(pos_i - pos_object)**2))

    with Lambda = lambda_scale * I (400 in Andersson et al., 2021). Note
    it's Lambda's *inverse* that appears in the exponent, so this is a WIDE
    Gaussian, not a narrow one: precision = 1/lambda_scale, variance =
    lambda_scale (400 cm^2 -> ~20 cm s.d. per axis for the paper's default).
    This value was chosen to match the empirically observed distribution of
    OV field distances from the object (Hoydal et al., 2019) — the prior
    mildly favours near-object locations without ruling out fields tens of
    cm away.

    TODO: refactor to use the same distance units throughout.
    """
    precision = 1.0 / lambda_scale
    dx = xx - obj_x
    dy = yy - obj_y
    return np.exp(-0.5 * precision * (dx**2 + dy**2))

# --------------------------------------------------------------------------
# 4. Posterior
# --------------------------------------------------------------------------
 
def compute_posterior_map(
    relative_likelihood: np.ndarray,
    prior_map: np.ndarray,
    normalize: bool = False,
) -> np.ndarray:
    """Posterior P(field_x_y | D) ~= (relative) likelihood x prior. 
    P(spikes) is a constant across bins, so it's absorbed into the normalisation
    (posterior made to sum to 1 across all candidate bins) rather than
    computed explicitly."""
    posterior = relative_likelihood * prior_map
    if normalize:
        total = posterior.sum()
        if total > 0:
            posterior = posterior / total
    return posterior

# --------------------------------------------------------------------------
# 5. Peak field extraction
# --------------------------------------------------------------------------
 
@dataclass
class BayesianField:
    x: float
    y: float
    posterior: float
    row: int
    col: int
 
 
def find_bayesian_fields(
    posterior_map: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    n_candidates: int = 50,
    min_separation: float = 10.0,
    require_local_max: bool = True,
) -> list[BayesianField]:
    """Extract candidate firing-field locations from a posterior map.
 
    1. Take the top `n_candidates` (50 in Andersson et al., 2021) posterior values,
       sorted descending.
    2. Walk them in descending order, keeping a candidate only if it's more
       than `min_separation` (10 cm in the paper) from every field already
       accepted — removes near-duplicate peaks belonging to the same field.
    3. If `require_local_max`, additionally require the candidate to be a
       local maximum of the posterior map (>= all 8 immediate grid
       neighbours) — rejects points on the flank of a stronger, more
       distant peak rather than a true peak themselves.
 
    Returns fields sorted by posterior value, descending.
    """
    flat = posterior_map.ravel()
    k = min(n_candidates, flat.size)
    top_idx = np.argpartition(flat, -k)[-k:]
    top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
 
    if require_local_max:
        local_max_flat = (maximum_filter(posterior_map, size=3, mode="nearest") == posterior_map).ravel()
    else:
        local_max_flat = None
 
    accepted: list[BayesianField] = []
    accepted_xy: list[tuple[float, float]] = []
    for idx in top_idx:
        if require_local_max and not local_max_flat[idx]:
            continue
        row, col = np.unravel_index(idx, posterior_map.shape)
        x, y = float(xx[row, col]), float(yy[row, col])
        if accepted_xy:
            ax = np.array([p[0] for p in accepted_xy])
            ay = np.array([p[1] for p in accepted_xy])
            if np.any(np.hypot(ax - x, ay - y) < min_separation):
                continue
        accepted.append(BayesianField(x=x, y=y, posterior=float(flat[idx]), row=int(row), col=int(col)))
        accepted_xy.append((x, y))
 
    return accepted

# --------------------------------------------------------------------------
# 6. Top-level convenience wrapper
# --------------------------------------------------------------------------
 
def infer_bayesian_field_for_a_cell(
    spike_times: np.ndarray,
    spatial_context: SpatialContext,
    obj_x: float,
    obj_y: float,
    radius: float = 15.0,
    field_bin_size: float = 1.0,
    floor: float = 1.1,
    lambda_scale: float = 400.0,
    covariance: Optional[np.ndarray] = None,
    n_candidates: int = 50,
    min_separation: float = 10.0,
) -> dict:
    """Full Bayesian field-inference pipeline for one neuron in one epoch:
    likelihood map -> prior -> posterior -> extracted fields.
 
    `radius` (selector radius) defaults to 15 cm and `field_bin_size`
    (evaluation grid) to 1 cm, both as specified in Andersson et al., 2021 —
    note `field_bin_size` is independent of `spatial_context`'s own
    (typically coarser) rate-map bin size.
    """
    xx, yy = bayesian_field_grid(spatial_context, bin_size=field_bin_size)
    spikes_xy = spike_positions(spike_times, spatial_context)
 
    likelihood = compute_likelihood_map(spikes_xy, xx, yy, radius=radius, floor=floor, covariance=covariance)
    prior_map = compute_prior_map(xx, yy, obj_x, obj_y, lambda_scale=lambda_scale)
    posterior_map = compute_posterior_map(likelihood["relative_likelihood"], prior_map)
    fields = find_bayesian_fields(posterior_map, xx, yy, n_candidates=n_candidates, min_separation=min_separation)
 
    return {
        "xx": xx,
        "yy": yy,
        "log_likelihood_map": likelihood["log_likelihood"],
        "relative_likelihood_map": likelihood["relative_likelihood"],
        "prior_map": prior_map,
        "posterior_map": posterior_map,
        "fields": fields,
    }
 
 
def infer_bayesian_fields_across_population(
    spike_times_list: Sequence[np.ndarray],
    spatial_context: SpatialContext,
    obj_x: float,
    obj_y: float,
    radius: float = 15.0,
    field_bin_size: float = 1.0,
    floor: float = 1.1,
    lambda_scale: float = 400.0,
    covariance: Optional[np.ndarray] = None,
    n_candidates: int = 50,
    min_separation: float = 10.0,
) -> list[dict]:
    """Run `infer_bayesian_fields` across multiple cells sharing one epoch's
    `spatial_context` and object location. The prior (which only depends on
    the object location, not the cell) is computed once and reused across
    all cells, matching the "prepare shared context once" pattern used
    throughout this pipeline.
    TODO: instead of processing epocks individually, index them at a higher level and pass it to these function. They will be shared across different methdos. 
    """
    xx, yy = bayesian_field_grid(spatial_context, bin_size=field_bin_size)
    prior_map = compute_prior_map(xx, yy, obj_x, obj_y, lambda_scale=lambda_scale)
 
    results = []
    for spike_times in tqdm(spike_times_list, desc="Bayesian field inference", unit="cell"):
        spikes_xy = spike_positions(spike_times, spatial_context)
        likelihood = compute_likelihood_map(spikes_xy, xx, yy, radius=radius, floor=floor, covariance=covariance)
        posterior_map = compute_posterior_map(likelihood["relative_likelihood"], prior_map)
        fields = find_bayesian_fields(posterior_map, xx, yy, n_candidates=n_candidates, min_separation=min_separation)
        results.append({
            "log_likelihood_map": likelihood["log_likelihood"],
            "relative_likelihood_map": likelihood["relative_likelihood"],
            "posterior_map": posterior_map,
            "fields": fields,
        })
    return results
 
 
