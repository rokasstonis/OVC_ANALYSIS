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
 
    with b = 1.1 (the uniform non-zero floor) and Sigma = identity by
    default (so the Mahalanobis term is just squared Euclidean distance).
    In practice this is computed as a log-likelihood (sum of logs, not a
    product of raw terms) and then rescaled as
    exp(log L(pos_i) - max_i log L(pos_i)) for numerical stability — this
    preserves the relative shape of L across bins without over/underflow.
 
2.  **Prior.** A Gaussian centred at the object location:
 
        P(pos_i) = exp(-0.5 * (pos_i - pos_object) @ Lambda @ (pos_i - pos_object)^T)
 
    with Lambda = 400 * I.
 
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
The paper describes two qualitative checks on Bayesian-detected fields —
whether the field is (a) also present in no-object trials, and (b) moves
together with the object across different object-position trials — but
doesn't give explicit formulas for either. `evaluate_field_in_other_trial`
and `field_vector_consistency` below implement reasonable versions of each,
reusing this pipeline's existing circular-shift shuffle machinery for (a)
and simple vector-consistency across trials for (b); adjust them if you
have the paper's exact procedure.
 
Conventions
-----------
- Position is taken from a `spatial_score.SpatialContext` (built with the
  same bin_size you want to evaluate fields at).
- `radius` (the selector radius) and `covariance`/Sigma are not given
  concrete values in the excerpted text (b=1.1, Lambda=400*I are) — set
  `radius` explicitly for your arena; `covariance` defaults to identity but
  is exposed as an override.
"""
 
from __future__ import annotations
 
from dataclasses import dataclass
from typing import Optional, Sequence
 
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
from tqdm import tqdm
 
from spatial_score import SpatialContext, match_spikes_to_position, circular_shift_spike_times
 
