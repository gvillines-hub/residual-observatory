"""
Core measurement primitives for the residual-structure framework
("Measuring the Discard").

Everything here operates on the residual r = X - decode(R(X)) as plain numpy
arrays. It does NOT know or care whether the residual came from quantization,
an autoencoder, or a brain/LLM comparison. That substrate-independence is the
whole point: the same instruments run on any Delta-h.

Design rules enforced here (from the framework):
  * The detection statistic is a TAIL functional, never just the mean.
    Every distributional read returns the (avg, p5, min) triplet.
  * Detection is always relative to a surrogate null, reported as a z-score
    and a tail p-value -- not an absolute threshold.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Callable, Sequence

EPS = 1e-12


# --------------------------------------------------------------------------
# Tail statistics  --  "the average is a liar"
# --------------------------------------------------------------------------
@dataclass
class Triplet:
    """Avg / P5 / Min summary of a distribution. The unit of measurement."""
    avg: float
    p5: float
    min: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.avg, self.p5, self.min)

    def __repr__(self) -> str:
        return f"Triplet(avg={self.avg:.4f}, p5={self.p5:.4f}, min={self.min:.4f})"


def tail_triplet(x: np.ndarray, p: float = 5.0) -> Triplet:
    """Avg / lower-p-percentile / min of a flattened array."""
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        return Triplet(np.nan, np.nan, np.nan)
    return Triplet(float(x.mean()), float(np.percentile(x, p)), float(x.min()))


def lower_tail(x: np.ndarray, p: float = 5.0) -> float:
    """The lower-tail quantile -- the default detection statistic."""
    x = np.asarray(x, dtype=float).ravel()
    return float(np.percentile(x, p))


# --------------------------------------------------------------------------
# Geometry of the residual
# --------------------------------------------------------------------------
def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between two [n, d] matrices -> [n]."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + EPS
    return num / den


def clean_quant_cosine(clean: np.ndarray, quant: np.ndarray) -> Triplet:
    """
    Cosine between matched rows of a clean and a quantized activation block.

    NOTE: pass the FUNCTIONAL OUTPUT (e.g. attention/MLP output, residual
    stream), not a stored object. A stored vector can look intact while the
    function it computes has rotated.
    """
    return tail_triplet(cosine_rows(clean, quant))


def magnitude_ratio(clean: np.ndarray, quant: np.ndarray) -> Triplet:
    """||quant|| / ||clean|| per row. Cosine discards magnitude; this is the
    parallel channel that catches it."""
    c = np.linalg.norm(np.asarray(clean, float), axis=-1)
    q = np.linalg.norm(np.asarray(quant, float), axis=-1)
    return tail_triplet(q / (c + EPS))


def stable_rank(dh: np.ndarray) -> float:
    """||A||_F^2 / ||A||_2^2  -- a soft, cheap rank. Low => error is low-rank
    (a *structured* discard), high => spread out."""
    dh = np.asarray(dh, float)
    fro2 = float((dh ** 2).sum())
    s = np.linalg.svd(dh, compute_uv=False)
    return fro2 / (float(s[0]) ** 2 + EPS) if s.size else 0.0


def effective_rank(dh: np.ndarray) -> float:
    """exp(entropy of normalized singular values) -- participation ratio of
    the spectrum. Another low-rank-ness read on the residual."""
    s = np.linalg.svd(np.asarray(dh, float), compute_uv=False)
    if s.size == 0 or s.sum() == 0:
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def error_placement(dh: np.ndarray, clean: np.ndarray, k: int = 5) -> float:
    """
    Fraction of residual energy living in the top-k 'signal' principal
    directions of the clean activations.

    This is the geometric content of precision-weighting r^T Pi r: error in
    low-variance (noise) directions is high precision-weighted surprise; error
    concentrated in high-variance (signal) directions is comparatively cheap.
    Returns a number in [0, 1]; LOW means the error hides in noise directions.
    """
    clean = np.asarray(clean, float)
    clean = clean - clean.mean(0, keepdims=True)
    # principal directions of the clean activations
    _, _, vt = np.linalg.svd(clean, full_matrices=False)
    k = min(k, vt.shape[0])
    proj = np.asarray(dh, float) @ vt[:k].T          # energy in top-k dirs
    e_signal = float((proj ** 2).sum())
    e_total = float((np.asarray(dh, float) ** 2).sum()) + EPS
    return e_signal / e_total


# --------------------------------------------------------------------------
# Precision-weighted surprise  --  tr(Pi Sigma_r), read distributionally
# --------------------------------------------------------------------------
def precision_from_residuals(R: np.ndarray, shrinkage: float = 0.1) -> np.ndarray:
    """
    Precision Pi = inv(shrunk covariance) of residuals R [n, d].
    Simple linear shrinkage toward a scaled identity keeps Pi well-conditioned
    even when n is small relative to d (the rank-deficiency the framework warns
    about). For production, swap in sklearn.covariance.LedoitWolf.
    """
    R = np.asarray(R, float)
    R = R - R.mean(0, keepdims=True)
    n, d = R.shape
    S = (R.T @ R) / max(n - 1, 1)
    mu = np.trace(S) / d
    S_shrunk = (1 - shrinkage) * S + shrinkage * mu * np.eye(d)
    return np.linalg.pinv(S_shrunk)


def precision_weighted_surprise(r: np.ndarray, Pi: np.ndarray) -> np.ndarray:
    """Per-row Mahalanobis surprise r_i^T Pi r_i -> [n]. Report its tail."""
    r = np.asarray(r, float)
    return np.einsum("ni,ij,nj->n", r, Pi, r)


# --------------------------------------------------------------------------
# Multiscale operator  --  depth-wise error-direction cosine
# --------------------------------------------------------------------------
def _dominant_direction(dh: np.ndarray) -> np.ndarray:
    """Top right singular vector of a residual block [n, d] -> unit [d].
    The dominant direction in which this layer's error points."""
    dh = np.asarray(dh, float)
    _, _, vt = np.linalg.svd(dh - dh.mean(0, keepdims=True), full_matrices=False)
    return vt[0]


def depth_amplification(dh_by_layer: Sequence[np.ndarray]) -> np.ndarray:
    """||dh_{L+1}|| / ||dh_L|| across consecutive layers -> [L-1].
    >1 means error grows with depth."""
    norms = np.array([np.linalg.norm(d) for d in dh_by_layer])
    return norms[1:] / (norms[:-1] + EPS)


def error_direction_alignment(dh_by_layer: Sequence[np.ndarray]) -> np.ndarray:
    """
    |cos(dominant error direction at L, at L+1)| across depth -> [L-1].

    The mechanistic core: aligned across depth => errors COMPOUND (a 'relevant'
    operator, in RG terms); orthogonal => they WASH OUT. This is the sign behind
    whatever the cross-layer interaction does.
    """
    dirs = [_dominant_direction(d) for d in dh_by_layer]
    out = []
    for a, b in zip(dirs[:-1], dirs[1:]):
        out.append(abs(float(a @ b)))
    return np.array(out)


# --------------------------------------------------------------------------
# Confirmatory: additivity / interaction (the epsilon_ij measure)
# --------------------------------------------------------------------------
def additivity_ratio(err_i: float, err_j: float, err_ij: float) -> float:
    """
    ||E_ij||^2 / (||E_i||^2 + ||E_j||^2), using output-residual norms from
    quantizing layer i alone, j alone, and both together.
      ~1  => additive (errors independent / orthogonal)
      >1  => super-additive (errors interact and compound)  <- F2 at 2-bit
    """
    return (err_ij ** 2) / (err_i ** 2 + err_j ** 2 + EPS)


def epsilon_cross_term(err_i: float, err_j: float, err_ij: float) -> float:
    """The interaction excess ||E_ij||^2 - ||E_i||^2 - ||E_j||^2. Sign matters:
    positive => constructive (damaging) interaction."""
    return err_ij ** 2 - err_i ** 2 - err_j ** 2


# --------------------------------------------------------------------------
# Surrogate null  --  detection is always relative to a destroyed-structure null
# --------------------------------------------------------------------------
def surrogate_ensemble(x: np.ndarray, stat_fn: Callable[[np.ndarray], float],
                       n: int = 200, kind: str = "shuffle",
                       rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Recompute stat_fn over `n` surrogates that destroy candidate structure while
    preserving trivial properties.
      kind='shuffle'         -- permute entries (kills correlation/order)
      kind='phase'           -- phase-randomize (preserves power spectrum)
      kind='sign'            -- random sign flips (preserves magnitude)
    """
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, float)
    out = np.empty(n)
    for k in range(n):
        if kind == "shuffle":
            s = x.ravel().copy(); rng.shuffle(s); s = s.reshape(x.shape)
        elif kind == "phase":
            f = np.fft.rfft(x.ravel())
            ph = rng.uniform(0, 2 * np.pi, size=f.shape)
            s = np.fft.irfft(np.abs(f) * np.exp(1j * ph), n=x.size).reshape(x.shape)
        elif kind == "sign":
            s = x * rng.choice([-1.0, 1.0], size=x.shape)
        else:
            raise ValueError(f"unknown surrogate kind: {kind}")
        out[k] = stat_fn(s)
    return out


def zscore_vs_null(value: float, null_dist: np.ndarray) -> float:
    null_dist = np.asarray(null_dist, float)
    return (value - null_dist.mean()) / (null_dist.std() + EPS)


def tail_pvalue(value: float, null_dist: np.ndarray, upper: bool = True) -> float:
    """One-sided p-value: fraction of surrogates at least as extreme."""
    null_dist = np.asarray(null_dist, float)
    if upper:
        return float((null_dist >= value).mean())
    return float((null_dist <= value).mean())


# --------------------------------------------------------------------------
# Saturation guard
# --------------------------------------------------------------------------
def is_saturated(mean_cosine: float, thr: float = 0.3) -> bool:
    """
    Once mean clean-vs-quant cosine drops below `thr`, the output has collapsed
    to rubble and ANY interaction measure on top of it is comparing two kinds of
    garbage. Configs flagged saturated must not have their additivity/epsilon
    ratios trusted -- the ratio is reporting 'no signal left', not interaction.
    This is the floor that the F2 regime sits dangerously close to.
    """
    return bool(mean_cosine < thr)


def sample_adequacy(n: int, min_reliable: int = 256, min_usable: int = 128) -> str:
    """
    Label the trustworthiness of a tail statistic given n samples behind it.
    Tail quantiles (P5) and especially the min are dominated by 1-2 extreme
    points when n is small, so they are not meaningful below ~min_usable.
      n >= min_reliable -> 'OK'
      n >= min_usable   -> 'LOW (tail jumpy)'
      else              -> 'TOO LOW (tail meaningless)'
    """
    if n >= min_reliable:
        return "OK"
    if n >= min_usable:
        return "LOW (tail jumpy)"
    return "TOO LOW (tail meaningless)"


def pair_interaction_significance(E_i: np.ndarray, E_j: np.ndarray, E_ij: np.ndarray,
                                  n: int = 300, rng: np.random.Generator | None = None
                                  ) -> tuple[float, float, float]:
    """
    Is the joint two-layer error E_ij super-additive BEYOND chance phase alignment?

    Given the single-layer error vectors E_i, E_j (e.g. last-layer residual-stream
    deltas) and the true joint error E_ij, compare the observed interaction ratio
        ratio = ||E_ij||^2 / (||E_i||^2 + ||E_j||^2)
    against a null in which the two single-layer errors combine with RANDOM
    relative phase (per-component sign flips on E_j). Under that null the cross
    term has mean zero, so the null ratio centers at 1; an observed ratio in its
    upper tail means the joint error exceeds independent random-phase
    superposition -- consistent with genuine interaction.

    Returns (observed_ratio, z_score, p_value). p is one-sided (upper tail).

    Honest scope: a significant result says the joint error is larger than
    random-phase superposition of the parts; it does not by itself separate
    nonlinear amplification from systematic (non-random) phase alignment.
    """
    rng = rng or np.random.default_rng(0)
    E_i = np.asarray(E_i, float).ravel()
    E_j = np.asarray(E_j, float).ravel()
    E_ij = np.asarray(E_ij, float).ravel()
    denom = float(E_i @ E_i) + float(E_j @ E_j) + EPS
    observed = float(E_ij @ E_ij) / denom
    # analytic null moments (avoids materializing n huge surrogate vectors):
    # ratio_null = 1 + 2<E_i, s.E_j>/denom ; <E_i,s.E_j> has mean 0,
    # var = sum_k (E_i,k * E_j,k)^2  under independent +-1 signs.
    cross = E_i * E_j
    var_cross = float((cross ** 2).sum())
    null_mean = (float(E_i @ E_i) + float(E_j @ E_j)) / denom        # ~1
    null_std = 2.0 * np.sqrt(var_cross) / denom + EPS
    z = (observed - null_mean) / null_std
    # empirical p via a modest sign-flip ensemble (cheap on these sizes)
    if n > 0:
        d = E_j.shape[0]
        null = np.empty(n)
        for k in range(n):
            s = rng.integers(0, 2, size=d).astype(float) * 2 - 1
            c = E_i + s * E_j
            null[k] = float(c @ c) / denom
        p = float((null >= observed).mean())
    else:
        p = float("nan")
    return observed, float(z), p


# --------------------------------------------------------------------------
# Integrity statistics  --  guard against the look-elsewhere effect
# --------------------------------------------------------------------------
def matrix_global_significance(ratio_matrix: np.ndarray, n: int = 2000,
                               rng: np.random.Generator | None = None
                               ) -> tuple[float, float, float]:
    """
    Is the OVERALL interaction level real, as one test instead of one-per-pair?

    Multiple-testing guard: with ~k(k-1)/2 pairs, some pair will look significant
    by chance. Instead of trusting the max, test the whole matrix at once. The
    statistic is the mean off-diagonal ratio; the null centers it at 1 by
    reflecting each pair's deviation around 1 with a random sign (a pair is as
    likely to be sub- as super-additive under no real effect).

    Returns (mean_ratio, z, p_upper). A single honest "is there anything here".
    """
    rng = rng or np.random.default_rng(0)
    M = np.asarray(ratio_matrix, float)
    off = ~np.eye(M.shape[0], dtype=bool)
    vals = M[off]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (float("nan"),) * 3
    observed = float(vals.mean())
    dev = vals - 1.0
    null = np.empty(n)
    for k in range(n):
        s = rng.integers(0, 2, size=dev.size) * 2 - 1
        null[k] = 1.0 + float((s * dev).mean())
    z = (observed - null.mean()) / (null.std() + EPS)
    p = float((null >= observed).mean())
    return observed, float(z), p


def matrix_reproducibility(ratio_a: np.ndarray, ratio_b: np.ndarray) -> float:
    """
    Correlation between two ratio matrices (e.g. prose vs code) over the shared
    off-diagonal pairs. Turns the eyeball test 'are the same pairs hot in both?'
    into a number: ~1 => the interaction PATTERN is structural and reproducible;
    ~0 => the per-pair pattern is noise even if each run has high-looking maxes.
    This is what separated Qwen (structural) from Gemma (scatter).
    """
    A = np.asarray(ratio_a, float); B = np.asarray(ratio_b, float)
    off = ~np.eye(A.shape[0], dtype=bool)
    a = A[off]; b = B[off]
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 3 or a.std() < EPS or b.std() < EPS:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
