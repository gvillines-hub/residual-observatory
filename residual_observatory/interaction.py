"""
Confirmatory instrument: the epsilon_ij interaction measure.

This is the CONFIRMATORY half -- one hypothesis (do layer errors interact?),
measured precisely. It quantizes each layer alone, each pair jointly, and
compares the joint output error to the additive baseline.

  ratio_ij = ||E_ij||^2 / (||E_i||^2 + ||E_j||^2)
    ~1  additive  (errors independent)
    >1  super-additive (interaction) -- the F2 signature at low bit-width

Generic over any callable that maps a `which`-set of layers to an output-error
norm, so it is not tied to the toy transformer.
"""
from __future__ import annotations
import numpy as np
from typing import Callable, Sequence
from . import core


def epsilon_matrix(layer_names: Sequence[str],
                   output_error: Callable[[set[str]], float]) -> dict:
    """
    output_error(which) -> ||E_which||, the output residual norm when exactly the
    layers in `which` are quantized.

    Returns dict with the pairwise ratio matrix, the epsilon cross-term matrix,
    and the single-layer errors.
    """
    n = len(layer_names)
    single = np.array([output_error({ln}) for ln in layer_names])
    ratio = np.full((n, n), np.nan)
    eps = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            eij = output_error({layer_names[i], layer_names[j]})
            ratio[i, j] = ratio[j, i] = core.additivity_ratio(single[i], single[j], eij)
            eps[i, j] = eps[j, i] = core.epsilon_cross_term(single[i], single[j], eij)
    off = ~np.eye(n, dtype=bool)
    return {
        "layer_names": list(layer_names),
        "single_error": single,
        "ratio": ratio,
        "epsilon": eps,
        "mean_ratio": float(np.nanmean(ratio[off])),
        "frac_positive_eps": float(np.nanmean(eps[off] > 0)),
    }


def global_additivity(layer_names: Sequence[str],
                      output_error: Callable[[set[str]], float]) -> float:
    """
    Whole-network additivity ratio: ||E_all||^2 / sum_i ||E_i||^2.
    The cheap scalar version of F2 -- the headline 'ratio ~= 2.28 at 2-bit' number.

    WARNING: this is fragile under saturation. When all layers are quantized at
    low bit-width the output floors (||E_all|| can't grow), while the denominator
    keeps summing large single-layer errors, mechanically driving the ratio < 1.
    Always pair it with is_saturated() and prefer pairwise_subset() for a
    trustworthy interaction read.
    """
    single = np.array([output_error({ln}) for ln in layer_names])
    all_err = output_error(set(layer_names))
    return (all_err ** 2) / (float((single ** 2).sum()) + core.EPS)


def pairwise_subset(layer_names: Sequence[str], subset_idx: Sequence[int],
                    output_error: Callable[[set[str]], float]) -> dict:
    """
    Pairwise epsilon_ij over a SUBSET of layers -- the trustworthy interaction
    measure. Only two layers are quantized at a time, so the output is far from
    saturation and ratio_ij = ||E_ij||^2/(||E_i||^2+||E_j||^2) is meaningful.

    subset_idx : indices into layer_names (e.g. evenly spaced) to keep cost down.
    Returns mean/max ratio, fraction of pairs with constructive (positive) eps,
    and the raw matrices.
    """
    from itertools import combinations
    idx = list(subset_idx)
    names = [layer_names[i] for i in idx]
    single = {i: output_error({layer_names[i]}) for i in idx}
    n = len(idx)
    ratio = np.full((n, n), np.nan)
    eps = np.full((n, n), np.nan)
    pos = tot = 0
    for (pa, a), (pb, b) in combinations(enumerate(idx), 2):
        eij = output_error({layer_names[a], layer_names[b]})
        r = core.additivity_ratio(single[a], single[b], eij)
        e = core.epsilon_cross_term(single[a], single[b], eij)
        ratio[pa, pb] = ratio[pb, pa] = r
        eps[pa, pb] = eps[pb, pa] = e
        pos += int(e > 0); tot += 1
    off = ~np.eye(n, dtype=bool)
    return {
        "subset_names": names,
        "ratio": ratio,
        "epsilon": eps,
        "mean_ratio": float(np.nanmean(ratio[off])),
        "max_ratio": float(np.nanmax(ratio[off])),
        "frac_positive": pos / max(tot, 1),
    }
