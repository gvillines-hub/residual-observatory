"""
residual_observatory -- a substrate-independent toolkit for measuring the
structure a lossy model throws away (the residual r = X - decode(R(X))).

Core disciplines (see core.py): tail statistics over the mean, depth-wise
error-direction cosine as the multiscale operator, and surrogate-null detection.

Lead substrate: LLM quantization (residual = h_quant - h_clean). The same
instruments run on any Delta-h.
"""
from . import core, quantize, observatory, discovery, interaction
from .core import (Triplet, tail_triplet, lower_tail, clean_quant_cosine,
                   magnitude_ratio, stable_rank, effective_rank, error_placement,
                   precision_from_residuals, precision_weighted_surprise,
                   depth_amplification, error_direction_alignment,
                   additivity_ratio, epsilon_cross_term,
                   surrogate_ensemble, zscore_vs_null, tail_pvalue)

__all__ = ["core", "quantize", "observatory", "discovery", "interaction",
           "Triplet", "tail_triplet", "lower_tail", "clean_quant_cosine",
           "magnitude_ratio", "stable_rank", "effective_rank", "error_placement",
           "precision_from_residuals", "precision_weighted_surprise",
           "depth_amplification", "error_direction_alignment",
           "additivity_ratio", "epsilon_cross_term",
           "surrogate_ensemble", "zscore_vs_null", "tail_pvalue"]
__version__ = "0.7.0"
