"""
Round-to-nearest (RTN) quantization on numpy weight tensors.

Deliberately the plain baseline -- the same choice the quantization study makes
to isolate the independence *assumption* from the error-compensation that GPTQ/
AWQ/QuIP add. Per-output-row symmetric quantization.
"""
from __future__ import annotations
import numpy as np


def rtn_quantize(W: np.ndarray, bits: int, per_row: bool = True) -> np.ndarray:
    """
    Symmetric round-to-nearest quantization of a weight matrix W [out, in].

    bits=16 is treated as a no-op (full precision passthrough).
    Returns a dequantized array of the same shape (values snapped to the grid).
    """
    if bits >= 16:
        return W.copy()
    W = np.asarray(W, float)
    qmax = 2 ** (bits - 1) - 1                      # symmetric signed grid
    if qmax < 1:                                    # 1-bit edge case
        qmax = 1
    if per_row and W.ndim == 2:
        scale = np.abs(W).max(axis=1, keepdims=True) / qmax + 1e-12
    else:
        scale = np.abs(W).max() / qmax + 1e-12
    q = np.clip(np.round(W / scale), -qmax, qmax)
    return q * scale


def quantize_params(params: dict, bits: int, which: set[str] | None = None,
                    matrix_keys: tuple[str, ...] = ("Wq", "Wk", "Wv", "Wo",
                                                    "W1", "W2")) -> dict:
    """
    Return a new params dict with selected weight matrices RTN-quantized.

    params : nested dict {layer_name: {matrix_name: ndarray, ...}, ...}
    bits   : target bit-width (16 = full precision)
    which  : set of layer_names to quantize; None = all layers
    """
    out = {}
    for lname, mats in params.items():
        if not isinstance(mats, dict):
            out[lname] = mats
            continue
        do_layer = (which is None) or (lname in which)
        out[lname] = {
            k: (rtn_quantize(v, bits) if (do_layer and k in matrix_keys) else
                (v.copy() if isinstance(v, np.ndarray) else v))
            for k, v in mats.items()
        }
    return out
