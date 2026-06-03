"""
Per-layer GPTQ / OBQ quantization (numpy core).

This isolates the ONE thing GPTQ adds over RTN: Hessian-aware error compensation
within a layer. RTN rounds each weight independently; GPTQ quantizes the input
dimension column-by-column and compensates the not-yet-quantized columns for the
error just introduced, using the inverse input-covariance (Hessian) of that
layer's calibration activations.

Deliberately the *per-layer* form (no cross-layer sequential compensation chain),
because that keeps the subset-quantize-and-revert capability the epsilon_ij
measure needs: each layer is reconstructed optimally given its own clean input
statistics, one variable changed versus RTN. The full deployed pipeline (the
sequential chain) is the separate full-library cross-check.

Validated property (see tests): on correlated inputs GPTQ achieves strictly lower
reconstruction error ||(W - Wq) X^T|| than RTN at the same bit-width, and reduces
to RTN when the input covariance is diagonal (uncorrelated).
"""
from __future__ import annotations
import numpy as np

EPS = 1e-12


def _per_row_scale(W: np.ndarray, bits: int) -> tuple[np.ndarray, int]:
    qmax = max(2 ** (bits - 1) - 1, 1)
    scale = np.abs(W).max(axis=1, keepdims=True) / qmax + EPS   # [out,1] symmetric
    return scale, qmax


def gptq_quantize_layer(W: np.ndarray, H: np.ndarray, bits: int,
                        damp: float = 0.01) -> np.ndarray:
    """
    Quantize one weight matrix W [out, in] using the GPTQ column-compensation
    update with input Hessian H = X^T X [in, in].

    Returns a dequantized W of the same shape (snapped to the per-row grid, with
    compensation). bits>=16 is a no-op passthrough.
    """
    if bits >= 16:
        return W.copy()
    W = W.astype(np.float64).copy()
    out, cols = W.shape
    H = H.astype(np.float64).copy()

    # dead (zero-variance) input dims: pin and zero their weights
    diagH = np.diag(H).copy()
    dead = diagH == 0
    if dead.any():
        H[dead, dead] = 1.0
        W[:, dead] = 0.0

    # damping for invertibility (relative to mean curvature)
    damp_val = damp * np.mean(np.diag(H))
    H[np.diag_indices(cols)] += damp_val

    # upper-triangular Cholesky factor of H^{-1}
    Hinv = np.linalg.inv(H)
    Hinv = np.linalg.cholesky(Hinv).T            # upper-triangular

    scale, qmax = _per_row_scale(W, bits)        # fixed per-row grid from original W
    s = scale[:, 0]
    Q = np.zeros_like(W)
    for i in range(cols):
        w = W[:, i].copy()
        d = Hinv[i, i]
        q = np.clip(np.round(w / s), -qmax, qmax) * s     # RTN on this column
        Q[:, i] = q
        err = (w - q) / d                                  # compensation magnitude
        if i + 1 < cols:
            W[:, i:] -= np.outer(err, Hinv[i, i:])         # push error to later cols
    return Q.astype(np.float64)


def rtn_quantize_layer(W: np.ndarray, bits: int) -> np.ndarray:
    """Plain per-row symmetric RTN (the baseline), same grid convention."""
    if bits >= 16:
        return W.copy()
    scale, qmax = _per_row_scale(W, bits)
    return np.clip(np.round(W / scale), -qmax, qmax) * scale


# --------------------------------------------------------------------------
# GPU path (torch)  --  same algorithm as gptq_quantize_layer, run on-device.
# The numpy version above is the validated reference; test_instruments asserts
# this torch version matches it. Use this in the HF adapter for speed.
# --------------------------------------------------------------------------
def gptq_quantize_layer_torch(W, H, bits: int, damp: float = 0.01):
    """torch/GPU GPTQ for one weight matrix.
    W : torch.Tensor [out, in] (any float dtype, on GPU or CPU)
    H : torch.Tensor [in, in]  input covariance X^T X, same device
    Returns a torch.Tensor [out, in] (float32) dequantized.
    Blocked column processing keeps it fast; math is identical to the numpy ref.
    """
    import torch
    if bits >= 16:
        return W.float().clone()
    dev = W.device
    Wf = W.float().clone()
    out, cols = Wf.shape
    Hf = H.float().clone()

    diag = torch.diagonal(Hf)
    dead = diag == 0
    if dead.any():
        Hf[dead, dead] = 1.0
        Wf[:, dead] = 0.0

    damp_val = damp * torch.mean(torch.diagonal(Hf))
    Hf[torch.arange(cols, device=dev), torch.arange(cols, device=dev)] += damp_val

    # upper-triangular Cholesky factor of H^{-1}
    Hinv = torch.linalg.cholesky(Hf)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)        # upper-triangular

    qmax = max(2 ** (bits - 1) - 1, 1)
    s = Wf.abs().amax(dim=1, keepdim=True) / qmax + 1e-12  # [out,1]
    Q = torch.zeros_like(Wf)

    blocksize = 128
    for i0 in range(0, cols, blocksize):
        i1 = min(i0 + blocksize, cols)
        Wblk = Wf[:, i0:i1].clone()
        Qblk = torch.zeros_like(Wblk)
        Errblk = torch.zeros_like(Wblk)
        Hblk = Hinv[i0:i1, i0:i1]
        for j in range(i1 - i0):
            w = Wblk[:, j]
            d = Hblk[j, j]
            q = torch.clamp(torch.round(w / s[:, 0]), -qmax, qmax) * s[:, 0]
            Qblk[:, j] = q
            err = (w - q) / d
            if j + 1 < (i1 - i0):
                Wblk[:, j + 1:] -= torch.outer(err, Hblk[j, j + 1:])
            Errblk[:, j] = err
        Q[:, i0:i1] = Qblk
        if i1 < cols:                                      # propagate to later blocks
            Wf[:, i1:] -= Errblk @ Hinv[i0:i1, i1:]
    return Q
