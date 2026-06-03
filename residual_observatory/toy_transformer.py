"""
A minimal numpy transformer used ONLY to drive the demo end-to-end on CPU.

It is a real causal transformer forward pass (LayerNorm, multi-head attention,
GELU MLP, residual stream) so the observatory consumes genuine clean-vs-quant
Delta-h with a real depth axis. The weights are random, so its *findings* are
not meaningful -- this validates the INSTRUMENT, not the science. The science
needs your real models via hf_adapter.py.
"""
from __future__ import annotations
import numpy as np


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def layernorm(x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class ToyTransformer:
    def __init__(self, n_layers=6, d_model=64, n_heads=4, d_ff=256,
                 vocab=256, seed=0):
        self.L, self.d, self.h, self.dff, self.V = n_layers, d_model, n_heads, d_ff, vocab
        self.dh = d_model // n_heads
        rng = np.random.default_rng(seed)
        sc = 1.0 / np.sqrt(d_model)
        self.embed = rng.standard_normal((vocab, d_model)) * sc
        self.pos = rng.standard_normal((512, d_model)) * sc
        self.params = {}
        for li in range(n_layers):
            self.params[f"layer{li}"] = {
                "Wq": rng.standard_normal((d_model, d_model)) * sc,
                "Wk": rng.standard_normal((d_model, d_model)) * sc,
                "Wv": rng.standard_normal((d_model, d_model)) * sc,
                "Wo": rng.standard_normal((d_model, d_model)) * sc,
                "W1": rng.standard_normal((d_ff, d_model)) * sc,   # up_proj  [d_ff, d]
                "W2": rng.standard_normal((d_model, d_ff)) * sc,   # down_proj[d, d_ff]
            }
        self.Wout = rng.standard_normal((vocab, d_model)) * sc

    def layer_names(self):
        return [f"layer{li}" for li in range(self.L)]

    def _attn(self, x, p):
        B, T, d = x.shape
        q = x @ p["Wq"].T; k = x @ p["Wk"].T; v = x @ p["Wv"].T
        def split(t): return t.reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)
        q, k, v = split(q), split(k), split(v)
        scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(self.dh)
        mask = np.triu(np.ones((T, T)), 1).astype(bool)
        scores = np.where(mask, -1e9, scores)
        a = softmax(scores, -1) @ v
        a = a.transpose(0, 2, 1, 3).reshape(B, T, d)
        return a @ p["Wo"].T

    def forward(self, tokens, params=None, capture=True):
        """tokens [B, T] int. Returns (logits [B,T,V], residual_stream list of [B,T,d])."""
        params = params or self.params
        B, T = tokens.shape
        x = self.embed[tokens] + self.pos[:T][None]
        acts = []
        for li in range(self.L):
            p = params[f"layer{li}"]
            x = x + self._attn(layernorm(x), p)
            h = gelu(layernorm(x) @ p["W1"].T) @ p["W2"].T      # MLP w/ down_proj
            x = x + h
            if capture:
                acts.append(x.copy())
        logits = x @ self.Wout.T
        return logits, acts


def residual_stream_delta(model, tokens, params_clean, params_quant):
    """Delta-h per layer = quant residual stream - clean residual stream.
    Returns (dh_by_layer [list of [B*T, d]], clean_by_layer, out_delta_norm)."""
    _, clean = model.forward(tokens, params_clean)
    logits_c, _ = model.forward(tokens, params_clean, capture=False)
    logits_q, quant = model.forward(tokens, params_quant, capture=False), None
    # recompute with capture for activations
    _, quant = model.forward(tokens, params_quant)
    B, T, d = clean[0].shape
    dh = [(q - c).reshape(B * T, d) for c, q in zip(clean, quant)]
    cl = [c.reshape(B * T, d) for c in clean]
    out_delta = float(np.linalg.norm((logits_q[0] - logits_c).ravel()))
    return dh, cl, out_delta
