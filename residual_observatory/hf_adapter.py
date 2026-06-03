"""
HuggingFace adapter -- the bridge to REAL models.

This is the module that produces meaningful science. It is written and
documented but NOT executed in the build sandbox (no GPU, no model access).
Run it on your machine:

    pip install torch transformers accelerate
    python -m residual_observatory.hf_adapter --model mistralai/Mistral-7B-v0.3

It captures the residual-stream activation after each decoder block for a clean
(fp16) forward and a quantized forward, forms Delta-h per layer, and returns
exactly the structures observatory.observe() / interaction.epsilon_matrix()
consume -- so the entire core library runs unchanged on real data.

Design choices matched to the framework:
  * RTN per-row quantization of nn.Linear weights, to isolate the additivity
    assumption (swap for GPTQ/AWQ to test gap 8.2).
  * Captures the FUNCTIONAL OUTPUT (residual stream / block output), not stored
    weights -- "probe the function, not the object".
"""
from __future__ import annotations
import argparse
import numpy as np

try:
    import torch
    import torch.nn as nn
    _HAVE_TORCH = True
except Exception:                       # pragma: no cover
    _HAVE_TORCH = False


def _rtn_quantize_tensor(W: "torch.Tensor", bits: int) -> "torch.Tensor":
    if bits >= 16:
        return W
    qmax = max(2 ** (bits - 1) - 1, 1)
    scale = W.abs().amax(dim=1, keepdim=True) / qmax + 1e-12   # per output row
    q = torch.clamp(torch.round(W / scale), -qmax, qmax)
    return q * scale


def quantize_model_(model, bits: int, which_layers: set[int] | None = None,
                    target_substrings=("q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj"),
                    method: str = "rtn", gptq_cache: dict | None = None):
    """
    In-place quantization of selected Linear weights. `which_layers` selects
    decoder-block indices (None = all). Returns a dict of originals for restore.

    method='rtn'  : plain per-row symmetric round-to-nearest (the baseline).
    method='gptq' : swap in precomputed per-layer GPTQ weights from gptq_cache
                    (keyed by (name, bits)); falls back to RTN for any layer
                    without a cached entry. Only the rounding rule differs.
    """
    saved = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not any(s in name for s in target_substrings):
            continue
        if which_layers is not None:
            idx = _layer_index(name)
            if idx is None or idx not in which_layers:
                continue
        saved[name] = module.weight.data.clone()
        if method == "gptq" and gptq_cache is not None and (name, bits) in gptq_cache:
            module.weight.data = gptq_cache[(name, bits)]
        else:
            module.weight.data = _rtn_quantize_tensor(
                module.weight.data.float(), bits).to(module.weight.dtype)
    return saved


def capture_hessians(model, input_ids,
                     target_substrings=("q_proj", "k_proj", "v_proj", "o_proj",
                                        "gate_proj", "up_proj", "down_proj"),
                     only_layers: set[int] | None = None):
    """One clean forward with input pre-hooks on target Linears; returns
    {name: H} with H = X^T X (the per-layer input covariance / GPTQ Hessian),
    captured from the UNquantized model. If `only_layers` is given, only Linears
    in those decoder blocks are hooked -- essential for memory, since down_proj's
    Hessian is (intermediate x intermediate) and huge."""
    handles, H = [], {}
    def mk(name):
        def hook(_m, inp):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])   # [n,in]
            xtx = (x.transpose(0, 1) @ x).cpu().numpy()
            H[name] = H[name] + xtx if name in H else xtx
        return hook
    for name, module in model.named_modules():
        if not (isinstance(module, nn.Linear) and any(s in name for s in target_substrings)):
            continue
        idx = _layer_index(name)
        if idx is None:
            continue
        if only_layers is not None and idx not in only_layers:
            continue
        handles.append(module.register_forward_pre_hook(mk(name)))
    with torch.no_grad():
        model(input_ids)
    for h in handles:
        h.remove()
    return H


def precompute_gptq_weights(model, input_ids, bits_list, subset_layers,
                            target_substrings=("q_proj", "k_proj", "v_proj", "o_proj",
                                               "gate_proj", "up_proj", "down_proj"),
                            validate=False):
    """
    Per-layer GPTQ is subset-independent, so quantize each subset layer's weights
    ONCE per bit-width and cache them. Hessians are captured for subset layers
    only, processed one layer at a time, and freed immediately (down_proj's is
    ~500MB), so peak memory stays bounded.

    Returns gptq_cache: {(linear_name, bits): quantized_weight_tensor}.
    """
    from . import gptq
    H = capture_hessians(model, input_ids, target_substrings,
                         only_layers=set(subset_layers))
    name_to_mod = dict(model.named_modules())
    cache = {}
    if validate:
        print("  --validate-quant: GPTQ must beat RTN reconstruction (GPTQ/RTN<1) "
              "before any number is trusted:")
    checked = 0
    for name in list(H.keys()):
        mod = name_to_mod[name]
        Ht = torch.tensor(H[name], device=mod.weight.device, dtype=torch.float32)
        if validate and checked < 4:
            Wnp = mod.weight.data.float().cpu().numpy()
            Hnp = H[name]
            for b in sorted(set(bits_list))[:2]:
                Wq_gptq = gptq.gptq_quantize_layer_torch(mod.weight.data, Ht, b)
                Wq_gptq = Wq_gptq.float().cpu().numpy()
                eg = _recon_err_from_H(Wnp - Wq_gptq, Hnp)
                er = _recon_err_from_H(Wnp - gptq.rtn_quantize_layer(Wnp, b), Hnp)
                ratio = eg / (er + 1e-12)
                flag = "OK" if ratio < 1.0 else "!! GPTQ NOT better -- STOP"
                print(f"    {name:40s} {b}-bit  GPTQ/RTN={ratio:.3f}  {flag}")
            checked += 1
        for b in bits_list:
            Wq = gptq.gptq_quantize_layer_torch(mod.weight.data, Ht, b)
            cache[(name, b)] = Wq.to(mod.weight.dtype)
        del Ht, H[name]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return cache


def _recon_err_from_H(dW: np.ndarray, H: np.ndarray) -> float:
    """||(W-Wq) X^T||_F computed from H = X^T X alone:  sqrt(sum_k dW_k H dW_k^T)."""
    M = dW @ H
    return float(np.sqrt(max(np.sum(M * dW), 0.0)))


def restore_model_(model, saved: dict):
    for name, module in model.named_modules():
        if name in saved:
            module.weight.data = saved[name]


def _layer_index(name: str):
    for part in name.split("."):
        if part.isdigit():
            return int(part)
    return None


class ResidualCapture:
    """Registers forward hooks on each decoder block to grab its output
    (the residual stream). Use as a context manager."""
    def __init__(self, model):
        self.model = model
        self.acts: list[np.ndarray] = []
        self._handles = []
        self._blocks = self._find_blocks(model)

    @staticmethod
    def _find_blocks(model):
        # Llama/Mistral-style: model.model.layers is an nn.ModuleList of blocks
        for attr in ("model", "transformer", "gpt_neox"):
            base = getattr(model, attr, None)
            if base is not None and hasattr(base, "layers"):
                return base.layers
        raise RuntimeError("could not locate decoder blocks; adapt _find_blocks for this arch")

    def __enter__(self):
        self.acts = [None] * len(self._blocks)
        def mk(i):
            def hook(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                self.acts[i] = h.detach().float().reshape(-1, h.shape[-1]).cpu().numpy()
            return hook
        self._handles = [b.register_forward_hook(mk(i)) for i, b in enumerate(self._blocks)]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []


def collect_residuals(model, input_ids, bits: int, which_layers=None):
    """
    Run a clean and a quantized forward; return (dh_by_layer, clean_by_layer,
    quant_by_layer, out_delta) ready for observatory.observe().
    """
    assert _HAVE_TORCH, "install torch + transformers to run the HF adapter"
    model.eval()
    with torch.no_grad():
        with ResidualCapture(model) as cap:
            logits_clean = model(input_ids).logits.float().cpu().numpy()
        clean = cap.acts

        saved = quantize_model_(model, bits, which_layers)
        with ResidualCapture(model) as cap:
            logits_quant = model(input_ids).logits.float().cpu().numpy()
        quant = cap.acts
        restore_model_(model, saved)

    dh = [q - c for c, q in zip(clean, quant)]
    out_delta = float(np.linalg.norm((logits_quant - logits_clean).ravel()))
    return dh, clean, quant, out_delta


# --------------------------------------------------------------------------
# Calibration text  --  random token IDs are out-of-distribution gibberish and
# make the 'clean' activations abnormal. Always probe on real text.
# --------------------------------------------------------------------------
_PROSE = (
    "The history of science is in large part the history of instruments. A new "
    "way of measuring almost always precedes a new way of understanding, because "
    "what cannot be measured cannot be reasoned about with any rigor. When an "
    "anomaly first appears it is usually mistaken for noise in the apparatus, and "
    "only later, once the measurement is trusted, does the residual reveal itself "
    "as a genuine signal that the prevailing theory failed to account for. The "
    "perihelion of Mercury drifted by a tiny amount that Newtonian mechanics could "
    "not absorb, and for decades that drift was treated as an error to be explained "
    "away rather than a door to be walked through. The same pattern recurs across "
    "every field: the discarded part of the data, the part the model cannot "
    "reconstruct, is precisely where the next idea is hiding, waiting for an "
    "instrument patient enough to look at it directly instead of averaging it away."
)
_CODE = (
    "import numpy as np\n"
    "def precision_from_residuals(R, shrinkage=0.1):\n"
    "    R = R - R.mean(0, keepdims=True)\n"
    "    n, d = R.shape\n"
    "    S = (R.T @ R) / max(n - 1, 1)\n"
    "    mu = np.trace(S) / d\n"
    "    return np.linalg.pinv((1 - shrinkage) * S + shrinkage * mu * np.eye(d))\n"
    "def tail_triplet(x, p=5.0):\n"
    "    x = np.asarray(x, float).ravel()\n"
    "    return x.mean(), np.percentile(x, p), x.min()\n"
    "def error_direction_alignment(stack):\n"
    "    dirs = []\n"
    "    for dh in stack:\n"
    "        _, _, vt = np.linalg.svd(dh - dh.mean(0), full_matrices=False)\n"
    "        dirs.append(vt[0])\n"
    "    return np.array([abs(a @ b) for a, b in zip(dirs[:-1], dirs[1:])])\n"
)
CALIB_TEXTS = {"prose": _PROSE, "code": _CODE}


def build_calib(tokenizer, kind: str, batch: int, seq: int):
    """Tokenize real text into [batch, seq] token IDs (tiling if too short)."""
    text = CALIB_TEXTS[kind] if kind in CALIB_TEXTS else open(kind, encoding="utf-8").read()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    need = batch * seq
    if ids.numel() < need:                       # tile to fill
        reps = need // ids.numel() + 1
        ids = ids.repeat(reps)
    return ids[:need].reshape(batch, seq)


class RealModelProbe:
    """Caches the clean forward once; reuses it across every quantized config.
    A fast no-hooks path serves the interaction sweep (only logits needed)."""
    def __init__(self, model, input_ids, method="rtn", gptq_cache=None):
        self.model, self.ids = model, input_ids
        self.method, self.gptq_cache = method, gptq_cache
        model.eval()
        with torch.no_grad(), ResidualCapture(model) as cap:
            self.clean_logits = model(input_ids).logits.float().cpu().numpy()
        self.clean_acts = cap.acts

    def quant_logits(self, bits, which=None):
        """Quantized output logits only -- no activation hooks (fast)."""
        with torch.no_grad():
            saved = quantize_model_(self.model, bits, which,
                                    method=self.method, gptq_cache=self.gptq_cache)
            ql = self.model(self.ids).logits.float().cpu().numpy()
            restore_model_(self.model, saved)
        return ql

    def quant_acts(self, bits, which=None):
        """Full activation capture (for the per-layer spectrum)."""
        with torch.no_grad():
            saved = quantize_model_(self.model, bits, which,
                                    method=self.method, gptq_cache=self.gptq_cache)
            with ResidualCapture(self.model) as cap:
                ql = self.model(self.ids).logits.float().cpu().numpy()
            qa = cap.acts
            restore_model_(self.model, saved)
        return qa, ql

    def out_error(self, which, bits):
        ql = self.quant_logits(bits, which)
        return float(np.linalg.norm((ql - self.clean_logits).ravel()))

    def resid_delta_vec(self, which, bits):
        """Last-layer residual-stream delta (quant - clean), flattened.
        The 'probe the function' error vector used for interaction significance
        (d_model per position -- far smaller than the full logit tensor)."""
        qa, _ = self.quant_acts(bits, which)
        return (qa[-1] - self.clean_acts[-1]).ravel()


def _fmt_ratio_matrix(names, M):
    """Compact pairwise-ratio matrix with layer indices as headers."""
    import numpy as _np
    hdr = "        " + "".join(f"L{n:<5}" for n in names)
    lines = [hdr]
    for i, n in enumerate(names):
        cells = "".join(("   .  " if _np.isnan(M[i, j]) else f"{M[i, j]:5.2f} ")
                         for j in range(len(names)))
        lines.append(f"L{n:<5} {cells}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
    ap.add_argument("--bits", type=int, nargs="+", default=[5, 4, 3, 2])
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--calib", nargs="+", default=["prose", "code"],
                    help="calibration texts: 'prose', 'code', or a path to a .txt")
    ap.add_argument("--subset", type=int, default=6,
                    help="number of evenly-spaced layers for pairwise epsilon_ij")
    ap.add_argument("--subset-layers", type=str, default=None,
                    help="explicit comma-separated layer indices, e.g. 0,2,4,7,10,14,18 "
                         "(overrides --subset)")
    ap.add_argument("--null-samples", type=int, default=300,
                    help="surrogate phase-null samples for hottest-pair significance "
                         "(0 = skip)")
    ap.add_argument("--null-top", type=int, default=3,
                    help="how many hottest pairs to significance-test per bit-width")
    ap.add_argument("--sat-thr", type=float, default=0.3,
                    help="mean-cosine below this => saturated, interaction untrusted")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="pass trust_remote_code=True to from_pretrained (rarely needed "
                         "on recent transformers; try only if model load fails)")
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"],
                    default="float16",
                    help="base-model storage precision (the measurement path is "
                         "unaffected). Default float16 reproduces prior runs exactly; "
                         "use bfloat16 for Gemma-2 and others that overflow fp16.")
    ap.add_argument("--method", choices=["rtn", "gptq"], default="rtn",
                    help="quantization rule. 'rtn' = baseline round-to-nearest; "
                         "'gptq' = per-layer Hessian-aware reconstruction (calibrated "
                         "on the clean model). Only the rounding changes; everything "
                         "else is identical, so rtn vs gptq runs are directly comparable.")
    ap.add_argument("--validate-quant", action="store_true",
                    help="before measuring, confirm on THIS model that GPTQ achieves "
                         "lower per-layer reconstruction error than RTN (its defining "
                         "property). Catches integration bugs before any number is trusted.")
    args = ap.parse_args()

    assert _HAVE_TORCH, "pip install torch transformers accelerate"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from residual_observatory import core, observatory, interaction

    _dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
              "float32": torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=_dtype, device_map="auto",
        trust_remote_code=args.trust_remote_code)

    matrix_store = {}    # matrix_store[kind][bits] = ratio matrix (non-saturated)
    for kind in args.calib:
        ids = build_calib(tok, kind, args.batch, args.seq).to(model.device)

        # subset must be known before GPTQ precompute (per-layer GPTQ is cached per subset layer)
        n_blocks_tmp = None
        gptq_cache = None
        if args.method == "gptq":
            # determine subset indices (mirror logic below) to scope Hessian capture
            nb = len(ResidualCapture._find_blocks(model))
            if args.subset_layers:
                subset_pre = sorted({int(x) for x in args.subset_layers.split(",")
                                     if 0 <= int(x) < nb})
            else:
                subset_pre = list(np.linspace(0, nb - 1, min(args.subset, nb), dtype=int))
            print(f"[{kind}] precomputing per-layer GPTQ weights for layers "
                  f"{subset_pre} at bits {args.bits} (one-time; frees Hessians as it goes) ...",
                  flush=True)
            gptq_cache = precompute_gptq_weights(model, ids, args.bits, subset_pre,
                                                 validate=args.validate_quant)

        probe = RealModelProbe(model, ids, method=args.method, gptq_cache=gptq_cache)
        matrix_store[kind] = {}
        n_blocks = len(probe.clean_acts)
        if args.subset_layers:
            subset = sorted({int(x) for x in args.subset_layers.split(",")
                             if 0 <= int(x) < n_blocks})
        else:
            subset = list(np.linspace(0, n_blocks - 1, min(args.subset, n_blocks), dtype=int))
        layer_names = list(range(n_blocks))      # block indices as names

        print("\n" + "=" * 78)
        print(f"CALIBRATION = {kind!r}   method={args.method.upper()}   "
              f"({args.batch}x{args.seq} real tokens, "
              f"{n_blocks} blocks, pairwise subset={subset})")
        n_pos = int(ids.numel())
        adq = core.sample_adequacy(n_pos)
        print(f"tail samples (positions behind each cosine) = {n_pos}  ->  {adq}")
        if not adq.startswith("OK"):
            print("  !! WARNING: P5/min are unreliable at this sample count. "
                  "Increase --seq and/or --batch (aim for >=256 positions).")
        print("=" * 78)
        print(f"{'bits':>4} | {'out|D|':>10} | {'cos avg/p5/min':>22} | "
              f"{'align':>6} | {'sat?':>4} | {'global':>7} | {'pair mean/max':>13} | "
              f"{'frac+':>5}")
        print("-" * 78)

        details = {}
        for bits in args.bits:
            qa, ql = probe.quant_acts(bits)
            clean = [c for c in probe.clean_acts]
            dh = [q - c for c, q in zip(clean, qa)]
            obs = observatory.observe({"bits": bits, "calib": kind}, dh, clean, qa,
                                      scalars={"out_delta":
                                               float(np.linalg.norm((ql - probe.clean_logits).ravel()))})
            cos = core.clean_quant_cosine(clean[-1], qa[-1])
            sat = core.is_saturated(cos.avg, args.sat_thr)

            g = interaction.global_additivity(layer_names, lambda w, b=bits: probe.out_error(w, b))
            pw = interaction.pairwise_subset(layer_names, subset,
                                             lambda w, b=bits: probe.out_error(w, b))
            if not sat:
                details[bits] = pw

            gtxt = f"{g:7.3f}" if not sat else "  (sat)"
            ptxt = (f"{pw['mean_ratio']:.2f}/{pw['max_ratio']:.2f}" if not sat
                    else "  (sat)")
            ftxt = f"{pw['frac_positive']:.0%}" if not sat else " -- "
            print(f"{bits:>4} | {obs.scalars['out_delta']:10.1f} | "
                  f"{cos.avg:6.3f}/{cos.p5:6.3f}/{cos.min:6.3f} | "
                  f"{obs.cross_layer['align_mean']:6.3f} | {str(sat):>4} | "
                  f"{gtxt:>7} | {ptxt:>13} | {ftxt:>5}")

        # ---- per-pair interaction detail (non-saturated bits) ------------
        if details:
            print("\nINTERACTION DETAIL -- pairwise ratio_ij  (>1 = super-additive)")
            sig_rng = np.random.default_rng(0)
            for bits, pw in details.items():
                M = pw["ratio"]; names = subset
                matrix_store[kind][bits] = M
                flat = [(names[i], names[j], M[i, j])
                        for i in range(len(names)) for j in range(i + 1, len(names))]
                hot = max(flat, key=lambda t: t[2])
                gobs, gz, gp = core.matrix_global_significance(M, n=2000)
                gflag = "**" if gp < 0.01 else ("*" if gp < 0.05 else "  ")
                print(f"\n  [{bits}-bit]  hottest pair: L{hot[0]}xL{hot[1]} "
                      f"ratio={hot[2]:.2f}   (mean={pw['mean_ratio']:.2f})")
                print(f"  whole-matrix (look-elsewhere guard): mean={gobs:.3f} "
                      f"z={gz:.1f} p={gp:.3f} {gflag}")
                print(_fmt_ratio_matrix(names, M))

                # significance on the top-N pairs via residual-stream phase null
                if args.null_samples > 0:
                    top = sorted(flat, key=lambda t: -t[2])[:args.null_top]
                    single_vec = {}
                    def _sv(i):
                        if i not in single_vec:
                            single_vec[i] = probe.resid_delta_vec({i}, bits)
                        return single_vec[i]
                    print(f"  significance (residual-stream phase null, "
                          f"n={args.null_samples}):")
                    for a, b, r in top:
                        Eij = probe.resid_delta_vec({a, b}, bits)
                        ratio, z, p = core.pair_interaction_significance(
                            _sv(a), _sv(b), Eij, n=args.null_samples, rng=sig_rng)
                        flag = "**" if p < 0.01 else ("*" if p < 0.05 else "  ")
                        print(f"    L{a}xL{b}: resid-ratio={ratio:.2f}  z={z:6.1f}  "
                              f"p={p:.3f} {flag}")

        print("\nReading guide: trust 'pair mean/max' (only 2 layers quantized => "
              "far from saturation).\n'global' is shown for comparison but is "
              "unreliable; both are blanked once saturated.\nratio ~1 additive, "
              ">1 super-additive (interaction). frac+ = share of layer pairs that "
              "interact constructively.")

    # ---- cross-calibration reproducibility (structural vs noise) ----------
    kinds = [k for k in matrix_store if matrix_store[k]]
    if len(kinds) >= 2:
        ka, kb = kinds[0], kinds[1]
        shared_bits = sorted(set(matrix_store[ka]) & set(matrix_store[kb]), reverse=True)
        if shared_bits:
            print("\n" + "=" * 78)
            print(f"CROSS-CALIBRATION REPRODUCIBILITY  ({ka} vs {kb})")
            print("  correlation of the pairwise-ratio matrices: ~1 => the interaction")
            print("  PATTERN is structural; ~0 => per-pair scatter (noise), even if maxes")
            print("  look high. This is what separated Qwen (structural) from Gemma.")
            print("-" * 78)
            for bits in shared_bits:
                r = core.matrix_reproducibility(matrix_store[ka][bits], matrix_store[kb][bits])
                verdict = ("STRUCTURAL" if r > 0.5 else
                           "weak" if r > 0.2 else "NOISE (pattern not reproducible)")
                print(f"  {bits}-bit: pattern correlation r = {r:+.2f}   -> {verdict}")


if __name__ == "__main__":
    main()
