"""
Track 2 -- full-library GPTQ vs RTN-all whole-model residual-fingerprint check.

This is the SEPARATE cross-check to the per-layer epsilon_ij experiment. It does
NOT measure pairwise interaction (full GPTQ's sequential compensation chain does
not fit the subset-revert framework). Instead it asks the blunt question:

    Does the *real deployed* GPTQ pipeline leave the same per-layer residual
    fingerprint that plain RTN does -- in particular the early-layer structure
    we saw in Qwen -- or does its error compensation flatten it?

It quantizes the whole model two ways and compares, layer by layer, the residual
Delta-h = h_quant - h_clean:
    * norm of Delta-h per layer        (how much error each layer carries)
    * mean clean-vs-quant cosine       (saturation check)
    * top-singular-value energy frac   (is the residual low-rank / structured?)
    * depth alignment of error dirs    (do adjacent layers' errors point the same way?)

Usage:
    python -m residual_observatory.gptq_fullmodel_check \
        --model Qwen/Qwen2.5-3B --bits 4 --batch 4 --seq 128 --dtype bfloat16

Requires: gptqmodel (see install notes printed on ImportError).
"""
from __future__ import annotations
import argparse
import numpy as np

from residual_observatory import core
from residual_observatory.hf_adapter import (
    _HAVE_TORCH, ResidualCapture, build_calib, quantize_model_, restore_model_,
)


def _per_layer_fingerprint(clean, quant):
    """Return per-layer (norm, mean_cos, top_sv_energy) and cross-layer error align."""
    rows = []
    dh_list = []
    for c, q in zip(clean, quant):
        dh = q - c
        dh_list.append(dh)
        norm = float(np.linalg.norm(dh))
        cos = core.clean_quant_cosine(c, q).avg
        # top singular-value energy fraction of the residual (structure vs spread)
        d = dh - dh.mean(0, keepdims=True)
        try:
            sv = np.linalg.svd(d, compute_uv=False)
            top = float(sv[0] ** 2 / max(np.sum(sv ** 2), 1e-12))
        except np.linalg.LinAlgError:
            top = float("nan")
        rows.append((norm, cos, top))
    align = core.error_direction_alignment(dh_list)   # adjacent-layer dir cosine
    return rows, align


def _run_rtn(model, ids, bits):
    import torch
    model.eval()
    with torch.no_grad():
        with ResidualCapture(model) as cap:
            model(ids)
        clean = cap.acts
        saved = quantize_model_(model, bits, None, method="rtn")
        with ResidualCapture(model) as cap:
            model(ids)
        quant = cap.acts
        restore_model_(model, saved)
    return clean, quant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--calib", default="prose")
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"],
                    default="float16")
    args = ap.parse_args()

    assert _HAVE_TORCH, "pip install torch transformers accelerate"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
              "float32": torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # ---- RTN-all fingerprint (uses the validated in-house quantizer) ---------
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=_dtype,
                                                 device_map="auto")
    ids = build_calib(tok, args.calib, args.batch, args.seq).to(model.device)
    clean, quant_rtn = _run_rtn(model, ids, args.bits)
    rtn_rows, rtn_align = _per_layer_fingerprint(clean, quant_rtn)
    del model
    torch.cuda.empty_cache()

    # ---- GPTQ-all fingerprint via the real deployed pipeline -----------------
    try:
        from gptqmodel import GPTQModel, QuantizeConfig
    except ImportError:
        print("\n[Track 2] gptqmodel not installed. Install with:")
        print("    pip install gptqmodel --no-build-isolation")
        print("  If that fails to build on Windows, see the fallback in the chat.")
        print("  (Track 1 --method gptq does NOT need gptqmodel; it is self-contained.)")
        return

    # calibration text -> list of strings for the library
    calib_text = tok.decode(ids.reshape(-1).tolist())
    cfg = QuantizeConfig(bits=args.bits, group_size=128)
    gptq_model = GPTQModel.load(args.model, cfg)
    gptq_model.quantize([calib_text], batch_size=1)
    # run the quantized model to capture residuals against the SAME clean ref
    hf = gptq_model.model
    hf.eval()
    with torch.no_grad(), ResidualCapture(hf) as cap:
        hf(ids.to(next(hf.parameters()).device))
    quant_gptq = cap.acts
    gptq_rows, gptq_align = _per_layer_fingerprint(clean, quant_gptq)

    # ---- report -------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"FULL-MODEL RESIDUAL FINGERPRINT  ({args.model}, {args.bits}-bit, "
          f"calib={args.calib})")
    print("  per layer: |dh| (error size), cos (saturation), top-SV (structure)")
    print("=" * 78)
    print(f"{'layer':>5} | {'RTN |dh|':>10} {'GPTQ |dh|':>10} | "
          f"{'RTN cos':>8} {'GPTQ cos':>8} | {'RTN topSV':>9} {'GPTQ topSV':>10}")
    print("-" * 78)
    for i, (r, g) in enumerate(zip(rtn_rows, gptq_rows)):
        print(f"{i:>5} | {r[0]:10.1f} {g[0]:10.1f} | {r[1]:8.3f} {g[1]:8.3f} | "
              f"{r[2]:9.3f} {g[2]:10.3f}")
    print("-" * 78)
    print("adjacent-layer error-direction alignment (early layers = first values):")
    print(f"  RTN : {np.round(rtn_align[:8], 3)}")
    print(f"  GPTQ: {np.round(gptq_align[:8], 3)}")
    print("\nReading: if GPTQ shrinks |dh| AND flattens the early-layer top-SV/align "
          "structure,\ncompensation absorbs the compounding. If GPTQ shrinks |dh| but "
          "the early-layer\nstructure persists, the interaction survives a real "
          "deployed quantizer.")


if __name__ == "__main__":
    main()
