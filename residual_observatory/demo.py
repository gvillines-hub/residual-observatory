"""
End-to-end demonstration on the numpy toy transformer.

Runs the full framework loop on REAL clean-vs-quant Delta-h (with a genuine depth
axis), exactly as the pipeline would run on a HuggingFace model -- only the
substrate is a small CPU net instead of Mistral-7B.

  exploratory observatory  ->  observation tensor  ->  discovery
  confirmatory epsilon_ij   ->  global additivity ratio per bit-width

NOTE ON SCIENCE: the toy net has random weights, so do NOT read the numbers as
findings. This shows the instruments RUN on real residuals and that the
confirmatory/exploratory architecture is wired correctly. Swap in hf_adapter.py
on your GPU for results that mean something.
"""
import numpy as np
from residual_observatory import core, quantize, observatory, discovery, interaction
from residual_observatory.toy_transformer import ToyTransformer, residual_stream_delta


def run(seed=0):
    rng = np.random.default_rng(seed)
    model = ToyTransformer(n_layers=6, d_model=64, n_heads=4, d_ff=256, seed=seed)
    tokens = rng.integers(0, model.V, size=(8, 32))
    clean_params = model.params
    bit_widths = [5, 4, 3, 2]

    print("=" * 70)
    print("RESIDUAL OBSERVATORY -- end-to-end demo (toy transformer, random weights)")
    print("=" * 70)

    # ---- 1. exploratory sweep: one full spectrum per bit-width -----------
    observations = []
    for bits in bit_widths:
        qparams = quantize.quantize_params(clean_params, bits)              # all layers
        dh, clean, out_delta = residual_stream_delta(model, tokens, clean_params, qparams)
        _, quant_acts = model.forward(tokens, qparams)
        quant = [a.reshape(-1, model.d) for a in quant_acts]
        obs = observatory.observe({"bits": bits}, dh, clean, quant,
                                  scalars={"out_delta": out_delta})
        observations.append(obs)
        cos = core.clean_quant_cosine(clean[-1], quant[-1])
        print(f"\n[{bits}-bit]  output |Delta| = {out_delta:8.3f}")
        print(f"   last-layer cosine  Avg/P5/Min = "
              f"{cos.avg:.4f} / {cos.p5:.4f} / {cos.min:.4f}   <- the average is a liar")
        print(f"   depth alignment    mean={obs.cross_layer['align_mean']:.3f}  "
              f"max={obs.cross_layer['align_max']:.3f}   "
              f"(aligned=>compound, orthogonal=>wash out)")
        print(f"   depth amplification mean={obs.cross_layer['amp_mean']:.3f}")

    # ---- 2. confirmatory: whole-network additivity per bit-width ---------
    print("\n" + "-" * 70)
    print("CONFIRMATORY -- whole-network additivity ratio  ||E_all||^2 / sum||E_i||^2")
    print("   (~1 = additive ;  >1 = super-additive interaction)")
    for bits in bit_widths:
        def out_err(which, b=bits):
            qp = quantize.quantize_params(clean_params, b, which=which)
            _, _, od = residual_stream_delta(model, tokens, clean_params, qp)
            return od
        ratio = interaction.global_additivity(model.layer_names(), out_err)
        print(f"   {bits}-bit:  global additivity ratio = {ratio:.3f}")

    # ---- 3. confirmatory: pairwise epsilon_ij at the most aggressive bit --
    bits = bit_widths[-1]
    def out_err2(which):
        qp = quantize.quantize_params(clean_params, bits, which=which)
        _, _, od = residual_stream_delta(model, tokens, clean_params, qp)
        return od
    em = interaction.epsilon_matrix(model.layer_names(), out_err2)
    print(f"\n   {bits}-bit pairwise epsilon_ij:  mean ratio={em['mean_ratio']:.3f}, "
          f"fraction positive (constructive)={em['frac_positive_eps']:.0%}")

    # ---- 4. discovery: mine the observation tensor -----------------------
    X, names, meta = observatory.to_tensor(observations)
    target = np.array([m["out_delta"] for m in meta])     # damage signal
    print("\n" + "-" * 70)
    rep = discovery.discover(X, names, target=target, n_clusters=2)
    print(rep.summary(n=6))

    print("\n" + "=" * 70)
    print("Pipeline ran end-to-end on real clean-vs-quant residuals.")
    print("For meaningful findings, point hf_adapter.py at a trained model on GPU.")
    print("=" * 70)


if __name__ == "__main__":
    run()
