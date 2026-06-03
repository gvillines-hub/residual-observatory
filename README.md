# Residual Observatory

A small, substrate-independent toolkit for measuring the **residual** of model compression —
the part of a computation a low-precision model fails to reproduce — and, in particular,
whether quantization errors in different layers **interact** (compound) or stay independent.

It ships with the experiment it was built for: a controlled study of cross-layer
quantization-error interaction across two model families and two quantizers, with the
honest conclusion that the effect is **contingent, not universal**.

---

## TL;DR finding

Quantizing two layers of a transformer at once can degrade the output by *more* than the sum
of quantizing each alone (super-additive interaction) — implying the errors compound across
depth. We measured this directly. It is:

| Condition | 3-bit cross-input reproducibility `r` | verdict |
|---|---|---|
| **Qwen2.5-3B, RTN** (naive rounding) | **0.70** | real, reproducible, early-layer block |
| **Qwen2.5-3B, per-layer GPTQ** (good rounding) | **0.02** | collapses to noise |
| **Gemma-2-2B, RTN** | **~0** | absent (mildly *sub*-additive instead) |

Same instrument, same inputs in the first two rows — only the quantizer changed, and the
interaction went from structural (`r=0.70`) to noise (`r=0.02`). So the compounding is an
artifact of crude rounding in *some* architectures, **not** a property of competently
quantized models. Reassuring rather than alarming: with the methods practitioners actually
deploy (GPTQ and descendants), this is not a concern.

Full writeup: [`docs/preprint.md`](docs/preprint.md).

---

## What's actually here

- A **measurement instrument** (`core.py`) operating on the residual `r = X − decode(R(X))`
  as plain arrays — it doesn't care whether the residual came from quantization, an
  autoencoder, or anything else.
- An **interaction measure** (`interaction.py`): the pairwise ratio
  `ρ_ij = ‖E({i,j})‖² / (‖E({i})‖² + ‖E({j})‖²)` (≈1 additive, >1 super-additive, <1 sub-additive).
- Three **integrity guards** against fooling yourself:
  - **Saturation floor** — refuse to interpret ratios once the output is rubble.
  - **Whole-matrix look-elsewhere control** — one honest test instead of one-per-pair.
  - **Cross-input reproducibility** — correlate the interaction pattern across two disjoint
    inputs; structural patterns reproduce, noise doesn't. *This is the primary adjudicator.*
- A **phase-randomization significance null** for per-pair z-scores / p-values.
- Two quantizers behind one flag: **RTN** and a self-contained, validated **per-layer GPTQ**.
- A real-model adapter (`hf_adapter.py`) for Hugging Face causal LMs, plus a numpy toy
  transformer for offline demos and tests.

## Why the guards matter (read this if nothing else)

High-dimensional residuals make significance tests trigger-happy: with ~10⁶-dimensional error
vectors, even a ratio of 1.03 can reach `p<0.01`. So **significance alone is not evidence of a
real effect.** The cross-input reproducibility statistic exists precisely to catch this —
when per-pair significance and reproducibility disagree, reproducibility wins. The headline
finding above rests on `r`, not on any individual p-value.

---

## Install

```bash
git clone https://github.com/<you>/residual-observatory.git
cd residual-observatory
pip install -r requirements.txt
```

The core instrument needs only numpy. The real-model experiments need torch + transformers
(+ a GPU for anything past 0.5B params).

## Quickstart

Offline sanity check (no GPU, no downloads) — runs the instrument-validation tests:

```bash
python -m residual_observatory.tests.test_instruments
```

Reproduce the headline comparison on a real model (needs a ~6 GB+ GPU):

```bash
# RTN baseline — expect 3-bit reproducibility r ~ 0.70 (STRUCTURAL)
python -m residual_observatory.hf_adapter --model Qwen/Qwen2.5-3B \
    --bits 4 3 --batch 4 --seq 128 --subset-layers 0,2,4,7,10,14,21,35 --method rtn

# Good quantizer — expect 3-bit r ~ 0.02 (NOISE): the effect collapses
python -m residual_observatory.hf_adapter --model Qwen/Qwen2.5-3B \
    --bits 4 3 --batch 4 --seq 128 --subset-layers 0,2,4,7,10,14,21,35 \
    --method gptq --validate-quant

# A different architecture — expect no interaction at a clean 5-bit baseline
python -m residual_observatory.hf_adapter --model google/gemma-2-2b \
    --bits 5 4 3 --batch 4 --seq 128 --subset-layers 0,2,4,7,10,14,21,25 --dtype bfloat16
```

Read the final **CROSS-CALIBRATION REPRODUCIBILITY** block and the per-matrix whole-matrix
p-values, not the individual cells.

Key flags: `--method rtn|gptq`, `--validate-quant` (confirms GPTQ beats RTN on *your* model
before trusting any number), `--dtype` (use `bfloat16` for Gemma), `--subset-layers`,
`--null-samples`.

---

## Status & limitations

This is a **research tool with a worked example**, not a finished paper. Known bounds:

- RTN-focused; the GPTQ test is the *per-layer* form, not the full sequential pipeline
  (which compensates more, so can only agree). Full-pipeline cross-check via `gptqmodel`
  is scaffolded (`gptq_fullmodel_check.py`) but unrun (Windows build wall; trivial on Linux).
- n = 2 model families; 3–4-bit degradation regime; 6–8 sampled layers; single 16 GB GPU.
- AWQ and other quantizers untested.

The conclusion is deliberately narrow and negative-leaning. See the limitations section of
[`docs/preprint.md`](docs/preprint.md) for the full list.

## Validation

The instrument passes its full test suite (it fires only on genuinely coupled/aligned
structure and stays quiet on independent noise — checking the tail statistic, alignment and
rank discrimination, depth amplification, the surrogate null, and the additivity ratio), and
the GPTQ core is validated against its defining property (lower reconstruction error than RTN
on correlated inputs, ≈RTN on uncorrelated; blocked GPU path bit-identical to the numpy
reference). Run `python -m residual_observatory.tests.test_instruments`.

## License

MIT — see [`LICENSE`](LICENSE). (Swap if you prefer; chosen as a permissive default.)

## Citing

If this is useful, cite the repo and `docs/preprint.md`. The writeup is a working draft, not a
peer-reviewed paper.
