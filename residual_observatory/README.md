# residual_observatory

A substrate-independent toolkit for **measuring the structure a lossy model
throws away** — the residual `r = X − decode(R(X))`. Lead substrate: **LLM
quantization**, where `r = h_quant − h_clean`. The same instruments run on any
`Δh`.

This is the working implementation of the *Measuring the Discard* framework.
It encodes three disciplines as code, not prose:

1. **The detection statistic is a tail functional, never the mean.** Every
   distributional read returns an `(avg, p5, min)` triplet. "The average is a
   liar."
2. **The multiscale operator is the depth-wise error-direction cosine.**
   Aligned across depth ⇒ errors compound; orthogonal ⇒ they wash out.
3. **Detection is always relative to a surrogate null** — a z-score and a tail
   p-value against destroyed-structure surrogates, not an absolute threshold.

## What is validated in this package vs. what needs your GPU

| Component | Status | How it was checked |
|---|---|---|
| Core primitives (`core.py`) | **validated** | `tests/test_instruments.py` — 17 assertions on residuals with *known* structure; instruments discriminate aligned/coupled from additive/orthogonal noise |
| Observatory + discovery + RTN | **validated (runs)** | `demo.py` runs the full loop on a real numpy transformer's clean-vs-quant `Δh` |
| Confirmatory `ε_ij` / additivity | **validated (runs)** | `demo.py` computes per-bit additivity ratio and the pairwise matrix |
| Findings (F1/F2-type results) | **NOT here** | random toy weights have no learned structure; meaningful results require a trained model via `hf_adapter.py` |

The toy transformer validates the **instrument**, not the **science**. The
science needs real models.

## Quick start (here, CPU)

```bash
pip install numpy scikit-learn scipy
python -m residual_observatory.tests.test_instruments     # prove the instruments
python -m residual_observatory.demo                       # full pipeline, toy net
```

## Real models (your GPU)

```bash
pip install torch transformers accelerate
python -m residual_observatory.hf_adapter --model mistralai/Mistral-7B-v0.3 --bits 5 4 3 2
```

`hf_adapter.collect_residuals(model, input_ids, bits, which_layers=...)` returns
`(dh_by_layer, clean_by_layer, quant_by_layer, out_delta)` — exactly what
`observatory.observe(...)` and `interaction.epsilon_matrix(...)` consume, so the
entire core runs unchanged on real activations.

## Module map

```
core.py          tail stats, residual geometry, precision-weighted surprise,
                 depth amplification + error-direction alignment, surrogate null
quantize.py      RTN per-row quantization (numpy)
observatory.py   the exploratory probe battery -> observation tensor
discovery.py     PCA / clustering / probe-vs-damage correlation over the tensor
interaction.py   confirmatory ε_ij matrix + whole-network additivity ratio
toy_transformer.py  minimal numpy transformer (demo substrate only)
hf_adapter.py    torch hooks for real HuggingFace models (run on GPU)
demo.py          end-to-end run on the toy net
tests/           instrument-validation tests
```

## The architecture (exploratory → confirmatory)

The observatory casts a wide net (many readings per config, no hypothesis
attached), `discovery` mines it for unpredicted structure, and the candidates
are handed to the precise, hypothesis-bound `ε_ij` check. A pipeline with only
the confirmatory half can verify but never discover.

## Honest scope

Carrying the lab-notebook discipline: this measures structure relative to a
stated model, with a surrogate null. It cannot detect structure for which no
detector exists — a residual passing every test is observationally identical to
noise until a new detector is built. Each detector you add is one more named
unknown you can chase; the residual that survives all of them is the frontier.

To test the science honestly on real models, the open gaps remain: multi-model
generalization (n=1 supports no general claim), RTN vs deployed PTQ
(GPTQ/AWQ/QuIP add error compensation — swap into `hf_adapter`), and a
demonstrated payoff (an interaction-aware allocator that beats the additive one).
```
```
