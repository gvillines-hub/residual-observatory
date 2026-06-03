# Cross-Layer Quantization-Error Interaction Is Architecture- and Quantizer-Contingent, Not Universal

*Working preprint draft — v1, prepared from the residual_observatory experiments. All numbers below are from runs on a single RTX 5060 Ti (16 GB); treat as a preliminary report, not a finished paper.*

---

## Abstract

Low-bit post-training quantization injects error into every layer of a transformer. A natural worry is that these per-layer errors **interact**: that quantizing two layers together degrades the output by more than the sum of quantizing each alone (super-additivity), implying that quantization error compounds across depth rather than accumulating independently. We build a substrate-independent instrument that measures this interaction directly — a normalized pairwise ratio of joint-vs-separate output perturbation — and equip it with three integrity guards (a saturation floor, a whole-matrix look-elsewhere control, and a cross-input reproducibility statistic) plus a phase-randomization significance null. Across three conditions we find: (i) in **Qwen2.5-3B under round-to-nearest (RTN)** quantization, a reproducible, statistically significant super-additive interaction concentrated in an early-layer block, switching on near 3-bit; (ii) in **Gemma-2-2B under RTN**, no such interaction — the model is instead mildly *sub*-additive (errors partially cancel), a result that survives a clean 5-bit baseline ruling out saturation; and (iii) in **Qwen2.5-3B under per-layer GPTQ** (Hessian-aware reconstruction, validated to reduce per-layer error ~7× vs RTN), the interaction's magnitude collapses and its cross-input reproducibility drops to noise. We conclude that cross-layer quantization-error compounding, as measurable here, is **contingent on both architecture and the crudeness of the quantizer** — it is a real and reproducible phenomenon under naive rounding in some model families (Qwen2.5-3B: 3-bit cross-input reproducibility r = 0.70), but a competent quantizer largely removes it (same model under per-layer GPTQ: r = 0.02), and another architecture does not exhibit it at all (Gemma-2-2B: r ≈ 0). It is therefore unlikely to be a deployment-relevant property of models quantized with methods practitioners actually use.

---

## 1. Introduction

Quantization research overwhelmingly reports a single scalar — perplexity or accuracy at *N* bits — which collapses the question "where and how does quantization hurt the model?" into "how much." A complementary view treats the **residual** of quantization, `Δh = h_quant − h_clean` at each layer, as the object of study: the part of the computation the low-precision model fails to reproduce. The premise of this work is that the *structure* of that residual — its rank, its directional alignment across depth, and especially whether per-layer errors interact — carries information that a single accuracy number discards.

The specific question here is **cross-layer error interaction**. Let `E(S)` be the output perturbation (logit-space, or last-residual-stream-space) caused by quantizing the set of layers `S` while leaving the rest in full precision. For two layers `i, j` define the interaction ratio

```
        ‖E({i,j})‖²
ρ_ij = ───────────────────
        ‖E({i})‖² + ‖E({j})‖²
```

`ρ_ij ≈ 1` means the two layers' errors combine additively (independently). `ρ_ij > 1` means **super-additive** interaction: the errors reinforce, so quantizing both together is worse than the quadrature sum — evidence that the errors share direction and compound. `ρ_ij < 1` means sub-additive: the errors partially cancel.

A prior single-model observation (an earlier project on Mistral-7B, separate codebase) suggested that quantization-error additivity breaks down somewhere in the 2–3-bit range — errors that add independently at moderate precision begin to interact as precision drops. That observation motivated the present, more careful instrument and the cross-model, cross-quantizer test of whether the effect is general. The headline finding is that **it is not**: the effect is real but contingent.

---

## 2. Method

### 2.1 The interaction instrument

For a chosen calibration input and bit-width, we cache one clean forward pass, then for each layer (and each pair of layers) in a subset we quantize only those layers' weights, run a forward pass, measure the output perturbation, and restore the weights. This yields the matrix of `ρ_ij`. We restrict to a subset of decoder blocks (typically 6–8, spanning early to late) to keep the pairwise sweep tractable and, critically, to keep each measurement far from saturation (only one or two layers quantized at a time).

### 2.2 Why a tail statistic, not a mean

Clean-vs-quant cosine similarity is reported as a triplet (mean, 5th percentile, min) over token positions, not just the mean. A model can have a healthy *average* cosine while a few token positions are catastrophically wrong; the average hides exactly the failures of interest. We require ≥256 token positions behind each distribution (a `sample_adequacy` guard) before trusting the tail, because the 5th percentile and minimum are dominated by one or two points at small sample sizes.

### 2.3 Significance: a phase-randomization null

A ratio above 1 is not automatically meaningful. For the hottest pairs we test `ρ_ij` against a surrogate null in which the two layers' error vectors are recombined with random relative phase (per-component sign flips). Under that null the cross term has mean zero, so the null ratio centers at 1; an observed ratio in its upper tail means the joint error exceeds random-phase superposition — i.e., the layers' errors genuinely share direction. We report a z-score and one-sided p-value. **Caveat made explicit:** because the residual vectors are ~10⁶-dimensional, the null is tight, so even a small ratio (e.g. 1.03) can reach p < 0.01. Significance therefore certifies "the alignment is real," not "the effect is large"; magnitude and significance must be read together.

### 2.4 Three integrity guards against fooling ourselves

1. **Saturation floor.** Once mean clean-vs-quant cosine drops below 0.3, the output is rubble and any interaction ratio on top of it compares two kinds of garbage. Such configurations are flagged and their ratios suppressed.
2. **Whole-matrix look-elsewhere control.** With ~28 pairs per run, some pair will look significant by chance. We test the *entire* matrix at once (mean off-diagonal ratio vs a sign-flip null) as a single honest "is there anything here," immune to cherry-picking the maximum.
3. **Cross-input reproducibility.** We run every condition on two disjoint calibration inputs (English prose and Python code) and correlate the two `ρ_ij` matrices. High correlation ⇒ the interaction *pattern* is a structural property of the model; near-zero ⇒ per-pair scatter (noise), even if individual maxima look high. This statistic is the primary adjudicator: when per-pair significance and reproducibility disagree, reproducibility wins.

### 2.5 Two quantizers, one instrument

- **RTN** (round-to-nearest): per-row symmetric rounding, the naive baseline.
- **Per-layer GPTQ**: Hessian-aware reconstruction. Each layer's input covariance `H = XᵀX` is captured from the *clean* model on calibration data; columns are quantized sequentially with the not-yet-quantized columns compensated for the error introduced, using the inverse-Hessian Cholesky factor. We use the *per-layer* form (no cross-layer sequential chain) deliberately, because it preserves the subset-quantize-and-revert mechanics the interaction measure requires and changes exactly one variable versus RTN: the rounding rule.

The GPTQ core was validated before use: on synthetic data it achieves strictly lower reconstruction error than RTN when inputs are correlated (ratio 0.72–0.77 across 2–4 bits) and reduces to RTN when inputs are uncorrelated (ratio ≈ 1.00), its defining property. A blocked GPU implementation was checked bit-identical to the unblocked reference. On the real model, a pre-run self-check confirmed GPTQ/RTN reconstruction-error ratios of ~0.10–0.15 on sampled layers before any interaction number was trusted.

The instrument itself passed 17 construction-validation tests (it fires on synthetically coupled/aligned residuals and stays quiet on independent noise) plus two GPTQ-specific tests.

---

## 3. Experiments and Results

All runs: batch 4 × sequence 128 (512 token positions per cosine distribution, above the adequacy floor), two calibration inputs (prose, code), measured with byte-for-byte identical instrument code; the only differences between conditions are the model, the bit-width, the quantizer, and the author-specified base-model storage precision (fp16 for Qwen, bf16 for Gemma per its authors, to avoid fp16 overflow).

### 3.1 Qwen2.5-3B, RTN — interaction present, reproducible

At 3-bit (unsaturated), the early-layer block {L0, L2, L4, L7, L10} interacts super-additively in **both** calibrations. Representative pairwise significance:

| Input | bit | mean ρ | hottest pairs (resid-ratio, z, p) |
|---|---|---|---|
| prose | 3 | 1.19 | L4×L7 (1.52, z=46.6, **p<0.01**); L0×L4 (1.29, z=14.1); L0×L7 (1.28, z=8.2) |
| code | 3 | 1.07 | L0×L7 (1.29, z=46.9, **p<0.01**); L0×L4 (1.17, z=27.2); L4×L7 (1.06, z=2.6) |
| prose | 4 | 1.00 | L0×L4 (1.11, z=12); L0×L10 (1.06, z=13) |
| code | 4 | 1.01 | L0×L4 (1.13, z=32); L0×L7 (1.12, z=23) |

5-bit is flat (mean ρ ≈ 1.00, hottest ≈ 1.03, different pair each input). The interaction switches on between 4 and 3 bits and concentrates in early layers; the final layer (L35) is inert (all pairs ≈ 0.98) in both inputs. Crucially, the cross-input reproducibility statistic confirms the pattern is structural: **3-bit r = +0.70 (STRUCTURAL)**, versus **4-bit r = +0.09 (NOISE)** — so the interaction is not merely present but reproducible across disjoint inputs precisely at the 3-bit onset, while 4-bit remains an additive shelf. The whole-matrix look-elsewhere guard is significant in **both** inputs at 3-bit (prose z=4.5 p<0.01; code z=4.0 p<0.01). The *locus* (early block) is input-invariant; the single hottest pair within it shifts by input — so the structural claim is the block, not any one pair. (An earlier sparse-subset run had mis-identified "L0×L7" as the unique hot pair; denser sampling dissolved that into the contiguous early block, a correction we record.)

### 3.2 Gemma-2-2B, RTN — interaction absent (and sub-additive)

| Input | bit | cos avg | mean ρ | whole-matrix p | reproducibility r |
|---|---|---|---|---|---|
| prose | 5 | 0.937 | 0.99 | 0.808 | **−0.07 (NOISE)** |
| code | 5 | 0.924 | 0.98 | 0.933 | (5-bit) |
| prose | 4 | 0.751 | 0.94 | 1.000 (sub-add, z≈−4.2) | **+0.01 (NOISE)** |
| code | 4 | 0.751 | 0.94 | 1.000 (sub-add, z≈−4.7) | (4-bit) |
| both | 3 | ~0.22 | — | (saturated) | — |

Gemma shows **no** super-additive interaction. Its whole-matrix control is non-significant at a clean 5-bit baseline (cos 0.92–0.94, well above the floor), and significantly **sub-additive** at 4-bit — the errors partially cancel. Cross-input reproducibility is ≈ 0 at both bit-widths. The 5-bit clean baseline rules out the obvious confound that Gemma merely saturates before the effect could appear: we can see clearly into a healthy regime, and the effect is not there. Qwen and Gemma thus differ in the **sign** of cross-layer error composition, not merely its magnitude.

### 3.3 Qwen2.5-3B, per-layer GPTQ — interaction collapses

With the validated GPTQ swapped in (everything else identical):

| Input | bit | mean ρ | whole-matrix p | reproducibility r |
|---|---|---|---|---|
| prose | 4 | 0.97 | 1.000 (sub-add) | — |
| prose | 3 | 1.03 | **0.000** (z=3.6) | **+0.02 (NOISE)** |
| code | 4 | (saturated, cos 0.29) | — | — |
| code | 3 | 1.02 | 0.071 (n.s.) | (3-bit) |

Under GPTQ the 3-bit interaction magnitude falls sharply (early-block ratios 1.3–1.8 under RTN → ≤1.2 under GPTQ). More decisively, the cross-input reproducibility collapses from **r = 0.70 (STRUCTURAL) under RTN to r = 0.02 (NOISE) under GPTQ** — same model, same inputs, only the quantizer changed — and the whole-matrix control disagrees between inputs (prose p<0.01, code p=0.07), the signature of an input-dependent, non-structural pattern. Although individual prose pairs reach high z (the tight high-dimensional null), the reproducibility guard — the same statistic that cleared Gemma and that reads 0.70 for Qwen-RTN — reports that the pattern is not structural under GPTQ. Applying that guard symmetrically, the early-block interaction does **not** robustly survive Hessian-aware quantization.

---

## 4. Discussion

The three conditions together support a single, bounded claim: **super-additive cross-layer quantization-error interaction is contingent, not universal.**

- It is **architecture-dependent.** Present and reproducible in Qwen2.5-3B; absent in Gemma-2-2B, which is instead mildly sub-additive. The two model families differ in the sign of how per-layer errors compose. Candidate mechanistic explanations (untested here) include differences in normalization placement, Gemma's attention/logit soft-capping, and activation-outlier structure.
- It is **quantizer-dependent.** Even within Qwen, the effect largely vanishes when naive rounding is replaced by Hessian-aware per-layer reconstruction. This strongly suggests the RTN interaction is an artifact of correlated rounding error that a competent quantizer's per-layer compensation absorbs, rather than an intrinsic compounding that any low-bit model would exhibit.

The practical implication is reassuring rather than alarming: for models quantized with methods practitioners actually deploy (GPTQ and its descendants), cross-layer error compounding of the kind measurable here is not a robust concern. The phenomenon is real and reproducible under plain RTN in some architectures, which makes it scientifically interesting as a probe of how rounding error correlates across depth — but it does not generalize to the deployment regime.

---

## 5. Limitations

1. **RTN-centric; per-layer (not full-pipeline) GPTQ.** The GPTQ test uses the per-layer reconstruction form, chosen because it changes one variable and fits the subset-revert design. The full deployed GPTQ pipeline adds a *sequential* cross-layer compensation chain on top, which compensates more, not less — so it cannot revive an interaction that per-layer GPTQ already dissolves, and we expect (but have not run) it to agree. A full-pipeline cross-check (e.g. via the `gptqmodel` library) was attempted but not completed due to a Windows build-dependency failure; it remains the natural confirmatory step.
2. **n = 2 architectures.** Two model families (plus one prior single-model observation on a third). "Architecture-dependent" is supported directionally, not exhaustively; AWQ and other quantizers are untested.
3. **Degradation zone.** The effect lives in the 3–4-bit regime where the models are already substantially degraded (4-bit mean cosine 0.46–0.75). Conclusions concern that regime, not 8-bit deployment.
4. **Small subset.** 6–8 of 26–36 layers were sampled; a hotter pair could exist among unsampled layers. The early-block locus is robust to denser sampling within the sampled range but not exhaustively mapped.
5. **Magnitude vs significance.** High-dimensional residuals give a tight null; small ratios can be significant. We mitigate with the whole-matrix and reproducibility guards (the latter is the primary adjudicator), but per-pair p-values should never be read in isolation.

---

## 6. Conclusion

Treating the quantization residual as an object of study, and measuring cross-layer error interaction against explicit nulls and reproducibility controls, yields a clean negative-leaning result: the super-additive compounding observable under RTN in Qwen2.5-3B is real and reproducible but **does not generalize** — it is absent in Gemma-2-2B (which cancels rather than compounds) and is removed by Hessian-aware quantization in Qwen itself. Cross-layer quantization-error compounding is thus contingent on architecture and on the crudeness of the quantizer, and is unlikely to be a deployment-relevant property of competently quantized models. The result was reached by registering predictions in advance, running identical measurement code across conditions, and letting the reproducibility guard adjudicate — including retiring two earlier, more exciting readings (a spurious single "hottest pair," and an apparent deployment-relevant effect) when the controls said to.

---

## Appendix A — Instrument validation summary

- 17 construction tests: tail-vs-mean, alignment discrimination (orthogonal 0.14 vs aligned 0.998), stable-rank discrimination, depth amplification, surrogate fires only on structure (z=9.7 vs 1.1), additivity ratio (orthogonal 1.00 vs constructive 2.00), error-placement.
- GPTQ core: lower reconstruction error than RTN on correlated synthetic inputs (0.72–0.77×), ≈ RTN on uncorrelated (1.00×); blocked GPU implementation bit-identical to unblocked reference; on-model self-check GPTQ/RTN ≈ 0.10–0.15.

## Appendix B — Reproducibility checklist

- Models: `Qwen/Qwen2.5-3B` (fp16), `google/gemma-2-2b` (bf16).
- Calibration: prose and code texts, batch 4 × seq 128 = 512 positions.
- Subsets: evenly-spaced or explicit early-weighted (e.g. {0,2,4,7,10,14,21,35}).
- Quantizers: per-row symmetric RTN; per-layer GPTQ (damping 1%), clean-model Hessians.
- Guards: saturation floor (mean cos < 0.3), whole-matrix sign-flip null (n=2000), cross-input matrix correlation, per-pair phase-randomization null (n=300).
- Single GPU, 16 GB; GPTQ weights precomputed once per layer per bit-width (per-layer GPTQ is subset-independent), Hessians freed one layer at a time to bound memory.
