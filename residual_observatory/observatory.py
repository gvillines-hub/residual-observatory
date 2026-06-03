"""
The wide-spectrum residual observatory (the EXPLORATORY half).

For each configuration it records many readings per layer with no hypothesis
attached to most of them, stacks them into one observation tensor, and hands
that to discovery.py to mine for structure nobody predicted. The confirmatory
epsilon_ij measure (interaction.py) then quantifies the survivors.

Every probe that produces a distribution reports its tail, not its mean.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Sequence
from . import core


# the probe battery: name -> scalar reading from (dh, clean) for one layer
def _layer_probes(dh: np.ndarray, clean: np.ndarray, quant: np.ndarray) -> dict[str, float]:
    cos = core.clean_quant_cosine(clean, quant)
    mag = core.magnitude_ratio(clean, quant)
    return {
        # geometry (function output)
        "cos_avg": cos.avg, "cos_p5": cos.p5, "cos_min": cos.min,   # tail discipline
        "mag_avg": mag.avg, "mag_min": mag.min,
        # residual structure
        "err_norm": float(np.linalg.norm(dh)),
        "stable_rank": core.stable_rank(dh),
        "eff_rank": core.effective_rank(dh),
        "placement": core.error_placement(dh, clean),   # signal vs noise dirs
    }


@dataclass
class Observation:
    """One configuration's full spectrum."""
    config: dict
    per_layer: list[dict]                 # [L] of probe dicts
    cross_layer: dict                     # depth amplification + alignment summaries
    scalars: dict = field(default_factory=dict)   # config-level (e.g. out_delta)


def observe(config: dict,
            dh_by_layer: Sequence[np.ndarray],
            clean_by_layer: Sequence[np.ndarray],
            quant_by_layer: Sequence[np.ndarray],
            scalars: dict | None = None) -> Observation:
    """Run the full probe battery for one configuration."""
    per_layer = [_layer_probes(dh, cl, q)
                 for dh, cl, q in zip(dh_by_layer, clean_by_layer, quant_by_layer)]
    amp = core.depth_amplification(dh_by_layer)
    align = core.error_direction_alignment(dh_by_layer)
    cross = {
        "amp_max": float(amp.max()) if amp.size else 0.0,
        "amp_mean": float(amp.mean()) if amp.size else 0.0,
        "align_max": float(align.max()) if align.size else 0.0,
        "align_mean": float(align.mean()) if align.size else 0.0,
        "_amp": amp, "_align": align,
    }
    return Observation(config=config, per_layer=per_layer,
                       cross_layer=cross, scalars=scalars or {})


def to_tensor(observations: Sequence[Observation]) -> tuple[np.ndarray, list[str], list[dict]]:
    """
    Flatten observations into a [n_config, n_feature] matrix for discovery,
    plus the feature names and the per-config metadata.

    Features = (per-layer probes flattened across layers) + (cross-layer summaries).
    """
    feat_names: list[str] = []
    # build names from the first observation
    o0 = observations[0]
    for li, pl in enumerate(o0.per_layer):
        for k in pl:
            feat_names.append(f"L{li}.{k}")
    for k in o0.cross_layer:
        if not k.startswith("_"):
            feat_names.append(f"x.{k}")

    rows, meta = [], []
    for o in observations:
        row = []
        for pl in o.per_layer:
            row.extend(pl[k] for k in pl)
        row.extend(o.cross_layer[k] for k in o.cross_layer if not k.startswith("_"))
        rows.append(row)
        meta.append({**o.config, **o.scalars})
    return np.asarray(rows, float), feat_names, meta
