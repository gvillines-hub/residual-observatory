"""
The discovery layer.

Takes the observation tensor [n_config, n_feature] and hunts for structure that
nobody asked for:
  * PCA over probe space -- which probe combinations explain config-to-config
    variance.
  * KMeans over configs -- do configurations fall into regimes (e.g. an additive
    cluster vs a broken-additivity cluster)?
  * Probe-vs-damage correlation -- which probe predicts a target (e.g. output
    error) better than naive sensitivity does. THIS is where a probe you never
    hypothesized announces itself.

Surfaced candidates are meant to be handed to the confirmatory epsilon_ij check.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


@dataclass
class DiscoveryReport:
    pca_explained: np.ndarray            # variance ratio per component
    top_loadings: list[list[tuple[str, float]]]   # per PC: top features
    clusters: np.ndarray                 # cluster id per config
    damage_corr: list[tuple[str, float]] # features ranked by |corr| with target

    def summary(self, n=8) -> str:
        lines = ["Discovery report", "-" * 60]
        ev = ", ".join(f"PC{i+1}={v:.0%}" for i, v in enumerate(self.pca_explained[:4]))
        lines.append(f"PCA variance: {ev}")
        for i, loads in enumerate(self.top_loadings[:2]):
            terms = ", ".join(f"{n}({w:+.2f})" for n, w in loads[:5])
            lines.append(f"  PC{i+1} driven by: {terms}")
        uniq, cnt = np.unique(self.clusters, return_counts=True)
        lines.append(f"Config clusters: " + ", ".join(f"#{u}:{c}" for u, c in zip(uniq, cnt)))
        lines.append("Top probe<->damage correlations:")
        for name, c in self.damage_corr[:n]:
            lines.append(f"  {name:24s} r={c:+.3f}")
        return "\n".join(lines)


def discover(X: np.ndarray, feat_names: list[str],
             target: np.ndarray | None = None,
             n_clusters: int = 2, seed: int = 0) -> DiscoveryReport:
    """
    X      : [n_config, n_feature] observation tensor
    target : optional [n_config] damage signal (e.g. output error) to correlate
    """
    X = np.asarray(X, float)
    # guard against constant / nan columns
    keep = np.isfinite(X).all(0) & (X.std(0) > 1e-9)
    Xk = X[:, keep]
    names = [n for n, k in zip(feat_names, keep) if k]
    Xs = StandardScaler().fit_transform(Xk)

    ncomp = min(Xs.shape[0] - 1, Xs.shape[1], 6)
    ncomp = max(ncomp, 1)
    pca = PCA(n_components=ncomp).fit(Xs)
    loadings = []
    for comp in pca.components_:
        order = np.argsort(-np.abs(comp))
        loadings.append([(names[j], float(comp[j])) for j in order])

    k = min(n_clusters, Xs.shape[0])
    clusters = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Xs)

    damage_corr: list[tuple[str, float]] = []
    if target is not None:
        t = np.asarray(target, float)
        t = (t - t.mean()) / (t.std() + 1e-12)
        for j, nm in enumerate(names):
            col = Xs[:, j]
            r = float((col * t).mean())     # standardized -> correlation
            damage_corr.append((nm, r))
        damage_corr.sort(key=lambda kv: -abs(kv[1]))

    return DiscoveryReport(pca.explained_variance_ratio_, loadings, clusters, damage_corr)
