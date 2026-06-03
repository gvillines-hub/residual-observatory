"""
Instrument-validation tests.

These do NOT test the science (that needs real models). They construct residuals
with KNOWN structure and assert the instruments report it correctly -- i.e. the
observatory can tell additive/orthogonal noise from coupled/aligned structure.
Run: python -m tests.test_instruments
"""
import numpy as np
from residual_observatory import core


def _ok(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    assert cond, name


def make_orthogonal_stack(L=6, n=200, d=64, rng=None):
    """Independent per-layer Gaussian residuals: additive, directions ~orthogonal."""
    rng = rng or np.random.default_rng(1)
    return [rng.standard_normal((n, d)) * 0.1 for _ in range(L)]


def make_aligned_stack(L=6, n=200, d=64, rng=None):
    """A shared low-rank direction injected across depth, growing with L:
    coupled, aligned, low-rank."""
    rng = rng or np.random.default_rng(2)
    u = rng.standard_normal(d); u /= np.linalg.norm(u)
    stack = []
    for li in range(L):
        coeff = rng.standard_normal((n, 1))
        signal = coeff @ u[None] * (0.05 * (li + 1))      # grows with depth
        noise = rng.standard_normal((n, d)) * 0.01        # small isotropic
        stack.append(signal + noise)
    return stack


def test_tail_is_not_mean():
    print("test_tail_is_not_mean")
    # a distribution healthy on average but catastrophic in the tail
    x = np.concatenate([np.full(900, 0.98), np.full(100, 0.12)])
    t = core.tail_triplet(x)
    _ok("avg looks healthy (>0.85)", t.avg > 0.85)
    _ok("min exposes catastrophe (<0.2)", t.min < 0.2)
    _ok("p5 < avg (tail below mean)", t.p5 < t.avg)


def test_alignment_discriminates():
    print("test_alignment_discriminates")
    o = core.error_direction_alignment(make_orthogonal_stack())
    a = core.error_direction_alignment(make_aligned_stack())
    _ok(f"orthogonal alignment low (mean={o.mean():.3f}<0.3)", o.mean() < 0.3)
    _ok(f"aligned alignment high (mean={a.mean():.3f}>0.7)", a.mean() > 0.7)
    _ok("aligned >> orthogonal", a.mean() > o.mean() + 0.4)


def test_rank_discriminates():
    print("test_rank_discriminates")
    orth = make_orthogonal_stack()[-1]
    aln = make_aligned_stack()[-1]
    # stable_rank (||.||_F^2/||.||_2^2) is the robust low-rank read; effective_rank
    # (spectral entropy) is inflated by the many tiny noise singular values.
    sr_o = core.stable_rank(orth)
    sr_a = core.stable_rank(aln)
    _ok(f"orthogonal residual high stable-rank ({sr_o:.1f}>10)", sr_o > 10)
    _ok(f"aligned residual low stable-rank ({sr_a:.2f}<3)", sr_a < 3)


def test_amplification():
    print("test_amplification")
    amp = core.depth_amplification(make_aligned_stack())
    _ok(f"aligned error grows with depth (mean amp={amp.mean():.2f}>1)", amp.mean() > 1.0)


def test_surrogate_fires_only_on_structure():
    print("test_surrogate_fires_only_on_structure")
    # statistic: dominant-direction alignment of a 2-layer residual
    def stat(stack2):
        return core.error_direction_alignment(stack2)[0]
    rng = np.random.default_rng(7)
    # aligned pair
    u = rng.standard_normal(64); u /= np.linalg.norm(u)
    c = rng.standard_normal((200, 1))
    pair_aligned = [c @ u[None] + rng.standard_normal((200, 64)) * 0.01,
                    c @ u[None] * 1.5 + rng.standard_normal((200, 64)) * 0.01]
    pair_noise = [rng.standard_normal((200, 64)) * 0.1,
                  rng.standard_normal((200, 64)) * 0.1]

    def null_for(pair):
        # surrogate: independently permute each column of the 2nd block. This
        # destroys the cross-coordinate (rank-1) coupling -> randomizes its
        # dominant direction, while preserving each coordinate's marginal.
        # (Row-shuffling would NOT work: SVD over rows is permutation-invariant.)
        rng2 = np.random.default_rng(11)
        def s(_):
            p = pair[1].copy()
            for c in range(p.shape[1]):
                p[:, c] = rng2.permutation(p[:, c])
            return core.error_direction_alignment([pair[0], p])[0]
        return np.array([s(None) for _ in range(150)])

    z_aligned = core.zscore_vs_null(stat(pair_aligned), null_for(pair_aligned))
    z_noise = core.zscore_vs_null(stat(pair_noise), null_for(pair_noise))
    _ok(f"fires on aligned (z={z_aligned:.1f}>3)", z_aligned > 3)
    _ok(f"quiet on noise (z={z_noise:.1f}<3)", z_noise < 3)


def test_additivity_ratio():
    print("test_additivity_ratio")
    # orthogonal errors add in quadrature -> ratio ~1
    r1 = core.additivity_ratio(1.0, 1.0, np.sqrt(2.0))
    # constructive (same direction) -> ||E_ij||=2 -> ratio=2
    r2 = core.additivity_ratio(1.0, 1.0, 2.0)
    _ok(f"orthogonal ratio ~1 ({r1:.2f})", abs(r1 - 1.0) < 0.05)
    _ok(f"constructive ratio ~2 ({r2:.2f})", r2 > 1.8)


def test_placement_catches_noise_direction_error():
    print("test_placement_catches_noise_direction_error")
    rng = np.random.default_rng(3)
    # clean activations with strong signal in a few directions
    base = rng.standard_normal((300, 32))
    base[:, 0] *= 10; base[:, 1] *= 8        # high-variance signal dirs
    # error placed entirely in a LOW-variance direction (index 31)
    dh = np.zeros((300, 32)); dh[:, 31] = rng.standard_normal(300) * 0.5
    placement = core.error_placement(dh, base, k=3)
    _ok(f"error hides in noise dirs (placement={placement:.2f}<0.2)", placement < 0.2)


def test_gptq_beats_rtn_on_correlated_inputs():
    """GPTQ must achieve lower reconstruction error than RTN when inputs are
    correlated, and ~equal when uncorrelated (its defining property)."""
    import numpy as np
    from residual_observatory import gptq
    rng = np.random.default_rng(0); out, cin, n = 32, 64, 2000
    A = rng.standard_normal((cin, cin)); L = np.linalg.cholesky(A @ A.T / cin + 1e-3*np.eye(cin))
    Xc = rng.standard_normal((n, cin)) @ L.T; Hc = Xc.T @ Xc
    W = rng.standard_normal((out, cin))
    def err(Wq, X): return np.linalg.norm((W - Wq) @ X.T)
    Xtest = rng.standard_normal((n, cin)) @ L.T
    for b in (4, 3, 2):
        eg = err(gptq.gptq_quantize_layer(W, Hc, b), Xtest)
        er = err(gptq.rtn_quantize_layer(W, b), Xtest)
        assert eg < er, f"GPTQ should beat RTN on correlated inputs at {b}-bit"
    Xu = rng.standard_normal((n, cin)); Hu = Xu.T @ Xu
    Xtu = rng.standard_normal((n, cin))
    eg = err(gptq.gptq_quantize_layer(W, Hu, 3), Xtu)
    er = err(gptq.rtn_quantize_layer(W, 3), Xtu)
    assert abs(eg / er - 1.0) < 0.05, "GPTQ should ~= RTN when inputs uncorrelated"
    print("test_gptq_beats_rtn_on_correlated_inputs: PASS")


def test_gptq_blocking_matches_unblocked_reference():
    """The blocked GPTQ (mirrored by the torch GPU path) must be bit-identical to
    the unblocked numpy reference -- guards the only logic the GPU path adds."""
    import numpy as np
    from residual_observatory import gptq
    def blocked(W, H, bits, damp=0.01, blocksize=128):
        W=W.astype(np.float64).copy(); out,cols=W.shape; H=H.astype(np.float64).copy()
        d=np.diag(H); dead=d==0
        if dead.any(): H[dead,dead]=1.0; W[:,dead]=0.0
        H[np.diag_indices(cols)]+=damp*np.mean(np.diag(H))
        Hinv=np.linalg.cholesky(np.linalg.inv(H)).T
        qmax=max(2**(bits-1)-1,1); s=np.abs(W).max(1,keepdims=True)/qmax+1e-12
        Q=np.zeros_like(W)
        for i0 in range(0,cols,blocksize):
            i1=min(i0+blocksize,cols); Wb=W[:,i0:i1].copy(); Qb=np.zeros_like(Wb); Eb=np.zeros_like(Wb)
            Hb=Hinv[i0:i1,i0:i1]
            for j in range(i1-i0):
                w=Wb[:,j]; dd=Hb[j,j]; q=np.clip(np.round(w/s[:,0]),-qmax,qmax)*s[:,0]
                Qb[:,j]=q; e=(w-q)/dd
                if j+1<(i1-i0): Wb[:,j+1:]-=np.outer(e,Hb[j,j+1:])
                Eb[:,j]=e
            Q[:,i0:i1]=Qb
            if i1<cols: W[:,i1:]-=Eb@Hinv[i0:i1,i1:]
        return Q
    rng=np.random.default_rng(0)
    A=rng.standard_normal((300,300)); L=np.linalg.cholesky(A@A.T/300+1e-3*np.eye(300))
    X=rng.standard_normal((1500,300))@L.T; H=X.T@X; W=rng.standard_normal((40,300))
    for b in (4,3,2):
        ref=gptq.gptq_quantize_layer(W,H,b); blk=blocked(W,H,b)
        assert np.allclose(ref,blk,atol=1e-8), f"blocking diverges at {b}-bit"
    print("test_gptq_blocking_matches_unblocked_reference: PASS")


if __name__ == "__main__":
    for fn in [test_tail_is_not_mean, test_alignment_discriminates,
               test_rank_discriminates, test_amplification,
               test_surrogate_fires_only_on_structure, test_additivity_ratio,
               test_placement_catches_noise_direction_error,
               test_gptq_beats_rtn_on_correlated_inputs,
               test_gptq_blocking_matches_unblocked_reference]:
        fn()
    print("\nAll instrument-validation tests passed.")
