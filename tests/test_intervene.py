"""Unit tests for intervention helpers (pure linalg; no model, no data)."""
import torch

from intervene import ablate


def _orthonormal(d, r, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, r, generator=g))
    return Q[:, :r]


def test_ablate_lam_zero_is_identity():
    d, r = 16, 4
    M = _orthonormal(d, r)
    h = torch.randn(5, d, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(ablate(h, M, lam=0.0), h, atol=1e-6)


def test_ablate_lam_one_matches_full_removal():
    d, r = 16, 4
    M = _orthonormal(d, r)
    h = torch.randn(5, d, generator=torch.Generator().manual_seed(2))
    expected = h - (h @ M) @ M.T
    assert torch.allclose(ablate(h, M, lam=1.0), expected, atol=1e-6)
    # default lam is 1.0
    assert torch.allclose(ablate(h, M), expected, atol=1e-6)


def test_ablate_lam_one_removes_subspace_component():
    d, r = 16, 4
    M = _orthonormal(d, r)
    h = torch.randn(5, d, generator=torch.Generator().manual_seed(3))
    out = ablate(h, M, lam=1.0)
    # residual should have no component in span(M)
    assert torch.allclose(out @ M, torch.zeros(5, r), atol=1e-5)


def test_ablate_lam_scales_linearly():
    d, r = 16, 4
    M = _orthonormal(d, r)
    h = torch.randn(5, d, generator=torch.Generator().manual_seed(4))
    comp = (h @ M) @ M.T
    for lam in (0.25, 0.5, 0.75, 1.25):
        assert torch.allclose(ablate(h, M, lam=lam), h - lam * comp, atol=1e-6)
