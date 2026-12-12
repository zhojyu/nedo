"""Property-based physics & numerical invariant tests powered by ``hypothesis``.

Runs on CPU in <3s as part of ``just check-fast`` to fuzz extreme stiffness spans,
SO(3) rotations, Newton's 3rd Law momentum conservation, Krylov wraparound stability,
Lamé material positivity, and ``GeneralistConfig`` serialization round-trips.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nedo.config import TetMaterial
from nedo.nn.features import SECANT_DIM, _secant_channels
from nedo.nn.multigrid import MultigridOptimizer
from nedo.state import History
from nedo.train.multiphysics.config import (
    GeneralistConfig,
    dump_generalist_yaml,
    load_generalist_yaml,
)

# Shared deterministic Hypothesis settings: fast enough for `just check-fast` while covering edge cases.
_FAST_SETTINGS = settings(
    max_examples=35,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _quat_to_rotmat(w: float, x: float, y: float, z: float) -> torch.Tensor:
    q = torch.tensor([w, x, y, z], dtype=torch.float64)
    n = q.norm()
    if float(n) < 1e-8:
        return torch.eye(3, dtype=torch.float32)
    w_, x_, y_, z_ = (q / n).tolist()
    r = torch.tensor(
        [
            [1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)],
            [2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w_)],
            [2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)],
        ],
        dtype=torch.float32,
    )
    return r


def _make_spd_hess6(n: int, seed: int, log10_stiff_lo: float, log10_stiff_hi: float) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn((n, 3, 3), generator=g)
    h = a @ a.transpose(-1, -2) + 0.5 * torch.eye(3)[None]
    scales = torch.pow(10.0, torch.linspace(log10_stiff_lo, log10_stiff_hi, n))[:, None, None]
    h = h * scales
    return torch.stack((h[:, 0, 0], h[:, 1, 1], h[:, 2, 2], h[:, 0, 1], h[:, 0, 2], h[:, 1, 2]), dim=-1)


@pytest.mark.cpu
@_FAST_SETTINGS
@given(
    n=st.integers(min_value=4, max_value=24),
    seed=st.integers(min_value=0, max_value=10_000),
    log10_scale=st.floats(min_value=-3.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    log10_span=st.floats(min_value=0.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    pin_count=st.integers(min_value=0, max_value=3),
    qw=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    qx=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    qy=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    qz=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_secant_channels_scale_and_so3_invariance(
    n: int,
    seed: int,
    log10_scale: float,
    log10_span: float,
    pin_count: int,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
) -> None:
    """_secant_channels must be finite, pin-zeroed, positive-scale invariant, and SO(3)-invariant in scalar slots."""
    gen = torch.Generator().manual_seed(seed)
    grad = torch.randn((n, 3), generator=gen) * 5.0
    prev_grad = torch.randn((n, 3), generator=gen) * 5.0
    prev_upd = torch.randn((n, 3), generator=gen) * 1e-2
    h6 = _make_spd_hess6(n, seed + 1, 0.0, log10_span)
    pinned = torch.zeros((n, 1), dtype=torch.bool)
    if pin_count > 0:
        pinned[: min(pin_count, n)] = True

    f0 = _secant_channels(grad, prev_grad, prev_upd, h6, pinned)
    assert f0.shape == (n, SECANT_DIM)
    assert bool(torch.isfinite(f0).all())
    if pin_count > 0:
        assert bool((f0[: min(pin_count, n)] == 0.0).all())

    # Exact positive scale invariance: (c*g, c*g_prev, s, c*H) -> identical channels.
    c = 10.0**log10_scale
    f_scaled = _secant_channels(c * grad, c * prev_grad, prev_upd, c * h6, pinned)
    assert bool(torch.isfinite(f_scaled).all())
    assert float((f0 - f_scaled).abs().max().item()) < 5e-4

    # Exact SO(3) invariance of the 3 scalar curvature/overshoot channels.
    rot = _quat_to_rotmat(qw, qx, qy, qz)
    h_mat = torch.zeros((n, 3, 3))
    h_mat[:, 0, 0], h_mat[:, 1, 1], h_mat[:, 2, 2] = h6[:, 0], h6[:, 1], h6[:, 2]
    h_mat[:, 0, 1] = h_mat[:, 1, 0] = h6[:, 3]
    h_mat[:, 0, 2] = h_mat[:, 2, 0] = h6[:, 4]
    h_mat[:, 1, 2] = h_mat[:, 2, 1] = h6[:, 5]
    h_rot = rot[None] @ h_mat @ rot.T[None]
    h6_rot = torch.stack(
        (h_rot[:, 0, 0], h_rot[:, 1, 1], h_rot[:, 2, 2], h_rot[:, 0, 1], h_rot[:, 0, 2], h_rot[:, 1, 2]),
        dim=-1,
    )
    f_rot = _secant_channels(grad @ rot.T, prev_grad @ rot.T, prev_upd @ rot.T, h6_rot, pinned)
    assert float((f0[:, 3:] - f_rot[:, 3:]).abs().max().item()) < 5e-4


@pytest.mark.cpu
@_FAST_SETTINGS
@given(
    n=st.integers(min_value=4, max_value=32),
    seed=st.integers(min_value=0, max_value=10_000),
    is_boundary=st.booleans(),
    has_pin=st.booleans(),
    inertia_span=st.floats(min_value=0.0, max_value=4.0, allow_nan=False, allow_infinity=False),
)
def test_momentum_conservation_invariants_and_packed_parity(
    n: int,
    seed: int,
    is_boundary: bool,
    has_pin: bool,
    inertia_span: float,
) -> None:
    """Newton's 3rd Law projection preserves free-axis linear momentum, respects frame boundary/pins, and matches packed."""
    gen = torch.Generator().manual_seed(seed)
    inertia = torch.pow(10.0, torch.linspace(0.0, inertia_span, n))
    pinned = torch.zeros(n, dtype=torch.bool)
    if has_pin:
        pinned[0] = True

    # Zero-net-force internal gradient: sum_i g_i = 0, and s_prev causes pure inertial dG = sum_i I_i s_i.
    g_raw = torch.randn((1, n, 3), generator=gen)
    g_raw = g_raw - g_raw.mean(dim=1, keepdim=True)
    s_prev = torch.randn((1, n, 3), generator=gen) * 0.05 + 0.02
    g_prev = g_raw - (inertia[None, :, None] * s_prev)
    u_in = torch.randn((1, n, 3), generator=gen) * 0.1
    if has_pin:
        u_in[:, pinned] = 0.0

    hist = History(
        last_gradient=g_prev,
        last_update=s_prev,
        log_scale=torch.zeros((1, 1, 3)),
        latent=None,
        ext_force_seen=torch.zeros((3,), dtype=torch.bool),
    )
    fb = torch.tensor(is_boundary, dtype=torch.bool)
    u_out, next_ext = MultigridOptimizer._apply_momentum_conservation_single(
        u_in, g_raw, inertia, pinned, history=hist, is_frame_boundary=fb
    )
    assert bool(torch.isfinite(u_out).all())
    assert next_ext is not None

    if has_pin:
        assert bool((u_out[:, pinned] == 0.0).all())
        assert float((u_out - u_in).abs().max().item()) < 1e-6
    elif is_boundary:
        assert not bool(next_ext.any())
        assert float((u_out - u_in).abs().max().item()) < 1e-6
    else:
        assert not bool(next_ext.any())
        # Free-axis linear momentum residual sum_i I_i u_i + sum_i g_i must be zeroed.
        mom_res = (inertia[:, None] * u_out[0]).sum(dim=0) + g_raw[0].sum(dim=0)
        assert float(mom_res.abs().max().item()) < 1e-3 * float(inertia.sum().item())

        # Single vs packed parity on an unpinned non-boundary graph.
        lengths = torch.tensor([n], dtype=torch.long)
        node_ids = torch.zeros((n,), dtype=torch.long)
        u_packed = MultigridOptimizer._apply_momentum_conservation_packed(
            u_in[0], g_raw[0], inertia, pinned, lengths, node_ids, previous_gradient=g_prev[0], previous_update=s_prev[0]
        )
        assert float((u_packed - u_out[0]).abs().max().item()) < 1e-5


@pytest.mark.cpu
@_FAST_SETTINGS
@given(
    n=st.integers(min_value=4, max_value=24),
    seed=st.integers(min_value=0, max_value=10_000),
    jump_scale=st.floats(min_value=1e2, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_frame_boundary_never_latches_ext_force_seen(n: int, seed: int, jump_scale: float) -> None:
    """Cross-frame gradient jumps of arbitrary magnitude must never latch ext_force_seen when is_frame_boundary=True."""
    gen = torch.Generator().manual_seed(seed)
    inertia = torch.ones(n)
    pinned = torch.zeros(n, dtype=torch.bool)
    s_prev = torch.full((1, n, 3), 1e-3)
    g_prev = torch.randn((1, n, 3), generator=gen)
    g_new = g_prev + jump_scale
    u_in = torch.randn((1, n, 3), generator=gen) * 1e-2
    hist = History(
        last_gradient=g_prev,
        last_update=s_prev,
        log_scale=torch.zeros((1, 1, 3)),
        latent=None,
        ext_force_seen=torch.zeros((3,), dtype=torch.bool),
    )
    u_out, next_ext = MultigridOptimizer._apply_momentum_conservation_single(
        u_in, g_new, inertia, pinned, history=hist, is_frame_boundary=torch.tensor(True)
    )
    assert next_ext is not None and not bool(next_ext.any())
    assert float((u_out - u_in).abs().max().item()) < 1e-6


@pytest.mark.cpu
@_FAST_SETTINGS
@given(
    m=st.integers(min_value=2, max_value=8),
    nv=st.integers(min_value=8, max_value=32),
    seed=st.integers(min_value=0, max_value=10_000),
    noise_level=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    log10_stiff=st.floats(min_value=0.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    ptr_idx=st.integers(min_value=0, max_value=7),
)
def test_krylov_wraparound_non_amplifying_and_bounded(
    m: int,
    nv: int,
    seed: int,
    noise_level: float,
    log10_stiff: float,
    ptr_idx: int,
) -> None:
    """Across arbitrary indefinite nonlinear ring buffers and stiffness ratios, Krylov never amplifies residual or breaks trust cap."""
    torch.manual_seed(seed)
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=0, hessian_features="diag3x3", krylov_dim=m
    ).eval()
    pinned = torch.zeros(nv, dtype=torch.bool)
    pinned[0] = True

    s_m = torch.randn((m, nv, 3), dtype=torch.float64) * 0.01
    s_m[:, pinned] = 0.0
    stiff = torch.pow(10.0, torch.linspace(0.0, log10_stiff, nv, dtype=torch.float64))
    y_m = s_m * stiff[None, :, None] + torch.randn((m, nv, 3), dtype=torch.float64) * noise_level
    y_m[:, pinned] = 0.0
    for i in range(m):
        sy = (s_m[i] * y_m[i]).sum().abs().clamp_min(1e-6)
        inv_h = sy.rsqrt()
        s_m[i] *= inv_h
        y_m[i] *= inv_h

    g = torch.randn((1, nv, 3), dtype=torch.float32)
    g[:, pinned] = 0.0
    h6 = torch.zeros((nv, 6), dtype=torch.float32)
    h6[:, :3] = stiff.float()[:, None]

    hist = History(
        last_gradient=g.clone(),
        last_update=torch.randn((1, nv, 3), dtype=torch.float32) * 1e-3,
        log_scale=torch.zeros((1, 1, 3), dtype=torch.float32),
        latent=None,
        krylov_s=s_m,
        krylov_y=y_m,
        krylov_valid=torch.ones((m,), dtype=torch.bool),
        krylov_ptr=torch.tensor([ptr_idx % m], dtype=torch.long),
    )

    _, _, _, _, _, _, _, u_sub, g_rem, d_inv_sqrt = net._krylov_prepare_single(
        g, pinned, hist, positions=None, hessian6=h6
    )
    assert bool(torch.isfinite(u_sub).all())
    assert bool(torch.isfinite(g_rem).all())
    assert bool((u_sub[pinned] == 0.0).all())
    assert float(u_sub.abs().max().item()) <= 0.04 + 1e-12

    g_d = float((d_inv_sqrt * g[0].double().masked_fill(pinned[:, None], 0.0)).norm().item())
    grem_d = float((d_inv_sqrt * g_rem).norm().item())
    assert grem_d <= g_d * (1.0 + 1e-6) + 1e-12


@pytest.mark.cpu
@_FAST_SETTINGS
@given(
    young_modulus=st.floats(min_value=1e-2, max_value=1e9, allow_nan=False, allow_infinity=False),
    poisson_ratio=st.floats(min_value=-0.99, max_value=0.499, allow_nan=False, allow_infinity=False),
)
def test_tet_material_lame_positivity(young_modulus: float, poisson_ratio: float) -> None:
    """For all physically admissible (E > 0, -1 < nu < 0.5), shear modulus mu > 0 and shifted lambda > mu."""
    mat_shifted = TetMaterial(young_modulus=young_modulus, poisson_ratio=poisson_ratio, lame_shift=True)
    mat_raw = TetMaterial(young_modulus=young_modulus, poisson_ratio=poisson_ratio, lame_shift=False)
    mu_s, lam_s = mat_shifted.lame
    mu_r, lam_r = mat_raw.lame
    assert math.isfinite(mu_s) and math.isfinite(lam_s)
    assert mu_s > 0.0
    assert math.isclose(mu_s, mu_r, rel_tol=1e-12)
    assert math.isclose(lam_s - lam_r, mu_s, rel_tol=1e-9, abs_tol=1e-12)


@pytest.mark.cpu
@_FAST_SETTINGS
@given(
    width=st.sampled_from([32, 64, 96, 128, 192]),
    coarse_depth=st.integers(min_value=1, max_value=8),
    krylov_dim=st.sampled_from([0, 2, 4, 8, 16]),
    tet_loss_mode=st.sampled_from(["global", "precond_h025", "precond_h050"]),
    coupled_loss_mode=st.sampled_from(["global", "subdomain", "precond_h025", "precond_h050"]),
    coarsen_mode=st.sampled_from(
        ["fixed", "adaptive_ratio", "stiffness_amg", "stiffness_clique_amg", "stiffness_twin_amg"]
    ),
    dat_ipc=st.booleans(),
    clean_cloth_init=st.booleans(),
    spectral_film=st.booleans(),
    coupled_disp_weight=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    offset_min=st.floats(min_value=-12.0, max_value=-1.0, allow_nan=False, allow_infinity=False),
    offset_gap=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_generalist_config_yaml_roundtrip_property(
    tmp_path: Path,
    width: int,
    coarse_depth: int,
    krylov_dim: int,
    tet_loss_mode: str,
    coupled_loss_mode: str,
    coarsen_mode: str,
    dat_ipc: bool,
    clean_cloth_init: bool,
    spectral_film: bool,
    coupled_disp_weight: float,
    offset_min: float,
    offset_gap: float,
) -> None:
    """Every valid GeneralistConfig must validate its NetworkConfig and round-trip cleanly through YAML."""
    cfg = GeneralistConfig(
        out="/tmp/hyp_run",
        width=width,
        coarse_depth=coarse_depth,
        krylov_dim=krylov_dim,
        tet_loss_mode=tet_loss_mode,  # type: ignore[arg-type]
        coupled_loss_mode=coupled_loss_mode,  # type: ignore[arg-type]
        coarsen_mode=coarsen_mode,  # type: ignore[arg-type]
        dat_ipc=dat_ipc,
        clean_cloth_init=clean_cloth_init,
        spectral_film=spectral_film,
        coupled_disp_weight=coupled_disp_weight,
        offset_min=offset_min,
        offset_max=offset_min + offset_gap,
    )
    net_cfg = cfg.validate(require_out=True)
    assert net_cfg.width == width
    assert net_cfg.krylov_dim == krylov_dim

    snap = tmp_path / "roundtrip.yaml"
    dump_generalist_yaml(cfg, snap)
    reloaded = load_generalist_yaml(snap)
    assert reloaded.to_args_dict() | {"config": None} == cfg.to_args_dict() | {"config": None}
