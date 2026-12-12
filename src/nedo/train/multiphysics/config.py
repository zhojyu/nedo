"""Strongly-typed ``tyro`` configuration and YAML preset loader for the generalist trainer.

Replaces the 85-flag raw ``argparse`` parser in ``generalist.py`` while keeping 100%
CLI flag backward compatibility, adding ``--config <preset.yaml>`` + CLI overrides,
strict Pydantic ``NetworkConfig`` validation at parse time, and canonical ``config.yaml``
snapshots for effortless run-to-run diffing.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal

import tyro
import yaml
from pydantic import TypeAdapter

from nedo.config import NetworkConfig

ALL_FAMILIES: tuple[str, ...] = ("cloth", "proc_cloth", "tet", "rod", "abd", "coupled")

DEFAULT_BATCH_SPEC: dict[str, int] = {
    "cloth": 4,
    "proc_cloth": 4,
    "tet": 4,
    "rod": 2,
    "abd": 2,
    "coupled": 2,
}
DEFAULT_POOL_SPEC: dict[str, int] = {
    "cloth": 16,
    "proc_cloth": 16,
    "tet": 24,
    "rod": 16,
    "abd": 16,
    "coupled": 10,
}
DEFAULT_WEIGHT_SPEC: dict[str, float] = {
    "cloth": 1.0,
    "proc_cloth": 1.0,
    "tet": 1.0,
    "rod": 1.0,
    "abd": 1.0,
    "coupled": 1.0,
}


def _parse_profile_steps(spec: str) -> tuple[int, int, int]:
    try:
        parts = tuple(int(item.strip()) for item in spec.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "profile-steps must be three comma-separated integers: wait,warmup,active"
        ) from exc
    if len(parts) != 3 or parts[0] < 0 or parts[1] < 0 or parts[2] <= 0:
        raise argparse.ArgumentTypeError(
            "profile-steps must be wait,warmup,active with wait>=0, warmup>=0, active>0"
        )
    return parts[0], parts[1], parts[2]


def _parse_iter_budgets(spec: str) -> tuple[int, ...]:
    try:
        budgets = tuple(int(item.strip()) for item in spec.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("iteration budgets must be comma-separated positive integers") from exc
    if not budgets or any(budget <= 0 for budget in budgets):
        raise argparse.ArgumentTypeError("iteration budgets must be comma-separated positive integers")
    return budgets


def _parse_kv_str(spec: str, defaults: dict[str, str]) -> dict[str, str]:
    out = dict(defaults)
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = v.strip()
    return out


def _parse_kv_int(spec: str, defaults: dict[str, int]) -> dict[str, int]:
    out = dict(defaults)
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = int(v.strip())
    return out


def _parse_kv_float(spec: str, defaults: dict[str, float]) -> dict[str, float]:
    out = dict(defaults)
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = float(v.strip())
    return out


@dataclass
class GeneralistConfig:
    """Typed CLI & YAML configuration for the Rung 3 / Rung 4 Unified Multi-Physics Foundation Trainer."""

    # Preset & I/O
    out: str = ""
    """Output directory for checkpoints, config snapshot, train.jsonl, and run_manifest.json."""
    config: str | None = None
    """Optional YAML preset path; any explicit CLI flags override fields loaded from this file."""

    # Family composition & data
    families: str = "cloth,tet,rod,abd"
    """Comma-separated physics families to train on (subset of cloth,proc_cloth,tet,rod,abd,coupled)."""
    batch_spec: str = "cloth=4,tet=4,rod=2,abd=2"
    """Per-family batch size specification (key=int comma list)."""
    pool_spec: str = "cloth=16,tet=24,rod=16,abd=16"
    """Per-family episode pool size specification (key=int comma list)."""
    weight_spec: str = "cloth=1.0,tet=1.0,rod=1.0,abd=1.0"
    """Per-family loss/gradient weight specification (key=float comma list)."""
    family_grad_norm_spec: str = ""
    """Optional per-family grad_norm_mode override (e.g. cloth=asinh,tet=l2,rod=l2,abd=l2).
    When --dat-ipc is set and this is empty, cloth uses asinh while smooth families stay on --grad-norm-mode."""
    max_verts_per_family: int = 0
    """Optional per-family total vertex budget per batch (0 = unlimited; e.g. 16384 for 24GB 4090s)."""
    proc_cloth_min_verts: int = 150
    proc_cloth_max_verts: int = 2000
    data_root: str = ""
    wide_cloth_material: bool = True
    multi_dt_cloth: bool = True

    # Cloth contact / DAT-IPC
    dat_ipc: bool = False
    """Enable Stage 4B DAT-in-the-loop + IPC cloth barrier."""
    cloth_contact_model: Literal["", "cubic", "ipc_cloth", "ipc"] = ""
    cloth_dat: Literal["auto", "true", "false"] = "auto"
    cloth_dat_ste: Literal["auto", "tangent", "detach", "ste"] = "auto"
    cloth_dat_unproj_weight: float = -1.0
    cloth_contact_stiffness: float = -1.0
    clean_cloth_init: bool = False
    """Relax & audit garment initial positions so iter-0 enters with zero body/self penetration."""
    contact_ramp_steps: int = 10000

    # Tet & DDP sync
    tet_max_hetero_ratio: float = 10000.0
    """Upper bound of TetCurriculumSampler stiffness_ratio_range."""
    tet_loss_mode: Literal["global", "precond_h025", "precond_h050"] = "global"
    """Optional rest-Hessian diagonal preconditioning for heterogeneous Tet backward loss."""
    tet_bptt_unroll: bool = False
    """Enable balanced local + terminal telescoping BPTT in TetFamilyAdapter."""
    sync_k_steps: bool = True
    """Broadcast rank-0 unroll k_steps across DDP ranks to reduce barrier wait."""

    # Coupled multi-physics
    coupled_loss_mode: Literal["global", "subdomain", "precond_h025", "precond_h050"] = "global"
    """Coupled backward loss balancing; subdomain information is never exposed to the network."""
    coupled_ref_cache: str = ""
    """Optional directory of pre-computed OOD-isolated procedural CoupledCurriculumSampler float64 trajectories."""
    coupled_disp_weight: float = 0.0
    """Blend weight in [0, 1] for per-subdomain kappa=1 displacement supervision ||x - x*|| in coupled training."""
    reset_rot_head_scale: bool = False
    """Reset coarse_rot_head.bias[6] to 0.0 (s_rigid=+2.0) after loading --init-weights."""
    bptt_unroll: bool = False
    """Keep telescoping candidate sum attached across unroll steps in CoupledFamilyAdapter (multi-step variational BPTT)."""
    coupled_stiff_max: float = 1e5
    """Upper bound of coupled stiffness_span_range."""
    coupled_k_max: float = 1e6
    """Upper bound of coupled coupling_stiffness_range."""
    coupled_mag_weight: bool = False
    """Weight coupled episode losses by log(1 + ||g_k||/||g_0||) to penalize k=0 blowups and terminal gradient spikes."""

    # Architecture knobs (Foundation V2 defaults)
    width: int = 128
    depth: int = 1
    coarse_depth: int = 4
    coarse_levels: int = 2
    latent_dim: int = 16
    hessian_features: Literal["none", "scalar", "diag3x3"] = "diag3x3"
    step_anchor: Literal["none", "newton_scale", "newton_hybrid"] = "none"
    coarsen_mode: Literal[
        "fixed",
        "adaptive_ratio",
        "stiffness_amg",
        "stiffness_clique_amg",
        "stiffness_twin_amg",
    ] = "stiffness_amg"
    target_coarsen_ratio: float = 10.0
    amg_ratio_threshold: float = 10.0
    offset_min: float = -9.0
    offset_max: float = 2.0
    coarse_skip: bool = True
    interface_features: bool = False
    """Enable 3 scale-invariant cross-interface stiffness-jump features."""
    spectral_film: bool = False
    """Enable zero-scatter per-vertex Spectral FiLM epilogue modulation."""
    secant_momentum: bool = False
    """Enable 6 world-frame secant curvature features + learned momentum/backtrack skip."""
    hessian_frame: bool = False
    """Enable 6 unit-norm deviatoric 3x3 Hessian orientation features."""
    stiff_msg: bool = False
    """Enable stiffness-weighted dual neighbor aggregation."""
    rodrigues_coarse: bool = False
    """Enable live-pose exact SO(3) Rodrigues 6-DOF coarse rigid-body update + torque restriction."""
    monotone_guard: bool = False
    """Enable posterior secant monotone backtrack + descent projection gate."""
    coarse_local_scale: bool = False
    """Scale coarse_dir by per-vertex effective_log_scale instead of bare global log_scale."""
    conserve_momentum: bool = False
    """Enable exact Newton's 3rd Law free-axis linear momentum conservation projection."""
    geom_features: bool = False
    """Enable co-rotational lever-arm geometric features in fine & post-prolongation blocks."""
    jacobi_smoother: bool = False
    """Enable strictly contractive learned per-vertex damped block-Jacobi residual smoother (w in (0, 0.85))."""
    zero_dir_bias: bool = False
    """Zero vector-direction readout biases for reflection symmetry on unforced axes."""
    krylov_dim: int = 0
    """O(m^2 N) Galerkin Neural Krylov subspace dimension (0=disabled, >=2 enabled)."""
    krylov_pre_residual: bool = False
    """Pre-Krylov residual feedback: feed g_rem = g + H u_sub into MultigridOptimizer."""
    krylov_res_encoder: bool = False
    """Clean zero-init, zero-bias g_rem residual + coarse-torque encoder."""
    equivariant_vec: bool = False
    """Use exact O(3)-equivariant vector-scalar multigrid with coarse axial/Featherstone coupling."""
    equiv_rigid_scale: bool = False
    """Learned O(3)-invariant coarse 6-DOF (s_rot, s_trans) log-scale boost in [-8, +8]."""
    equiv_scale_gap: bool = False
    """Dimensionless O(3)/mass-invariant Newton-step vs log_scale gap features."""

    # Optimization & logging knobs
    steps: int = 40000
    unroll_steps: int = 4
    iter_budgets: str = "10,15,25"
    """Comma-separated positive per-frame iteration budgets sampled for each episode."""
    grad_norm_mode: Literal["l2", "asinh"] = "l2"
    grad_asinh_scale: float = 1.0
    eq_family_grad: bool = False
    """Equalize L2 norm of per-family gradients before sum."""
    lr_max: float = 1e-4
    lr_min: float = 1e-6
    warmup: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    """EMA decay (<= 0 disables EMA)."""
    horizon_step_offset: int = 0
    """Step offset added when querying adapter horizon/contact schedules."""
    init_weights: str = ""
    log_every: int = 200
    conflict_every: int = 1000
    save_every: int = 10000
    seed: int = 42
    profile_trace: str | None = None
    """Optional output directory for PyTorch profiler trace and summary."""
    profile_steps: str = "2,2,4"
    """Comma-separated wait,warmup,active steps for --profile-trace."""

    def to_network_config(self) -> NetworkConfig:
        """Build and Pydantic-validate the corresponding ``NetworkConfig``."""
        return NetworkConfig(
            width=self.width,
            depth=self.depth,
            multigrid=True,
            coarse_depth=self.coarse_depth,
            coarse_levels=self.coarse_levels,
            post_smooth=True,
            per_vertex_scale=True,
            local_features=True,
            latent_dim=self.latent_dim,
            hessian_features=self.hessian_features,
            step_anchor=self.step_anchor,
            coarsen_mode=self.coarsen_mode,
            target_coarsen_ratio=self.target_coarsen_ratio,
            amg_ratio_threshold=self.amg_ratio_threshold,
            offset_min=self.offset_min,
            offset_max=self.offset_max,
            coarse_skip=self.coarse_skip,
            interface_features=self.interface_features,
            spectral_film=self.spectral_film,
            secant_momentum=self.secant_momentum,
            hessian_frame=self.hessian_frame,
            stiff_msg=self.stiff_msg,
            rodrigues_coarse=self.rodrigues_coarse,
            monotone_guard=self.monotone_guard,
            coarse_local_scale=self.coarse_local_scale,
            conserve_momentum=self.conserve_momentum,
            geom_features=self.geom_features,
            jacobi_smoother=self.jacobi_smoother,
            zero_dir_bias=self.zero_dir_bias,
            krylov_dim=self.krylov_dim,
            krylov_pre_residual=self.krylov_pre_residual,
            krylov_res_encoder=self.krylov_res_encoder,
            equivariant_vec=self.equivariant_vec,
            equiv_rigid_scale=self.equiv_rigid_scale,
            equiv_scale_gap=self.equiv_scale_gap,
        )

    def parsed_families(self) -> list[str]:
        fams = [f.strip() for f in self.families.split(",") if f.strip()]
        if not fams:
            raise ValueError("families must contain at least one physics family")
        for f in fams:
            if f not in ALL_FAMILIES:
                raise ValueError(f"Unknown family {f!r}, expected subset of {ALL_FAMILIES}")
        return fams

    def parsed_iter_budgets(self) -> tuple[int, ...]:
        return _parse_iter_budgets(self.iter_budgets)

    def parsed_profile_steps(self) -> tuple[int, int, int]:
        return _parse_profile_steps(self.profile_steps)

    def parsed_batch_spec(self) -> dict[str, int]:
        return _parse_kv_int(self.batch_spec, DEFAULT_BATCH_SPEC)

    def parsed_pool_spec(self) -> dict[str, int]:
        return _parse_kv_int(self.pool_spec, DEFAULT_POOL_SPEC)

    def parsed_weight_spec(self) -> dict[str, float]:
        return _parse_kv_float(self.weight_spec, DEFAULT_WEIGHT_SPEC)

    def parsed_grad_norm_spec(self) -> dict[str, str]:
        default_gn: dict[str, str] = {f: self.grad_norm_mode for f in ALL_FAMILIES}
        if self.dat_ipc and not self.family_grad_norm_spec:
            # Stage 4B rule: tight-contact cloth uses asinh, while smooth elasticity families remain on l2
            # to prevent Rod/Tet regression during contact polish.
            default_gn["cloth"] = "asinh"
        spec = _parse_kv_str(self.family_grad_norm_spec, default_gn)
        for f, mode in spec.items():
            if mode not in ("l2", "asinh"):
                raise ValueError(f"Unknown grad_norm_mode {mode!r} for family {f!r}")
        return spec

    def to_args_dict(self) -> dict[str, Any]:
        """Serialize to a canonical, JSON/YAML-safe dictionary."""
        return asdict(self)

    def validate(self, *, require_out: bool = True) -> NetworkConfig:
        """Validate all runtime invariants and return the validated ``NetworkConfig``."""
        if require_out and not self.out.strip():
            raise ValueError("--out is required (pass via CLI or YAML preset)")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.unroll_steps < 1:
            raise ValueError(f"unroll_steps must be >= 1, got {self.unroll_steps}")
        if not (0.0 <= self.coupled_disp_weight <= 1.0):
            raise ValueError(f"coupled_disp_weight must be in [0, 1], got {self.coupled_disp_weight}")
        self.parsed_families()
        self.parsed_iter_budgets()
        self.parsed_profile_steps()
        self.parsed_batch_spec()
        self.parsed_pool_spec()
        self.parsed_weight_spec()
        self.parsed_grad_norm_spec()
        return self.to_network_config()


_VALID_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(GeneralistConfig))
_GENERALIST_ADAPTER: TypeAdapter[GeneralistConfig] = TypeAdapter(GeneralistConfig)


def load_generalist_yaml(path: str | Path) -> GeneralistConfig:
    """Load a ``GeneralistConfig`` preset from YAML, rejecting unknown keys and invalid types."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"YAML preset at {p} must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw.keys()) - _VALID_FIELD_NAMES)
    if unknown:
        raise ValueError(f"Unknown key(s) in generalist YAML preset {p}: {unknown}")
    # Normalize list-formatted iter_budgets/profile_steps in YAML to comma strings if provided.
    normalized = dict(raw)
    for key in ("iter_budgets", "profile_steps"):
        val = normalized.get(key)
        if isinstance(val, (list, tuple)):
            normalized[key] = ",".join(str(x) for x in val)
    cfg = _GENERALIST_ADAPTER.validate_python(normalized)
    cfg.config = str(p)
    cfg.validate(require_out=False)
    return cfg


def dump_generalist_yaml(cfg: GeneralistConfig, path: str | Path) -> None:
    """Write a canonical YAML config snapshot for reproducible diffing and re-runs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg.to_args_dict(), sort_keys=False), encoding="utf-8")


def _extract_config_path(argv: Sequence[str]) -> str | None:
    for i, tok in enumerate(argv):
        if tok == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--config="):
            return tok.split("=", 1)[1]
    return None


def parse_generalist_config(argv: Sequence[str] | None = None) -> GeneralistConfig:
    """Parse ``GeneralistConfig`` via ``tyro`` with optional ``--config <yaml>`` preset."""
    import sys

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    preset_path = _extract_config_path(raw_argv)
    default_cfg = load_generalist_yaml(preset_path) if preset_path else GeneralistConfig()
    cfg = tyro.cli(
        GeneralistConfig,
        args=raw_argv,
        default=default_cfg,
        description="Rung 3 & Rung 4 Unified Multi-Physics Foundation Trainer",
    )
    cfg.validate(require_out=True)
    return cfg
