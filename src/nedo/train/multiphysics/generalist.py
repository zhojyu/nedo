"""Multi-physics generalist trainer with DDP coalesced AllReduce and gradient-conflict diagnostics."""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from nedo import profile as _prof
from nedo.checkpoint import CHECKPOINT_SCHEMA_VERSION, adapt_optimizer_state_dict, save_checkpoint
from nedo.checkpoint import build_optimizer_from_config as build_from_config
from nedo.manifest import (
    RunManifest,
    canonical_config_hash,
    capture_environment,
    detect_git_state,
    infer_algorithm_id,
    make_run_id,
    sha256_file,
    utc_now_iso,
    write_manifest,
)

from .adapters import (
    ABDFamilyAdapter,
    ClothFamilyAdapter,
    CoupledFamilyAdapter,
    ProcClothFamilyAdapter,
    RodFamilyAdapter,
    TetFamilyAdapter,
)
from .config import (
    ALL_FAMILIES,
    GeneralistConfig,
    _parse_iter_budgets,
    _parse_kv_float,
    _parse_kv_int,
    _parse_kv_str,
    _parse_profile_steps,
    dump_generalist_yaml,
    parse_generalist_config,
)
from .optim import (
    ModelEMA,
)
from .optim import (
    build_optimizers as _build_optimizers,
)
from .optim import (
    cosine_lr as _lr_at,
)
from .optim import (
    parameter_groups as _parameter_groups,
)

__all__ = [
    "ALL_FAMILIES",
    "GeneralistConfig",
    "_parse_iter_budgets",
    "_parse_kv_float",
    "_parse_kv_int",
    "_parse_kv_str",
    "_parse_profile_steps",
    "main",
]


@dataclass
class _FamilyRunningStats:
    rho_K: list[float] = field(default_factory=list)
    monotone_rate: list[float] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    resets: int = 0
    clip_frac: list[float] = field(default_factory=list)
    dat_refreshes: list[float] = field(default_factory=list)
    body_pen_verts: list[float] = field(default_factory=list)


@torch.no_grad()
def _compute_conflict_record(
    step: int,
    family_grads: dict[str, list[torch.Tensor]],
    groups: dict[str, list[int]],
) -> dict:
    fams = list(family_grads.keys())
    norms = {}
    for f in fams:
        s = sum(float(g.float().square().sum().item()) for g in family_grads[f])
        norms[f] = math.sqrt(max(0.0, s))

    cos_by_group: dict[str, dict[str, float]] = {}
    all_groups = dict(groups)
    all_groups["all"] = sorted({idx for idxs in groups.values() for idx in idxs})

    for gname, idxs in all_groups.items():
        if not idxs:
            continue
        pair_map: dict[str, float] = {}
        for i in range(len(fams)):
            for j in range(i + 1, len(fams)):
                fa, fb = fams[i], fams[j]
                dot = 0.0
                na2 = 0.0
                nb2 = 0.0
                for idx in idxs:
                    ga = family_grads[fa][idx].float()
                    gb = family_grads[fb][idx].float()
                    dot += float((ga * gb).sum().item())
                    na2 += float(ga.square().sum().item())
                    nb2 += float(gb.square().sum().item())
                denom = math.sqrt(na2 * nb2)
                pair_map[f"{fa}_vs_{fb}"] = dot / denom if denom > 1e-18 else 0.0
        cos_by_group[gname] = pair_map

    return {"step": step, "grad_norms": norms, "cosine": cos_by_group}


@torch.no_grad()
def _allreduce_grads(params: Sequence[torch.Tensor], world_size: int, *, local_ok: bool = True, valid_ranks: int | None = None):
    if world_size <= 1:
        return
    if local_ok:
        flat = torch.cat([
            (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
            for p in params
        ])
    else:
        flat = torch.cat([torch.zeros_like(p).reshape(-1) for p in params])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    denom = float(world_size if valid_ranks is None else max(1, valid_ranks))
    flat.div_(denom)
    off = 0
    for p in params:
        n = p.numel()
        if p.grad is None:
            p.grad = flat[off:off + n].view_as(p).clone()
        else:
            p.grad.copy_(flat[off:off + n].view_as(p))
        off += n


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_generalist_config(argv)
    iteration_budgets: tuple[int, ...] = args.parsed_iter_budgets()
    prof_wait, prof_warmup, prof_active = args.parsed_profile_steps()

    # DDP setup
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + 1000 * rank)
    out_dir = Path(args.out)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    families = args.parsed_families()
    batch_spec = args.parsed_batch_spec()
    pool_spec = args.parsed_pool_spec()
    weight_spec = args.parsed_weight_spec()
    grad_norm_spec = args.parsed_grad_norm_spec()
    w_sum = sum(weight_spec[f] for f in families)
    fam_weights = {f: weight_spec[f] / max(1e-8, w_sum) for f in families}

    net_cfg = args.to_network_config()
    network = build_from_config(net_cfg, device, train=True)

    if args.init_weights:
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        sd = ckpt.get("ema_network", ckpt.get("network", ckpt.get("model", ckpt)))
        sd, adapt_notes = adapt_optimizer_state_dict(network, sd)
        missing, unexpected = network.load_state_dict(sd, strict=False)
        # If warm-starting a deeper model (e.g. depth=2 from depth=1), zero-init the output
        # projections of newly added residual fine blocks so step-0 outputs stay bit-identical.
        blocks = getattr(network, "blocks", None)
        if isinstance(blocks, torch.nn.ModuleList):
            for bi, blk in enumerate(blocks):
                if f"blocks.{bi}.projection.weight" in missing:
                    proj = getattr(blk, "projection", None)
                    mlp = getattr(blk, "mlp", None)
                    with torch.no_grad():
                        if isinstance(proj, torch.nn.Linear):
                            proj.weight.zero_()
                            if proj.bias is not None:
                                proj.bias.zero_()
                        if isinstance(mlp, torch.nn.Sequential) and len(mlp) > 2:
                            mlp_out = mlp[2]
                            if isinstance(mlp_out, torch.nn.Linear):
                                mlp_out.weight.zero_()
                                if mlp_out.bias is not None:
                                    mlp_out.bias.zero_()
        rot_head = getattr(network, "coarse_rot_head", None)
        if args.reset_rot_head_scale and isinstance(rot_head, torch.nn.Linear) and rot_head.bias is not None:
            with torch.no_grad():
                rot_head.bias[6].zero_()
        if rank == 0:
            note_str = f" adapt={adapt_notes}" if adapt_notes else ""
            print(f"[init] loaded {args.init_weights} (missing={len(missing)}, unexpected={len(unexpected)}){note_str}", flush=True)

    # Broadcast initial weights across DDP ranks so all ranks start bit-identical
    if world_size > 1:
        for p_tensor in network.parameters():
            dist.broadcast(p_tensor.data, src=0)

    ema = ModelEMA(network, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    params = [p_t for p_t in network.parameters() if p_t.requires_grad]
    n_params = sum(p_t.numel() for p_t in params)
    layer_groups = _parameter_groups(network)

    data_root = Path(args.data_root) if args.data_root else (Path(__file__).resolve().parents[4] / "datasets")

    adapters = {}
    for f in families:
        f_seed = args.seed + 1000 * rank + 97 * ALL_FAMILIES.index(f)
        f_gn = grad_norm_spec[f]
        if f == "cloth":
            cloth_dat_opt = None if args.cloth_dat == "auto" else (args.cloth_dat == "true")
            cloth_ste_opt = None if args.cloth_dat_ste == "auto" else args.cloth_dat_ste
            cloth_unproj_opt = None if args.cloth_dat_unproj_weight < 0.0 else float(args.cloth_dat_unproj_weight)
            cloth_stiff_opt = None if args.cloth_contact_stiffness < 0.0 else float(args.cloth_contact_stiffness)
            adapters[f] = ClothFamilyAdapter(
                network, device,
                pool_size=pool_spec["cloth"], batch_size=batch_spec["cloth"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                data_root=data_root, wide_material=args.wide_cloth_material,
                multi_dt=args.multi_dt_cloth, dat_ipc=args.dat_ipc,
                contact_model=args.cloth_contact_model or None,
                cloth_dat=cloth_dat_opt,
                dat_ste_mode=cloth_ste_opt,
                dat_unproj_weight=cloth_unproj_opt,
                cloth_contact_stiffness=cloth_stiff_opt,
                contact_ramp_steps=args.contact_ramp_steps,
                clean_cloth_init=args.clean_cloth_init,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
            )
        elif f == "proc_cloth":
            adapters[f] = ProcClothFamilyAdapter(
                network, device,
                pool_size=pool_spec["proc_cloth"], batch_size=batch_spec["proc_cloth"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                vert_range=(args.proc_cloth_min_verts, args.proc_cloth_max_verts),
                max_verts_mesh=args.proc_cloth_max_verts,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
            )
        elif f == "tet":
            adapters[f] = TetFamilyAdapter(
                network, device,
                pool_size=pool_spec["tet"], batch_size=batch_spec["tet"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                max_hetero_ratio=args.tet_max_hetero_ratio,
                loss_mode=args.tet_loss_mode,
                bptt_unroll=args.tet_bptt_unroll,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
            )
        elif f == "rod":
            adapters[f] = RodFamilyAdapter(
                network, device,
                pool_size=pool_spec["rod"], batch_size=batch_spec["rod"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
            )
        elif f == "abd":
            adapters[f] = ABDFamilyAdapter(
                network, device,
                pool_size=pool_spec["abd"], batch_size=batch_spec["abd"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
            )
        elif f == "coupled":
            adapters[f] = CoupledFamilyAdapter(
                network, device,
                pool_size=pool_spec["coupled"], batch_size=batch_spec["coupled"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                loss_mode=args.coupled_loss_mode,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                ref_cache_dir=args.coupled_ref_cache or None,
                disp_weight=args.coupled_disp_weight,
                bptt_unroll=args.bptt_unroll,
                stiffness_max=args.coupled_stiff_max,
                coupling_max=args.coupled_k_max,
                mag_weight=args.coupled_mag_weight,
                sync_k_steps=args.sync_k_steps,
            )

    optimizers = _build_optimizers(network, lr=args.lr_max)

    manifest_path = out_dir / "run_manifest.json"
    manifest: RunManifest | None = None
    args_dict = args.to_args_dict()
    if rank == 0:
        cfg_meta = {
            "args": args_dict,
            "network_config": net_cfg.__dict__,
            "n_params": n_params,
            "world_size": world_size,
            "families": families,
            "fam_weights": fam_weights,
        }
        (out_dir / "config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n")
        dump_generalist_yaml(args, out_dir / "config.yaml")
        parent_ckpt = str(args.init_weights) if args.init_weights else None
        parent_sha = sha256_file(parent_ckpt) if (parent_ckpt and Path(parent_ckpt).is_file()) else None
        git_sha, git_dirty = detect_git_state()
        manifest = RunManifest(
            run_id=make_run_id(out_dir.name, git_sha),
            run_name=out_dir.name,
            run_kind="train_generalist",
            algorithm_id=infer_algorithm_id(net_cfg),
            git_sha=git_sha,
            git_dirty=git_dirty,
            config_hash=canonical_config_hash(cfg_meta),
            network_config=dict(net_cfg.__dict__),
            train_args={k: (str(v) if isinstance(v, Path) else v) for k, v in args_dict.items()},
            families=list(families),
            seed=int(args.seed),
            n_params=int(n_params),
            parent_checkpoint=parent_ckpt,
            parent_checkpoint_sha256=parent_sha,
            environment=capture_environment(world_size=world_size),
            artifacts={
                "config": "config.json",
                "config_yaml": "config.yaml",
                "train_log": "train.jsonl",
                "grad_conflict": "grad_conflict.jsonl",
            },
        )
        write_manifest(manifest_path, manifest)
        print(
            f"[start] run_id={manifest.run_id} alg={manifest.algorithm_id} families={families} "
            f"world_size={world_size} params={n_params:,} "
            f"width={args.width} cd={args.coarse_depth} hess={args.hessian_features} "
            f"amg={args.coarsen_mode} cskip={args.coarse_skip} eqgrad={args.eq_family_grad} dat_ipc={args.dat_ipc}",
            flush=True,
        )

    def _save_ckpt(step_idx: int) -> None:
        nonlocal manifest
        if rank != 0:
            return
        raw_lineage = (
            manifest.make_checkpoint_lineage(step=step_idx, variant="raw").model_dump(mode="json")
            if manifest is not None
            else None
        )
        payload: dict[str, object] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "step": step_idx,
            "network": network.state_dict(),
            "config": {"network": net_cfg.__dict__},
            "args": args_dict,
        }
        if raw_lineage is not None:
            payload["lineage"] = raw_lineage
        primary_ckpt_path = out_dir / "weights_latest.pt"
        if ema is not None:
            ema_sd = ema.state_dict()
            payload["ema_network"] = ema_sd
            ema_lineage = (
                manifest.make_checkpoint_lineage(step=step_idx, variant="ema").model_dump(mode="json")
                if manifest is not None
                else None
            )
            ema_payload: dict[str, object] = {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "step": step_idx,
                "network": ema_sd,
                "raw_network": payload["network"],
                "config": {"network": net_cfg.__dict__},
                "args": args_dict,
            }
            if ema_lineage is not None:
                ema_payload["lineage"] = ema_lineage
            save_checkpoint(out_dir / f"weights_ema_{step_idx:06d}.pt", ema_payload)
            primary_ckpt_path = out_dir / "weights_ema_latest.pt"
            save_checkpoint(primary_ckpt_path, ema_payload)
        save_checkpoint(out_dir / f"weights_{step_idx:06d}.pt", payload)
        save_checkpoint(out_dir / "weights_latest.pt", payload)
        if manifest is not None:
            manifest = manifest.model_copy(
                update={
                    "latest_step": step_idx,
                    "latest_checkpoint": primary_ckpt_path.name,
                    "latest_checkpoint_sha256": sha256_file(primary_ckpt_path),
                },
            )
            write_manifest(manifest_path, manifest)

    t0 = time.perf_counter()
    log_path = out_dir / "train.jsonl"
    conflict_path = out_dir / "grad_conflict.jsonl"
    running: dict[str, _FamilyRunningStats] = {f: _FamilyRunningStats() for f in families}
    skipped_steps = 0

    try:
        with _prof.trace_context(
            args.profile_trace,
            wait=prof_wait,
            warmup=prof_warmup,
            active=prof_active,
            rank=rank,
        ) as prof_handle:
            for step in range(1, args.steps + 1):
                _step_cm = _prof.nvtx_range("train.step") if _prof.ENABLED else None
                if _step_cm is not None:
                    _step_cm.__enter__()
                try:
                    lr = _lr_at(step - 1, args.steps, args.lr_max, args.lr_min, warmup=args.warmup)
                    for opt in optimizers:
                        for pg in opt.param_groups:
                            pg["lr"] = lr
                        opt.zero_grad(set_to_none=True)

                    measure_conflict = (len(families) > 1) and (args.conflict_every > 0) and (step % args.conflict_every == 0)
                    # Always separate per-family grads when multiple families run so post-backward family weights work
                    # (pre-backward scaling of loss_f is cancelled by Normalize*Backward).
                    need_separate_grads = len(families) > 1

                    fam_grads: dict[str, list[torch.Tensor]] = {}
                    any_valid = False
                    all_grads_finite = True

                    for f in families:
                        if _prof.ENABLED:
                            with _prof.nvtx_range(f"train.fam.{f}.fwd"):
                                loss_f, st = adapters[f].forward_loss(step + args.horizon_step_offset)
                        else:
                            loss_f, st = adapters[f].forward_loss(step + args.horizon_step_offset)
                        r_stat = running[f]
                        r_stat.rho_K.append(float(st["rho_K"]))
                        r_stat.monotone_rate.append(float(st["monotone_rate"]))
                        r_stat.loss.append(float(st["loss"]))
                        r_stat.resets = int(st["resets"])
                        if "clip_frac" in st:
                            r_stat.clip_frac.append(float(st["clip_frac"]))
                            r_stat.dat_refreshes.append(float(st["dat_refreshes"]))
                            r_stat.body_pen_verts.append(float(st["body_pen_verts"]))

                        if loss_f is None or not bool(torch.isfinite(loss_f)):
                            if need_separate_grads:
                                fam_grads[f] = [torch.zeros_like(pt) for pt in params]
                            continue

                        if need_separate_grads:
                            for pt in params:
                                pt.grad = None
                            if _prof.ENABLED:
                                with _prof.nvtx_range(f"train.fam.{f}.bwd"):
                                    loss_f.backward()
                            else:
                                loss_f.backward()
                            fam_ok = all(pt.grad is None or bool(torch.isfinite(pt.grad).all()) for pt in params)
                            if not fam_ok:
                                all_grads_finite = False
                                fam_grads[f] = [torch.zeros_like(pt) for pt in params]
                            else:
                                fam_grads[f] = [
                                    (pt.grad.detach().clone() if pt.grad is not None else torch.zeros_like(pt))
                                    for pt in params
                                ]
                                any_valid = True
                        else:
                            if _prof.ENABLED:
                                with _prof.nvtx_range(f"train.fam.{f}.bwd"):
                                    loss_f.backward()
                            else:
                                loss_f.backward()
                            any_valid = True

                    if need_separate_grads and any_valid and all_grads_finite:
                        if measure_conflict and rank == 0:
                            rec = _compute_conflict_record(step, fam_grads, layer_groups)
                            with open(conflict_path, "a") as fh:
                                fh.write(json.dumps(rec) + "\n")

                        # Recombine per-family gradients into p.grad
                        if args.eq_family_grad:
                            norms = {}
                            for f in families:
                                s = sum(float(g.float().square().sum().item()) for g in fam_grads[f])
                                norms[f] = math.sqrt(max(0.0, s))
                            active_norms = [v for v in norms.values() if v > 1e-12]
                            mean_norm = (sum(active_norms) / len(active_norms)) if active_norms else 1.0
                            scales = {
                                f: (fam_weights[f] * (mean_norm / norms[f]) if norms[f] > 1e-12 else 0.0)
                                for f in families
                            }
                        else:
                            scales = fam_weights

                        for idx_p, pt in enumerate(params):
                            acc = torch.zeros_like(pt)
                            for f in families:
                                sc = scales[f]
                                if sc > 0.0:
                                    acc.add_(fam_grads[f][idx_p], alpha=sc)
                            pt.grad = acc

                    # Fault-tolerant DDP finiteness sync: bad ranks contribute 0 gradient instead of
                    # aborting the entire cluster step (critical at 16-24 GPUs).
                    local_ok = any_valid and all_grads_finite and all(
                        (pt.grad is None or bool(torch.isfinite(pt.grad).all())) for pt in params
                    )
                    if world_size > 1:
                        ok_t = torch.tensor(1 if local_ok else 0, dtype=torch.int32, device=device)
                        dist.all_reduce(ok_t, op=dist.ReduceOp.SUM)
                        valid_ranks = int(ok_t.item())
                        global_ok = valid_ranks > 0
                    else:
                        valid_ranks = 1 if local_ok else 0
                        global_ok = local_ok

                    if global_ok:
                        if _prof.ENABLED:
                            with _prof.nvtx_range("train.ddp_allreduce"):
                                _allreduce_grads(params, world_size, local_ok=local_ok, valid_ranks=valid_ranks)
                            with _prof.nvtx_range("train.opt_step"):
                                if args.grad_clip > 0.0:
                                    torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                                for opt in optimizers:
                                    opt.step()
                                if ema is not None:
                                    ema.update(network)
                        else:
                            _allreduce_grads(params, world_size, local_ok=local_ok, valid_ranks=valid_ranks)
                            if args.grad_clip > 0.0:
                                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                            for opt in optimizers:
                                opt.step()
                            if ema is not None:
                                ema.update(network)
                    else:
                        skipped_steps += 1
                        for opt in optimizers:
                            opt.zero_grad(set_to_none=True)

                    if step % args.log_every == 0 or step == 1:
                        elapsed = time.perf_counter() - t0
                        if rank == 0:
                            rec: dict[str, object] = {
                                "step": step,
                                "lr": lr,
                                "seconds": elapsed,
                                "world_size": world_size,
                                "skipped": skipped_steps,
                                "families": {},
                            }
                            fam_rec: dict[str, dict[str, float | int]] = {}
                            rec["families"] = fam_rec
                            parts = []
                            for f in families:
                                r = running[f]
                                rho_m = float(np.mean(r.rho_K)) if r.rho_K else 0.0
                                mono_m = float(np.mean(r.monotone_rate)) if r.monotone_rate else 0.0
                                loss_m = float(np.mean(r.loss)) if r.loss else 0.0
                                fam_rec[f] = {
                                    "loss": loss_m,
                                    "rho_K": rho_m,
                                    "monotone_rate": mono_m,
                                    "resets": r.resets,
                                }
                                extra_s = ""
                                if r.clip_frac:
                                    cf_m = float(np.mean(r.clip_frac))
                                    dr_m = float(np.mean(r.dat_refreshes))
                                    bp_m = float(np.mean(r.body_pen_verts))
                                    fam_rec[f]["clip_frac"] = cf_m
                                    fam_rec[f]["dat_refreshes"] = dr_m
                                    fam_rec[f]["body_pen_verts"] = bp_m
                                    extra_s = f",cf={cf_m:.3f},dr={dr_m:.1f},bp={bp_m:.0f}"
                                    r.clip_frac.clear()
                                    r.dat_refreshes.clear()
                                    r.body_pen_verts.clear()
                                parts.append(f"{f}:rho={rho_m:.3f},m={mono_m:.2f},rst={r.resets}{extra_s}")
                                r.rho_K.clear()
                                r.monotone_rate.clear()
                                r.loss.clear()
                            with open(log_path, "a") as fh:
                                fh.write(json.dumps(rec) + "\n")
                            print(
                                f"[step {step:6d}/{args.steps}] lr={lr:.2e} t={elapsed:6.1f}s skip={skipped_steps} | "
                                + " | ".join(parts),
                                flush=True,
                            )

                    if step % args.save_every == 0 or step == args.steps:
                        _save_ckpt(step)
                finally:
                    if _step_cm is not None:
                        _step_cm.__exit__(None, None, None)
                prof_handle.step()
    except Exception:
        if rank == 0 and manifest is not None:
            manifest = manifest.model_copy(update={"status": "failed", "finished_at": utc_now_iso()})
            write_manifest(manifest_path, manifest)
        raise

    if rank == 0 and manifest is not None:
        manifest = manifest.model_copy(update={"status": "completed", "finished_at": utc_now_iso()})
        write_manifest(manifest_path, manifest)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
