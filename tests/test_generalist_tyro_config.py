"""CPU unit tests for the ``tyro``-backed GeneralistConfig CLI and YAML preset loader."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from nedo.train.multiphysics.config import (
    GeneralistConfig,
    dump_generalist_yaml,
    load_generalist_yaml,
    parse_generalist_config,
)


@pytest.mark.cpu
def test_parse_legacy_cli_flags_100pct_compatible() -> None:
    cfg = parse_generalist_config(
        [
            "--out",
            "/tmp/test_u2_run",
            "--families",
            "cloth,tet,rod,abd,coupled",
            "--batch-spec",
            "cloth=4,tet=4,rod=2,abd=2,coupled=2",
            "--weight-spec",
            "cloth=1.0,tet=1.5,rod=1.0,abd=1.0,coupled=2.0",
            "--no-wide-cloth-material",
            "--dat-ipc",
            "--cloth-contact-model",
            "ipc_cloth",
            "--cloth-dat",
            "true",
            "--cloth-dat-ste",
            "tangent",
            "--clean-cloth-init",
            "--tet-max-hetero-ratio",
            "1000000",
            "--tet-loss-mode",
            "precond_h050",
            "--tet-bptt-unroll",
            "--no-sync-k-steps",
            "--coupled-loss-mode",
            "precond_h050",
            "--coupled-disp-weight",
            "0.35",
            "--bptt-unroll",
            "--width",
            "128",
            "--coarse-depth",
            "6",
            "--coarsen-mode",
            "stiffness_twin_amg",
            "--no-coarse-skip",
            "--interface-features",
            "--spectral-film",
            "--secant-momentum",
            "--conserve-momentum",
            "--krylov-dim",
            "8",
            "--iter-budgets",
            "15,20,30",
            "--steps",
            "2000",
            "--profile-steps",
            "1,1,3",
        ]
    )

    assert cfg.out == "/tmp/test_u2_run"
    assert cfg.parsed_families() == ["cloth", "tet", "rod", "abd", "coupled"]
    assert cfg.wide_cloth_material is False
    assert cfg.dat_ipc is True
    assert cfg.cloth_contact_model == "ipc_cloth"
    assert cfg.clean_cloth_init is True
    assert cfg.tet_loss_mode == "precond_h050"
    assert cfg.sync_k_steps is False
    assert cfg.coupled_loss_mode == "precond_h050"
    assert cfg.coupled_disp_weight == pytest.approx(0.35)
    assert cfg.coarse_skip is False
    assert cfg.krylov_dim == 8
    assert cfg.parsed_iter_budgets() == (15, 20, 30)
    assert cfg.parsed_profile_steps() == (1, 1, 3)
    assert cfg.parsed_grad_norm_spec()["cloth"] == "asinh"
    assert cfg.parsed_grad_norm_spec()["tet"] == "l2"

    net_cfg = cfg.to_network_config()
    assert net_cfg.width == 128
    assert net_cfg.coarse_depth == 6
    assert net_cfg.coarsen_mode == "stiffness_twin_amg"
    assert net_cfg.coarse_skip is False
    assert net_cfg.spectral_film is True
    assert net_cfg.krylov_dim == 8


@pytest.mark.cpu
def test_yaml_preset_and_cli_override(tmp_path: Path) -> None:
    preset_path = tmp_path / "preset.yaml"
    preset_path.write_text(
        yaml.safe_dump(
            {
                "families": "cloth,tet,rod,abd,coupled",
                "dat_ipc": True,
                "clean_cloth_init": True,
                "tet_loss_mode": "precond_h050",
                "coupled_loss_mode": "precond_h050",
                "coarse_depth": 6,
                "coarsen_mode": "stiffness_twin_amg",
                "spectral_film": True,
                "iter_budgets": [15, 20, 30],
                "steps": 2000,
            }
        ),
        encoding="utf-8",
    )

    loaded = load_generalist_yaml(preset_path)
    assert loaded.tet_loss_mode == "precond_h050"
    assert loaded.parsed_iter_budgets() == (15, 20, 30)

    # CLI flags override YAML preset while preserving untouched preset fields.
    cfg = parse_generalist_config(
        [
            "--config",
            str(preset_path),
            "--out",
            str(tmp_path / "run_override"),
            "--steps",
            "3000",
            "--no-clean-cloth-init",
        ]
    )
    assert cfg.steps == 3000
    assert cfg.clean_cloth_init is False
    assert cfg.dat_ipc is True
    assert cfg.tet_loss_mode == "precond_h050"
    assert cfg.coarse_depth == 6
    assert cfg.spectral_film is True
    assert cfg.config == str(preset_path)

    # Dump snapshot and reload identically.
    snapshot = tmp_path / "run_override" / "config.yaml"
    dump_generalist_yaml(cfg, snapshot)
    reloaded = load_generalist_yaml(snapshot)
    assert reloaded.to_args_dict() | {"config": None} == cfg.to_args_dict() | {"config": None}


@pytest.mark.cpu
def test_config_rejects_invalid_yaml_and_missing_out(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--out is required"):
        parse_generalist_config(["--steps", "10"])

    bad_key_yaml = tmp_path / "bad_key.yaml"
    bad_key_yaml.write_text("nonexistent_flag: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        load_generalist_yaml(bad_key_yaml)

    bad_literal_yaml = tmp_path / "bad_lit.yaml"
    bad_literal_yaml.write_text("tet_loss_mode: bogus\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_generalist_yaml(bad_literal_yaml)

    # Pydantic NetworkConfig invariant enforced immediately on CLI parse.
    with pytest.raises(ValidationError):
        parse_generalist_config(["--out", "/tmp/x", "--krylov-dim", "1"])

    with pytest.raises(ValidationError):
        parse_generalist_config(["--out", "/tmp/x", "--offset-min", "2.0", "--offset-max", "1.0"])

    cfg = GeneralistConfig(out="/tmp/ok", coupled_disp_weight=1.5)
    with pytest.raises(ValueError, match="coupled_disp_weight"):
        cfg.validate()
