from __future__ import annotations

from ._h3_si_common import Path, tempfile


def test_validate_league_anchor_cfg_compat_retro_residual() -> None:
    """Verify _validate_league_anchor_cfg_compat guards legacy retro vs residual retro actors."""
    from hydra3_tpu.config import READOUT_MODE_EDIT, V72ModelConfig
    from hydra3_tpu.safetensors_io import (
        init_model_params,
        params_to_numpy_f32,
        save_safetensors_numpy,
    )
    from scripts.train_tpu_v72 import _validate_league_anchor_cfg_compat

    cfg_v6 = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, retro_event_pool=False, retro_event_residual=False
    )
    cfg_legacy_retro = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, retro_event_pool=True, retro_event_residual=False
    )
    cfg_res_only = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, retro_event_pool=False, retro_event_residual=True
    )
    cfg_pool_and_res = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, retro_event_pool=True, retro_event_residual=True
    )

    p_base_np = params_to_numpy_f32(init_model_params(cfg_v6, seed=5630))
    p_res_np = params_to_numpy_f32(init_model_params(cfg_res_only, seed=5631))

    with tempfile.TemporaryDirectory(prefix="w56_retro_compat_") as td:
        td_p = Path(td)
        f_v6 = td_p / "v6_base.safetensors"
        f_legacy = td_p / "legacy_retro.safetensors"
        f_res = td_p / "res_only.safetensors"
        f_pool_res = td_p / "pool_and_res.safetensors"

        save_safetensors_numpy(f_v6, p_base_np, cfg=cfg_v6)
        save_safetensors_numpy(f_legacy, p_base_np, cfg=cfg_legacy_retro)
        save_safetensors_numpy(f_res, p_res_np, cfg=cfg_res_only)
        save_safetensors_numpy(f_pool_res, p_res_np, cfg=cfg_pool_and_res)

        # Allowed pairs: v6 (pool=False, res=False) under (pool=True, res=True) & (pool=False, res=True).
        for anc_f, act_c in (
            (f_v6, cfg_v6),
            (f_v6, cfg_pool_and_res),
            (f_v6, cfg_res_only),
            (f_legacy, cfg_legacy_retro),
            (f_res, cfg_res_only),
            (f_res, cfg_pool_and_res),
            (f_pool_res, cfg_pool_and_res),
            (f_pool_res, cfg_res_only),
        ):
            _validate_league_anchor_cfg_compat(str(anc_f), act_c)

        # Rejected pairs: legacy replacement-mode (pool=True, res=False) under res=True actors,
        # and residual actors under non-residual actors!
        for anc_f, act_c, exp_field in (
            (f_legacy, cfg_pool_and_res, "retro_event_residual"),
            (f_legacy, cfg_res_only, "retro_event_residual"),
            (f_legacy, cfg_v6, "retro_event_pool"),
            (f_v6, cfg_legacy_retro, "retro_event_pool"),
            (f_res, cfg_v6, "retro_event_residual"),
            (f_res, cfg_legacy_retro, "retro_event_residual"),
            (f_pool_res, cfg_v6, "retro_event_residual"),
            (f_pool_res, cfg_legacy_retro, "retro_event_residual"),
        ):
            raised = False
            try:
                _validate_league_anchor_cfg_compat(str(anc_f), act_c)
            except ValueError as exc:
                raised = exp_field in str(exc)
            assert raised, f"Expected ValueError mentioning {exp_field} for {anc_f.name} vs {act_c}"
