from __future__ import annotations

try:
    from _critic_perm24_birkhoff_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )
except ModuleNotFoundError:
    from tests._critic_perm24_birkhoff_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )


try:
    from _critic_perm24_birkhoff_lib import (
        _PERM24_MAT_4X4_NP,
        K_PERMS_24,
        PERM24_LOSS_SCALE,
        PRIV_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        Path,
        V72ModelConfig,
        V72RlConfig,
        boot_val_infer_params_to_dict,
        compute_canary_logit_hash,
        count_params,
        critic_perm24_ce_loss,
        expected_param_specs,
        forward_model,
        importlib,
        infer_model_cfg_from_ckpt,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        math,
        muon_slice_map,
        np,
        optimizer_step,
        os,
        pack_boot_val_infer_params,
        param_allows_wd,
        payoff_vector,
        perm4_to_index,
        perms24_to_marginals4x4,
        privq_minibatch_loss,
        privq_tv_loss,
        rank4_soft_ce_loss,
        ranks4_to_perm_index,
        save_safetensors_params,
        st_safe_open,
        sys,
        tempfile,
        value_head_forward,
        value_head_forward_sb,
    )
except ModuleNotFoundError:
    from tests._critic_perm24_birkhoff_lib import (
        _PERM24_MAT_4X4_NP,
        K_PERMS_24,
        PERM24_LOSS_SCALE,
        PRIV_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        Path,
        V72ModelConfig,
        V72RlConfig,
        boot_val_infer_params_to_dict,
        compute_canary_logit_hash,
        count_params,
        critic_perm24_ce_loss,
        expected_param_specs,
        forward_model,
        importlib,
        infer_model_cfg_from_ckpt,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        math,
        muon_slice_map,
        np,
        optimizer_step,
        os,
        pack_boot_val_infer_params,
        param_allows_wd,
        payoff_vector,
        perm4_to_index,
        perms24_to_marginals4x4,
        privq_minibatch_loss,
        privq_tv_loss,
        rank4_soft_ce_loss,
        ranks4_to_perm_index,
        save_safetensors_params,
        st_safe_open,
        sys,
        tempfile,
        value_head_forward,
        value_head_forward_sb,
    )


__all__ = [
    "K_PERMS_24",
    "PERM24_LOSS_SCALE",
    "PRIV_WIRE_WIDTH",
    "SEQ_LEN",
    "_ENV_SETUP_DONE",
    "_PERM24_MAT_4X4_NP",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_load_train_tpu_v72_module",
    "_make_synthetic_privq_inputs",
    "_onehot_from_perm_indices",
    "_train_one_step",
    "boot_val_infer_params_to_dict",
    "compute_canary_logit_hash",
    "count_params",
    "critic_perm24_ce_loss",
    "expected_param_specs",
    "forward_model",
    "importlib",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jnp",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "math",
    "muon_slice_map",
    "np",
    "optimizer_step",
    "os",
    "pack_boot_val_infer_params",
    "param_allows_wd",
    "payoff_vector",
    "perm4_to_index",
    "perms24_to_marginals4x4",
    "privq_minibatch_loss",
    "privq_tv_loss",
    "rank4_soft_ce_loss",
    "ranks4_to_perm_index",
    "save_safetensors_params",
    "st_safe_open",
    "sys",
    "tempfile",
    "value_head_forward",
    "value_head_forward_sb",
]


def _load_train_tpu_v72_module() -> Any:
    script_path = _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_perm24_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_privq_inputs(
    rng: np.random.Generator,
    cfg: V72ModelConfig,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    tok = jnp.asarray(
        rng.normal(0.0, 0.35, size=(batch_size, SEQ_LEN, PRIV_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev = jnp.zeros((batch_size, cfg.max_events), dtype=jnp.uint32)
    el = jnp.zeros((batch_size,), dtype=jnp.int32)
    ch_desc = np.full((batch_size, 16), -1, dtype=np.int8)
    ch_desc[:, 0] = 0
    ch_desc[:, 1] = 1
    ch_desc[:, 3] = 0
    ch_desc[:, 7] = 0
    return tok, ev, el, jnp.asarray(ch_desc)


def _onehot_from_perm_indices(perm_indices: np.ndarray) -> np.ndarray:
    return _PERM24_MAT_4X4_NP[np.asarray(perm_indices, dtype=np.int32)].copy()


def _train_one_step(
    params: dict[str, jax.Array],
    opt_state: Any,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    tok: jax.Array,
    ev: jax.Array,
    el: jax.Array,
    ch_desc: jax.Array,
    term_ret: jax.Array,
    term_oh: jax.Array,
    hlg_tgt: jax.Array,
    hlg_mask: jax.Array,
    u4: jax.Array,
    *,
    lr: float = 3.0e-3,
) -> tuple[dict[str, jax.Array], Any, jax.Array]:
    def _lfn(p: dict[str, jax.Array]) -> jax.Array:
        lv, _ = privq_minibatch_loss(
            p,
            cfg,
            rl_cfg,
            tokens_priv_bf16=tok,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc,
            returns=term_ret,
            rank4_soft_tgt=term_oh,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            kernel_ops={},
        )
        return lv

    lv, grads = jax.value_and_grad(_lfn)(params)
    new_p, new_st, _ = optimizer_step(
        params,
        grads,
        opt_state,
        cfg,
        lr=jnp.float32(lr),
        region_b_wd=0.0,
        rl_cfg=rl_cfg,
    )
    return new_p, new_st, lv
