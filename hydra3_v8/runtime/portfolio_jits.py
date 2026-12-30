"""portfolio_jits runtime helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from hydra3_v8.runtime.b1_sinkhorn import b1_sinkhorn_probs_from_logits, decode_b2_wait_probs_jax
from hydra3_v8.runtime.flat_pub import (
    _FLAT_W_DB_U32,
    _FLAT_W_TOK_META_U32,
    _FLAT_W_TOK_TILE_U32,
    _FLAT_W_TOK_U32,
    _find_slice_key,
    _get_rollout_pub_slices,
    _is_packed_pub_slices,
    _slice_start_u32,
    _slice_total_words,
    _slices_use_start_len,
)
from hydra3_v8.runtime.infonce_score import unpack_encoded_b39


def _resolve_rollout_bucket_specs(
    mext: Any,
    model_cfg: Any,
    buckets: tuple[int, ...],
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> tuple[
    dict[int, tuple[int, ...]],
    dict[int, tuple[int, int]],
    bool,
    bool,
    int,
    int,
    int,
]:
    """Validate wire compatibility and resolve per-bucket SoA `uint32` slice offsets."""
    from hydra3_tpu import config as tpu_cfg

    tok_ext_cols = int(tpu_cfg.TOK_EXT_COLS_V73)
    cand_feat_cols = int(tpu_cfg.CAND_FEAT_COLS_V73)
    wv_i = int(wire_v)
    if packed_tok_pub and wv_i not in (6, 8):
        raise ValueError(
            f"--packed-tok-pub requires wire_version in (6, 8), got wire_version={wv_i}"
        )
    max_ev_fn = getattr(tpu_cfg, "default_max_events_for_wire", lambda w: 96 if int(w) == 7 else 72)
    has_ext_fn = getattr(tpu_cfg, "wire_has_tok_ext", lambda w: int(w) in (7, 8))
    has_cf_fn = getattr(tpu_cfg, "wire_has_cand_feat", lambda w: int(w) == 7)
    max_ev = int(max_ev_fn(wv_i))
    pool_has_ext = bool(has_ext_fn(wv_i))
    pool_has_cf = bool(has_cf_fn(wv_i))
    cfg_has_ext = bool(getattr(model_cfg, "has_tok_ext", False))
    cfg_has_cf = bool(getattr(model_cfg, "has_cand_feat", False))
    cfg_wv = int(getattr(model_cfg, "wire_version", wv_i))
    if cfg_has_ext and (not pool_has_ext or cfg_wv != wv_i):
        raise ValueError(
            f"Rollout model wire_version={cfg_wv} requires matching tok_ext encoding, "
            f"but search pool wire_version={wv_i} is incompatible; pass --wire-version {cfg_wv}."
        )
    if cfg_has_cf and not pool_has_cf:
        raise ValueError(
            f"Rollout model wire_version={cfg_wv} requires cand_feat, "
            f"but search pool wire_version={wv_i} lacks maj_cand_feat_u16."
        )
    offsets_by_b: dict[int, tuple[int, ...]] = {}
    splits: dict[int, tuple[int, int]] = {}
    for b in buckets:
        sl = _get_rollout_pub_slices(mext, b, wv_i, packed_tok_pub=packed_tok_pub, sp=sp)
        if sl is None:
            raise RuntimeError(
                f"Unable to resolve rollout flat pub slices (bucket={b}, wire_version={wv_i}, "
                f"packed_tok_pub={packed_tok_pub})"
            )
        is_packed = _is_packed_pub_slices(sl)
        if packed_tok_pub and not is_packed:
            raise RuntimeError(
                f"packed_tok_pub=True requested, but slice dict lacks 'tok_tile_u32'/'tok_meta_u16' "
                f"(bucket={b}, wire_version={wv_i})"
            )
        start_len = _slices_use_start_len(sl)
        tot_w = _slice_total_words(sl)
        n_ext = (b * 39 * tok_ext_cols) // 2
        n_cf = (b * 32 * cand_feat_cols) // 2
        if is_packed:
            tt_key = "tok_tile_u32" if "tok_tile_u32" in sl else "maj_tok_tile_u32"
            tm_key = "tok_meta_u16" if "tok_meta_u16" in sl else "maj_tok_meta_u16"
            s_mt = -1
            s_tt = _slice_start_u32(sl, tt_key)
            s_tm = _slice_start_u32(sl, tm_key)
        else:
            tok_key = _find_slice_key(sl, ("maj_tok_u16", "tok_pub"))
            if tok_key is None:
                raise KeyError(f"Unpacked slice dict missing 'maj_tok_u16'/'tok_pub': {list(sl)}")
            s_mt = _slice_start_u32(sl, tok_key)
            s_tt = -1
            s_tm = -1
        ext_key = (
            _find_slice_key(
                sl,
                ("maj_tok_ext_u16", "tok_ext", "tok_ext_u16"),
                min_span=n_ext,
                start_len=start_len,
            )
            if pool_has_ext
            else None
        )
        cf_key = (
            _find_slice_key(
                sl,
                ("maj_cand_feat_u16", "cand_feat", "cand_feat_u16"),
                min_span=n_cf,
                start_len=start_len,
            )
            if (pool_has_cf and not is_packed)
            else None
        )
        s_ext = _slice_start_u32(sl, ext_key) if ext_key is not None else -1
        s_cf = _slice_start_u32(sl, cf_key) if cf_key is not None else -1
        if (cfg_has_ext or pool_has_ext) and s_ext < 0:
            raise ValueError(
                f"Rollout slice dict missing tok_ext for wire_version={wv_i} "
                f"(bucket={b}, packed_tok_pub={is_packed})"
            )
        if cfg_has_cf and s_cf < 0:
            raise ValueError(
                f"Rollout slice dict missing cand_feat for wire_version={wv_i} "
                f"(bucket={b}, packed_tok_pub={is_packed})"
            )
        ev_key = _find_slice_key(sl, ("maj_ev_u32", "events_u32", "ev_u32"))
        db_key = _find_slice_key(sl, ("maj_desc_bk_i8", "desc_bk", "desc_bk_i8"))
        if ev_key is None or db_key is None:
            raise KeyError(f"Rollout slice dict missing events/desc_bk keys: {list(sl)}")
        s_me = _slice_start_u32(sl, ev_key)
        s_md = _slice_start_u32(sl, db_key)
        if "event_lens" in sl and "legal_counts" in sl:
            s_el = _slice_start_u32(sl, "event_lens")
            s_lc = _slice_start_u32(sl, "legal_counts")
        elif "meta_i32" in sl:
            s_el = _slice_start_u32(sl, "meta_i32")
            s_lc = s_el + b
        else:
            raise KeyError(
                f"Rollout slice dict missing meta_i32 or event_lens/legal_counts: {list(sl)}"
            )
        if is_packed and (
            s_tt + b * _FLAT_W_TOK_TILE_U32 > tot_w or s_tm + b * _FLAT_W_TOK_META_U32 > tot_w
        ):
            raise ValueError(
                f"Packed slice out of bounds (b={b}, s_tt={s_tt}, s_tm={s_tm}, tot_w={tot_w})"
            )
        if (not is_packed) and (s_mt + b * _FLAT_W_TOK_U32 > tot_w):
            raise ValueError(
                f"Unpacked tok slice out of bounds (b={b}, s_mt={s_mt}, tot_w={tot_w})"
            )
        if (
            s_me + b * max_ev > tot_w
            or s_md + b * _FLAT_W_DB_U32 > tot_w
            or s_el + b > tot_w
            or s_lc + b > tot_w
            or (s_ext >= 0 and s_ext + n_ext > tot_w)
            or (s_cf >= 0 and s_cf + n_cf > tot_w)
        ):
            raise ValueError(
                f"Rollout tail slice out of bounds (b={b}, s_me={s_me}, s_md={s_md}, "
                f"s_el={s_el}, s_lc={s_lc}, tot_w={tot_w})"
            )
        s_tail = min(s_me, s_md, s_el, s_lc)
        splits[b] = (s_tail, tot_w)
        offsets_by_b[b] = (b, s_mt, s_tt, s_tm, s_ext, n_ext, s_cf, n_cf, s_me, s_md, s_el, s_lc)
    return offsets_by_b, splits, cfg_has_ext, cfg_has_cf, max_ev, tok_ext_cols, cand_feat_cols


def _rollout_flat_u32_forward_jax(
    inf_p: Any,
    model_cfg: Any,
    kernel_ops: dict[str, Any],
    flat_u32: Any,
    off: tuple[int, ...],
    *,
    cfg_has_ext: bool,
    cfg_has_cf: bool,
    max_ev: int,
    tok_ext_cols: int,
    cand_feat_cols: int,
) -> Any:
    """Unpack one SoA `flat_u32` buffer (unpacked or bit-packed) and return greedy `[b0]` actions."""
    import jax.numpy as jnp
    from hydra3_tpu.eval_tpu import eval_infer_params_to_dict
    from hydra3_tpu.model import forward_model
    from jax import lax

    b0, mt, s_tt, s_tm, ext, ne, cf, ncf, me, md, s_el, s_lc = off
    is_packed = (s_tt >= 0) and (s_tm >= 0)
    t_ext = (
        lax.bitcast_convert_type(
            flat_u32[ext : ext + ne].reshape(b0, 39, tok_ext_cols // 2),
            jnp.bfloat16,
        ).reshape(b0, 39, tok_ext_cols)
        if (ext >= 0 and cfg_has_ext)
        else None
    )
    c_f = (
        lax.bitcast_convert_type(
            flat_u32[cf : cf + ncf].reshape(b0, 32, cand_feat_cols // 2),
            jnp.bfloat16,
        ).reshape(b0, 32, cand_feat_cols)
        if (cf >= 0 and cfg_has_cf)
        else None
    )
    ev_u = flat_u32[me : me + b0 * max_ev].reshape(b0, max_ev)
    db_u = flat_u32[md : md + b0 * 128].reshape(b0, 32, 4)
    if s_lc == s_el + b0:
        meta_i = lax.bitcast_convert_type(flat_u32[s_el : s_el + 2 * b0], jnp.int32)
        el = meta_i[:b0]
        lc = jnp.maximum(meta_i[b0 : 2 * b0], jnp.int32(1))
    else:
        el = lax.bitcast_convert_type(flat_u32[s_el : s_el + b0], jnp.int32)
        lc = jnp.maximum(
            lax.bitcast_convert_type(flat_u32[s_lc : s_lc + b0], jnp.int32),
            jnp.int32(1),
        )
    if is_packed:
        tok_tile_u32 = flat_u32[s_tt : s_tt + _FLAT_W_TOK_TILE_U32 * b0].reshape(
            b0, _FLAT_W_TOK_TILE_U32
        )
        tok_meta_bf16 = lax.bitcast_convert_type(
            flat_u32[s_tm : s_tm + _FLAT_W_TOK_META_U32 * b0].reshape(b0, 5, 64),
            jnp.bfloat16,
        ).reshape(b0, 5, 128)
        out = forward_model(
            eval_infer_params_to_dict(inf_p),
            model_cfg,
            None,
            tokens_packed=(tok_tile_u32, tok_meta_bf16),
            tokens_ext_bf16=(t_ext if cfg_has_ext else None),
            events_u32=ev_u,
            event_lens=el,
            desc_bk=None,
            desc_u32=db_u,
            cand_feat_bf16=None,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=kernel_ops,
        )
    else:
        n_mt = (b0 * 39 * 128) // 2
        tok = lax.bitcast_convert_type(
            flat_u32[mt : mt + n_mt].reshape(b0, 39, 64), jnp.bfloat16
        ).reshape(b0, 39, 128)
        out = forward_model(
            eval_infer_params_to_dict(inf_p),
            model_cfg,
            tok,
            tokens_ext_bf16=(t_ext if cfg_has_ext else None),
            events_u32=ev_u,
            event_lens=el,
            desc_bk=None,
            desc_u32=db_u,
            cand_feat_bf16=(c_f if cfg_has_cf else None),
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=kernel_ops,
        )
    assert out.action_logits is not None
    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc[:, None]
    lg = jnp.where(valid, out.action_logits.astype(jnp.float32), jnp.float32(-1e30))
    return jnp.argmax(lg, axis=-1).astype(jnp.int32)


def build_rollout_bucket_jits(
    mext: Any,
    model_cfg: Any,
    kernel_ops: dict[str, Any],
    buckets: tuple[int, ...],
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> tuple[dict[int, Callable[..., Any]], dict[int, tuple[int, int]]]:
    """Build single-buffer contiguous `uint32` greedy rollout JITs and `(s_tail, total_words)`."""
    import jax

    offsets_by_b, splits, cfg_has_ext, cfg_has_cf, max_ev, tok_ext_cols, cand_feat_cols = (
        _resolve_rollout_bucket_specs(
            mext, model_cfg, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
        )
    )
    jits: dict[int, Callable[..., Any]] = {}
    for b in buckets:
        offsets = offsets_by_b[b]

        def _make_step(off: tuple[int, ...] = offsets) -> Callable[..., Any]:
            @jax.jit
            def _step(inf_p: Any, flat_u32: jax.Array) -> jax.Array:
                return _rollout_flat_u32_forward_jax(
                    inf_p,
                    model_cfg,
                    kernel_ops,
                    flat_u32,
                    off,
                    cfg_has_ext=cfg_has_ext,
                    cfg_has_cf=cfg_has_cf,
                    max_ev=max_ev,
                    tok_ext_cols=tok_ext_cols,
                    cand_feat_cols=cand_feat_cols,
                )

            return _step

        jits[b] = _make_step()
    return jits, splits


def _simplified_const_hoisting_enabled() -> bool:
    """Return True iff JAX hoists closed-over device arrays into `const_args` (0 HLO bloat)."""
    import jax

    if not bool(getattr(jax.config, "jax_use_simplified_jaxpr_constants", False)):
        return False
    try:
        from jax._src.interpreters import mlir as _jax_mlir

        return bool(getattr(_jax_mlir.LoweringParameters(), "hoist_constants_as_args", False))
    except (ImportError, AttributeError, TypeError):
        return True


class _ExplicitFusedPortfolioStep:
    """Zero-HLO-bloat fused `P`-model wrapper passing `portfolio_infs` explicitly."""

    def __init__(self, jit_fn: Callable[..., Any], p_infs: tuple[Any, ...]) -> None:
        self._jit_fn = jit_fn
        self._p_infs = p_infs

    def __call__(self, *flat_u32s: Any) -> Any:
        return self._jit_fn(self._p_infs, *flat_u32s)

    def lower(self, *flat_u32s: Any) -> Any:
        return self._jit_fn.lower(self._p_infs, *flat_u32s)


def build_bound_rollout_bucket_jits(
    mext: Any,
    model_cfg: Any,
    kernel_ops: dict[str, Any],
    inf_p: Any,
    buckets: tuple[int, ...],
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> tuple[dict[int, Callable[[Any], Any]], dict[int, tuple[int, int]]]:
    """Build closure-bound `const_args` rollout JITs taking only raw `flat_u32` (35 -> 1 leaves).

    Returns `({}, splits)` when JAX simplified-constants hoisting is disabled so closed-over
    device weights can never be serialized into StableHLO hex literals.
    """
    import jax

    offsets_by_b, splits, cfg_has_ext, cfg_has_cf, max_ev, tok_ext_cols, cand_feat_cols = (
        _resolve_rollout_bucket_specs(
            mext, model_cfg, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
        )
    )
    if not _simplified_const_hoisting_enabled():
        return {}, splits
    jits: dict[int, Callable[[Any], Any]] = {}
    for b in buckets:
        offsets = offsets_by_b[b]

        def _make_bound(off: tuple[int, ...] = offsets) -> Callable[[Any], Any]:
            @jax.jit
            def _step_bound(flat_u32: jax.Array) -> jax.Array:
                return _rollout_flat_u32_forward_jax(
                    inf_p,
                    model_cfg,
                    kernel_ops,
                    flat_u32,
                    off,
                    cfg_has_ext=cfg_has_ext,
                    cfg_has_cf=cfg_has_cf,
                    max_ev=max_ev,
                    tok_ext_cols=tok_ext_cols,
                    cand_feat_cols=cand_feat_cols,
                )

            return _step_bound

        jits[b] = _make_bound()
    return jits, splits


def build_fused_portfolio_rollout_jits(
    mext: Any,
    portfolio_cfgs: Sequence[Any],
    portfolio_ops: Sequence[dict[str, Any]],
    portfolio_infs: Sequence[Any],
    buckets: tuple[int, ...],
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> dict[int, Callable[..., Any]]:
    """Build 100% bit-exact single-JIT `P`-model super-wave callables `(u0, ..., u_{P-1}) -> [P, B]`.

    When JAX simplified-constants hoisting is active, closes over all `P` device-resident
    `EvalInferParams` as `const_args` (`0` HLO literal bloat, `0` dynamic weight leaves). When
    hoisting is unavailable (e.g., `jax` imported prior to setting
    `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=1` or older JAX 0.5-0.8), passes `portfolio_infs` as an
    explicit runtime argument so `P=3` super-waves keep 3x fewer PJRT launches with 0 HLO bloat.
    """
    p_cnt = len(portfolio_cfgs)
    if p_cnt < 2:
        return {}
    if len(portfolio_ops) != p_cnt or len(portfolio_infs) != p_cnt:
        raise ValueError(
            f"Portfolio length mismatch: cfgs={p_cnt}, ops={len(portfolio_ops)}, "
            f"infs={len(portfolio_infs)}"
        )

    import jax
    import jax.numpy as jnp

    hoist_consts = _simplified_const_hoisting_enabled()
    p_infs_tuple = tuple(portfolio_infs)
    per_m_specs = [
        _resolve_rollout_bucket_specs(
            mext, pc, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
        )
        for pc in portfolio_cfgs
    ]
    fused_jits: dict[int, Callable[..., Any]] = {}
    for b in buckets:
        slice_specs = tuple(
            (
                portfolio_infs[m],
                portfolio_cfgs[m],
                portfolio_ops[m],
                per_m_specs[m][0][b],
                per_m_specs[m][2],
                per_m_specs[m][3],
                per_m_specs[m][4],
                per_m_specs[m][5],
                per_m_specs[m][6],
            )
            for m in range(p_cnt)
        )

        if hoist_consts:

            def _make_fused_const(
                specs: tuple[tuple[Any, ...], ...] = slice_specs,
            ) -> Callable[..., Any]:
                @jax.jit
                def _step_fused(*flat_u32s: jax.Array) -> jax.Array:
                    acts = [
                        _rollout_flat_u32_forward_jax(
                            inf_m,
                            cfg_m,
                            ops_m,
                            flat_u32s[m_i],
                            off_m,
                            cfg_has_ext=has_ext_m,
                            cfg_has_cf=has_cf_m,
                            max_ev=max_ev_m,
                            tok_ext_cols=te_cols_m,
                            cand_feat_cols=cf_cols_m,
                        )
                        for m_i, (
                            inf_m,
                            cfg_m,
                            ops_m,
                            off_m,
                            has_ext_m,
                            has_cf_m,
                            max_ev_m,
                            te_cols_m,
                            cf_cols_m,
                        ) in enumerate(specs)
                    ]
                    return jnp.stack(acts, axis=0)

                return _step_fused

            fused_jits[b] = _make_fused_const()
        else:

            def _make_fused_explicit(
                specs: tuple[tuple[Any, ...], ...] = slice_specs,
            ) -> Callable[..., Any]:
                @jax.jit
                def _step_fused_explicit(
                    infs_arg: tuple[Any, ...], *flat_u32s: jax.Array
                ) -> jax.Array:
                    acts = [
                        _rollout_flat_u32_forward_jax(
                            infs_arg[m_i],
                            cfg_m,
                            ops_m,
                            flat_u32s[m_i],
                            off_m,
                            cfg_has_ext=has_ext_m,
                            cfg_has_cf=has_cf_m,
                            max_ev=max_ev_m,
                            tok_ext_cols=te_cols_m,
                            cand_feat_cols=cf_cols_m,
                        )
                        for m_i, (
                            _inf_m,
                            cfg_m,
                            ops_m,
                            off_m,
                            has_ext_m,
                            has_cf_m,
                            max_ev_m,
                            te_cols_m,
                            cf_cols_m,
                        ) in enumerate(specs)
                    ]
                    return jnp.stack(acts, axis=0)

                return _ExplicitFusedPortfolioStep(_step_fused_explicit, p_infs_tuple)

            fused_jits[b] = _make_fused_explicit()
    return fused_jits


def build_root_actor_jit(
    hero_cfg: Any,
    hero_ops: dict[str, Any],
    *,
    oracle_belief: bool,
    want_encoded: bool,
    is_nwm: bool = False,
    b2_danger_bias: float = 0.0,
) -> Callable[..., Any]:
    """Compile root Actor forward JIT returning action logits plus optional belief/encoding."""
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.model import forward_model
    from jax import lax

    @jax.jit
    def _root_jit(
        hp: Any,
        tok: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        tok_ext: jax.Array | None = None,
        cf: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        tok_bf16 = lax.bitcast_convert_type(tok, jnp.bfloat16)
        te_bf = lax.bitcast_convert_type(tok_ext, jnp.bfloat16) if tok_ext is not None else None
        cf_bf = lax.bitcast_convert_type(cf, jnp.bfloat16) if cf is not None else None
        out = forward_model(
            hp,
            hero_cfg,
            tok_bf16,
            tokens_ext_bf16=te_bf,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=cf_bf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=bool(oracle_belief),
            kernel_ops=hero_ops,
        )
        assert out.action_logits is not None
        res: dict[str, jax.Array] = {"action_logits": out.action_logits.astype(jnp.float32)}
        if not oracle_belief:
            if out.b1_logits is not None:
                res["b1_probs"] = b1_sinkhorn_probs_from_logits(out.b1_logits, tok_bf16)
            if out.b2_wait_logits is not None:
                res["b2_wait_probs"] = decode_b2_wait_probs_jax(out.b2_wait_logits, is_nwm=is_nwm)
            if out.b2_danger_logits is not None:
                b2_d_lg = out.b2_danger_logits.astype(jnp.float32)
                res["b2_danger_logits"] = b2_d_lg
                res["b2_danger_probs"] = jax.nn.sigmoid(b2_d_lg + jnp.float32(b2_danger_bias))
            if want_encoded:
                res["encoded"] = unpack_encoded_b39(out.encoded, int(tok.shape[0]))
        return res

    return _root_jit
