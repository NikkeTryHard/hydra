from __future__ import annotations

from ._common import (
    Any,
    Path,
    V8SearchConfig,
    V8SearchEngine,
    create_belief_search_pool,
    ensure_tpu_import_path,
    np,
    resolve_flat_pub_layout,
)


def _wave148e_cpp_sections3() -> None:
    # 3) Live `@jax.jit` + real C++ `BeliefSearchPool` parity test with back-to-back same-bucket
    #    coalesced launches across BOTH unpacked (wv=6) and packed (wv=8, packed_tok_pub=True).
    ensure_tpu_import_path()
    try:
        import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
        import jax
        import jax.numpy as jnp
    except ImportError:
        return
    if (not hasattr(mext_live.BeliefSearchPool, "coalesce_slots_flat_pub_u32")) or (
        not Path("mahcu/assets").is_dir()
    ):
        return

    class _HideCppCoalesceProxy:
        """Transparent proxy hiding `coalesce_slots_flat_pub_u32` for exact Python reference."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            if name == "coalesce_slots_flat_pub_u32":
                raise AttributeError(name)
            return getattr(self._inner, name)

    class _UnwrapMextProxy:
        """Forwards `mext_live` calls while unwrapping `_HideCppCoalesceProxy` for C++ samplers."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def sample_conserved_worlds_b1_b2_batch(self, sp: Any, *a: Any, **kw: Any) -> Any:
            return self._inner.sample_conserved_worlds_b1_b2_batch(
                getattr(sp, "_inner", sp), *a, **kw
            )

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    mext_unwrap = _UnwrapMextProxy(mext_live)

    live_buckets = (32, 64, 128, 256)

    def _run_live_pair(live_wv: int, live_packed: bool) -> None:
        ep_live = mext_live.ExtEvalPool(
            tables_dir="mahcu/assets",
            batch_per_cohort=32,
            num_cohorts=1,
            num_threads=4,
            opp_type="v72",
            hero_wire_version=live_wv,
            opp_wire_version=6,
        )
        ep_live.reset_ext_eval(
            seed=91042 + live_wv,
            total_games=32,
            bidirectional=True,
            indep_dir_seeds=False,
            use_aivat=False,
            opp_type="v72",
        )
        prep_live = ep_live.prepare_cohort_initial(0, (32,), (32,))
        while int(prep_live["n_hero"]) < 8:
            nh = int(prep_live["n_hero"])
            no = int(prep_live["n_opp"])
            prep_live = ep_live.step_and_prepare_cohort(
                0,
                np.zeros((nh,), dtype=np.int32),
                np.zeros((no,), dtype=np.int32),
                (32,),
                (32,),
            )
        nh_live = int(prep_live["n_hero"])
        lc_live = np.asarray(prep_live["hero_legal_counts"][:nh_live], dtype=np.int32)
        logits_live = np.full((nh_live, 32), -9.0, dtype=np.float32)
        for i_r in range(nh_live):
            m_ok = max(1, min(4, int(lc_live[i_r])))
            for j_c in range(m_ok):
                logits_live[i_r, j_c] = np.float32(1.1 - 0.04 * j_c)

        sp_ref = create_belief_search_pool(
            mext_live,
            "mahcu/assets",
            batch_size=256,
            num_threads=4,
            wire_version=live_wv,
            num_slots=6,
            packed_tok_pub=live_packed,
        )
        sp_fast = create_belief_search_pool(
            mext_live,
            "mahcu/assets",
            batch_size=256,
            num_threads=4,
            wire_version=live_wv,
            num_slots=6,
            packed_tok_pub=live_packed,
        )
        live_splits: dict[int, tuple[int, int]] = {}
        live_lays: dict[int, Any] = {}
        for b_i in live_buckets:
            lay_i = resolve_flat_pub_layout(
                mext_live, b_i, live_wv, packed_tok_pub=live_packed, sp=sp_fast
            )
            assert lay_i is not None
            live_lays[b_i] = lay_i
            live_splits[b_i] = (lay_i.s_ev, lay_i.tot_w)

        def _make_jax_bound_jits(m_tag: int) -> dict[int, Any]:
            out_d: dict[int, Any] = {}
            for b_i in live_buckets:
                lay_i = live_lays[b_i]
                s_ev = int(lay_i.s_ev)
                w_ev = int(lay_i.w_ev)
                s_lc = int(lay_i.s_meta + b_i)

                @jax.jit
                def _fn(
                    flat_u32: Any,
                    _b: int = b_i,
                    _sev: int = s_ev,
                    _wev: int = w_ev,
                    _slc: int = s_lc,
                    _m: int = m_tag,
                ) -> Any:
                    ev_mat = flat_u32[_sev : _sev + _b * _wev].reshape(_b, _wev)
                    lc_v = jnp.maximum(flat_u32[_slc : _slc + _b].astype(jnp.int32), 1)
                    # Lightweight loop keeps async CPU PJRT compute busy briefly so back-to-back
                    # same-bucket coalesced launches overlap in flight.
                    acc0 = jnp.sum(ev_mat.astype(jnp.uint32), axis=1) + jnp.uint32(_m * 13 + 7)
                    acc = jax.lax.fori_loop(
                        0,
                        16,
                        lambda k, v: v * jnp.uint32(1664525) + jnp.uint32(1013904223 + k),
                        acc0,
                    )
                    return (acc % lc_v.astype(jnp.uint32)).astype(jnp.int32)

                out_d[b_i] = _fn
            return out_d

        jax_bound = (_make_jax_bound_jits(0), _make_jax_bound_jits(1))
        jax_single = tuple(
            {b_i: (lambda _p, fl, _f=fn: _f(fl)) for b_i, fn in bj.items()} for bj in jax_bound
        )

        def _run_live(sp_obj: Any) -> tuple[np.ndarray, V8SearchEngine]:
            cfg_l = V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                rollout_ckpts="m0.st,m1.st",
                wire_version=live_wv,
                packed_tok_pub=live_packed,
                k_worlds=8,
                shortlist_m=4,
                tau=0.025,
                margin_thr=2.0,
                seq_halving=False,
                max_rollout_ply=200,
                fuse_portfolio_waves=False,
                seed=91042,
            )
            eng = V8SearchEngine(
                cfg=cfg_l,
                mext=mext_unwrap,
                eval_pool=ep_live,
                sp=sp_obj,
                root_actor_fn=lambda *_a: {
                    "action_logits": logits_live,
                    "b1_probs": np.full((nh_live, 4, 37), 0.25, dtype=np.float32),
                    "b2_wait_probs": np.full((nh_live, 3, 34), 0.1, dtype=np.float32),
                },
                portfolio_infer_params=("p0", "p1"),
                portfolio_rollout_jits=jax_single,
                pub_splits=live_splits,
                rollout_buckets=live_buckets,
                wave_cap=64,
                u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
                sharding=None,
                b2_logit_bias=0.0,
                is_cpu=True,
                num_slots=6,
                portfolio_bound_jits=jax_bound,
                fuse_portfolio_waves=False,
                packed_tok_pub=live_packed,
            )
            try:
                ch = eng.select_cohort_actions(0, prep_live)
            finally:
                eng.close()
            return ch, eng

        ch_l_fast, eng_l_fast = _run_live(sp_fast)
        ch_l_ref, eng_l_ref = _run_live(_HideCppCoalesceProxy(sp_ref))
        np.testing.assert_array_equal(ch_l_fast, ch_l_ref)
        assert eng_l_fast.telemetry.to_dict() == eng_l_ref.telemetry.to_dict()
        assert eng_l_fast._cpp_coalesce_calls > 0
        assert eng_l_fast._cpp_coalesce_busy_fallbacks > 0
        assert eng_l_fast._tail_coalesced_launches == eng_l_ref._tail_coalesced_launches > 0

    for live_wv, live_packed in ((6, False), (8, True)):
        _run_live_pair(live_wv, live_packed)
