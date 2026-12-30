from __future__ import annotations

try:
    from _vr3_zero_bias_common import (
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _tiny_actor_cfg,
        _tiny_privq_cfg,
        init_model_params,
        jnp,
        make_initial_train_state,
        mock,
        np,
        train_tpu_v72,
    )
except ModuleNotFoundError:
    from tests._vr3_zero_bias_common import (
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _tiny_actor_cfg,
        _tiny_privq_cfg,
        init_model_params,
        jnp,
        make_initial_train_state,
        mock,
        np,
        train_tpu_v72,
    )


def test_standalone_abc2_activates_actor_qpub_active_gate() -> None:
    """Standalone ABC-2 (qpub_weight=0, vh_priv_blend=0.5) activates actor_qpub_active cleanly."""
    a_cfg = _tiny_actor_cfg()
    q_cfg = _tiny_privq_cfg(enable_draw_cv37_head=False)
    rl_abc2 = V72RlConfig(
        gens=50,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        actor_rank4_weight=0.05,
        actor_hlgauss_weight=0.03,
        actor_qpub_rank4_weight=0.0,
        actor_vh_priv_blend=0.5,
        skip_actor_value_head=False,
        kl_ema_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        aivat_in_rl=False,
        unify_trunc_head=False,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_abc2, pack_steps=2, seed=920, auto_warmup_compile=False
    )
    assert trainer._use_actor_qpub is False
    assert trainer._use_actor_vh_priv is True

    class _MiniPool:
        def __init__(self, bc: int = 4) -> None:
            self.bc = bc
            self._rng = np.random.default_rng(921)
            self._step = 0
            M = bc * 8
            self._v: dict[str, Any] = {
                "tok_pub_u16": np.zeros((bc, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
                "tok_pub_pad128_u16": np.zeros((bc, SEQ_LEN, 128), dtype=np.uint16),
                "priv_extra_u16": np.zeros((bc, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
                "events_u32": np.zeros((bc, 72), dtype=np.uint32),
                "event_lens": np.ones((bc,), dtype=np.int32),
                "desc_compact": np.zeros((M, 16), dtype=np.int8),
                "desc_bk": np.zeros((bc, 32, 16), dtype=np.int8),
                "cand_action_id_bk": np.zeros((bc, 32), dtype=np.int32),
                "cand_game_id": np.full((M,), bc, dtype=np.int32),
                "cand_action_id": np.zeros((M,), dtype=np.int32),
                "cand_offsets": np.arange(bc, dtype=np.int32) * 8,
                "legal_counts": np.full((bc,), 4, dtype=np.int32),
                "b1_cd1_u8": np.zeros((bc, 4, 37), dtype=np.uint8),
                "b2_wait_u64": np.zeros((bc, 3), dtype=np.uint64),
                "b2_danger_u64": np.zeros((bc, 3), dtype=np.uint64),
                "actor_seat": np.arange(bc, dtype=np.int32) & 3,
                "term_done": np.zeros((bc,), dtype=np.uint8),
                "kyoku_done": np.zeros((bc,), dtype=np.uint8),
                "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (bc, 1)),
                "ds4_pts": np.zeros((bc, 4), dtype=np.float32),
                "scores4": np.full((bc, 4), 250.0, dtype=np.float32),
                "step_stats_u32": np.zeros((10,), dtype=np.uint32),
            }
            self._fill()

        def _fill(self) -> None:
            v = self._v
            bf16_dt = np.dtype(jnp.bfloat16)
            v["tok_pub_u16"][:] = (
                self._rng.normal(0.0, 0.2, size=(self.bc, SEQ_LEN, PUBLIC_WIRE_WIDTH))
                .astype(bf16_dt)
                .view(np.uint16)
            )
            v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH] = v["tok_pub_u16"]
            v["priv_extra_u16"][:] = (
                self._rng.normal(0.0, 0.2, size=(self.bc, SEQ_LEN, PRIV_EXTRA_COLS))
                .astype(bf16_dt)
                .view(np.uint16)
            )
            for k_i in range(4):
                v["desc_bk"][:, k_i, 0] = k_i
                v["desc_bk"][:, k_i, 1] = 1
                v["cand_action_id_bk"][:, k_i] = k_i
            v["actor_seat"][:] = (np.arange(self.bc, dtype=np.int32) + self._step) & 3

        def views(self, cohort: int) -> dict[str, Any]:
            del cohort
            return self._v

        def step_and_encode(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self._step += 1
            self._fill()

    pool = _MiniPool(bc=4)
    ap = init_model_params(a_cfg, seed=922)
    qp = init_model_params(q_cfg, seed=923)
    state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=924)

    seen_gates: list[bool | None] = []
    orig_actor_mb = trainer._actor_mb_step

    def _spy_actor_mb(*f_args: Any, **f_kwargs: Any) -> Any:
        gate_arg = f_args[-1]
        seen_gates.append(None if gate_arg is None else bool(np.asarray(gate_arg)))
        return orig_actor_mb(*f_args, **f_kwargs)

    trainer._actor_mb_step = _spy_actor_mb
    state, _ = trainer.run_generation(state, pool, 1)
    state, _ = trainer.run_generation(state, pool, 45)
    assert seen_gates == [False, True], (
        f"Expected standalone ABC-2 actor_qpub_active=[False, True] at gen=1,45, got {seen_gates}"
    )

    # Also verify train_tpu_v72 startup hard guard rejects skip_actor_value_head=True + vh_blend > 0
    bad_ns = mock.Mock(
        actor_gpa_mu_x=0.0,
        actor_gpa_mu_y=0.0,
        enable_hyperball=False,
        s34_reset_prob=0.0,
        crn_group=1,
        draw_cv37_weight=0.0,
        privq_factorization_a=True,
        actor_vh_priv_blend=0.5,
        skip_actor_value_head=True,
    )
    raised_vh = False
    try:
        train_tpu_v72._validate_wave4_startup_args(bad_ns)
    except ValueError as exc:
        raised_vh = "skip-actor-value-head" in str(exc)
    assert raised_vh, (
        "Expected startup ValueError for actor_vh_priv_blend > 0 with skip_actor_value_head"
    )
