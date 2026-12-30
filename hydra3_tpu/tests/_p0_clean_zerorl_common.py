from __future__ import annotations

try:
    from _p0_clean_zerorl_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
    )


try:
    from _p0_clean_zerorl_lib import (
        MULTI_UTILITY_PROFILES,
        PUBLIC_WIRE_WIDTH,
        ContiguousCriticReplayRing,
        CriticReplayGroup,
        H3GrpOracle,
        Hydra3TpuTrainer,
        Path,
        StepOutcome,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        _b1_sinkhorn_fwd_impl,
        _build_batched_vgrp_rp,
        _cautious_adamw_tensor,
        _flat_raw_k_split_bounds,
        _flat_total_words,
        _ns_wide,
        actor_minibatch_loss,
        apply_crn_group_loo,
        b1_cd1_fused_kl_loss,
        compute_canary_logit_hash,
        compute_semimdp_gae,
        estimate_opp_cv_cstar,
        evaluate_h2h_tpu,
        forward_model,
        generation_schedule,
        init_model_params,
        init_opt_state,
        is_simbav2_row_unit,
        jax,
        jax_export,
        jax_mesh,
        jnp,
        json,
        load_opt_state_safetensors,
        load_safetensors_metadata,
        load_safetensors_params,
        make_initial_train_state,
        make_kernel_ops,
        math,
        np,
        opt_state_to_numpy,
        optimizer_step,
        os,
        param_allows_wd,
        params_to_numpy_f32,
        parse_multi_utility_mix,
        payoff_vector,
        privq_minibatch_loss,
        privq_tv_loss,
        reprice_q_rank4_st,
        resolve_opt_mode,
        save_opt_state_safetensors,
        save_safetensors_numpy,
        save_safetensors_params,
        solve_vr2_ridge_by_profile,
        solve_vr2_ridge_corr,
        sys,
        tempfile,
        time,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_lib import (
        MULTI_UTILITY_PROFILES,
        PUBLIC_WIRE_WIDTH,
        ContiguousCriticReplayRing,
        CriticReplayGroup,
        H3GrpOracle,
        Hydra3TpuTrainer,
        Path,
        StepOutcome,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        _b1_sinkhorn_fwd_impl,
        _build_batched_vgrp_rp,
        _cautious_adamw_tensor,
        _flat_raw_k_split_bounds,
        _flat_total_words,
        _ns_wide,
        actor_minibatch_loss,
        apply_crn_group_loo,
        b1_cd1_fused_kl_loss,
        compute_canary_logit_hash,
        compute_semimdp_gae,
        estimate_opp_cv_cstar,
        evaluate_h2h_tpu,
        forward_model,
        generation_schedule,
        init_model_params,
        init_opt_state,
        is_simbav2_row_unit,
        jax,
        jax_export,
        jax_mesh,
        jnp,
        json,
        load_opt_state_safetensors,
        load_safetensors_metadata,
        load_safetensors_params,
        make_initial_train_state,
        make_kernel_ops,
        math,
        np,
        opt_state_to_numpy,
        optimizer_step,
        os,
        param_allows_wd,
        params_to_numpy_f32,
        parse_multi_utility_mix,
        payoff_vector,
        privq_minibatch_loss,
        privq_tv_loss,
        reprice_q_rank4_st,
        resolve_opt_mode,
        save_opt_state_safetensors,
        save_safetensors_numpy,
        save_safetensors_params,
        solve_vr2_ridge_by_profile,
        solve_vr2_ridge_corr,
        sys,
        tempfile,
        time,
    )


__all__ = [
    "MULTI_UTILITY_PROFILES",
    "PUBLIC_WIRE_WIDTH",
    "_ENV_SETUP_DONE",
    "_REPO_ROOT",
    "ContiguousCriticReplayRing",
    "CriticReplayGroup",
    "H3GrpOracle",
    "Hydra3TpuTrainer",
    "Path",
    "StepOutcome",
    "TerminalVerifiedRing",
    "V72ModelConfig",
    "V72RlConfig",
    "_MockZeroRlPool",
    "_b1_sinkhorn_fwd_impl",
    "_build_batched_vgrp_rp",
    "_cautious_adamw_tensor",
    "_flat_raw_k_split_bounds",
    "_flat_total_words",
    "_make_dummy_actor_batch",
    "_ns_wide",
    "actor_minibatch_loss",
    "apply_crn_group_loo",
    "b1_cd1_fused_kl_loss",
    "compute_canary_logit_hash",
    "compute_semimdp_gae",
    "estimate_opp_cv_cstar",
    "evaluate_h2h_tpu",
    "forward_model",
    "generation_schedule",
    "init_model_params",
    "init_opt_state",
    "is_simbav2_row_unit",
    "jax",
    "jax_export",
    "jax_mesh",
    "jnp",
    "json",
    "load_opt_state_safetensors",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "make_initial_train_state",
    "make_kernel_ops",
    "math",
    "np",
    "opt_state_to_numpy",
    "optimizer_step",
    "os",
    "param_allows_wd",
    "params_to_numpy_f32",
    "parse_multi_utility_mix",
    "payoff_vector",
    "privq_minibatch_loss",
    "privq_tv_loss",
    "reprice_q_rank4_st",
    "resolve_opt_mode",
    "save_opt_state_safetensors",
    "save_safetensors_numpy",
    "save_safetensors_params",
    "solve_vr2_ridge_by_profile",
    "solve_vr2_ridge_corr",
    "sys",
    "tempfile",
    "time",
]


def _make_dummy_actor_batch(B: int = 8, seed: int = 7) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok = jnp.asarray(
        rng.normal(0, 0.3, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = np.zeros((B, 72), dtype=np.uint32)
    el = np.ones((B,), dtype=np.int32)
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    lcs = np.full((B,), 6, dtype=np.int32)
    for b in range(B):
        for k in range(6):
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = k
    old_lp = np.full((B, 32), -1e30, dtype=np.float32)
    old_lp[:, :6] = np.log(1.0 / 6.0)
    ema_lp = old_lp.copy()
    q_priv = np.zeros((B, 32), dtype=np.float32)
    q_priv[:, :6] = rng.normal(0.0, 0.3, (B, 6)).astype(np.float32)
    b1 = np.zeros((B, 4, 37), dtype=np.uint8)
    for b in range(B):
        for j in range(28):
            for _ in range(3):
                b1[b, int(rng.integers(0, 4)), j] += 1
        for j in range(34, 37):
            b1[b, int(rng.integers(0, 4)), j] += 1
    return {
        "tokens_bf16": tok,
        "events_u32": jnp.asarray(ev),
        "event_lens": jnp.asarray(el),
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lcs),
        "chosen_local": jnp.asarray(rng.integers(0, 6, size=B), dtype=jnp.int32),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(ema_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(rng.normal(0.0, 0.5, size=B).astype(np.float32)),
        "hero_mask": jnp.ones((B,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4)),
        "hlgauss_tgt": jnp.zeros((B,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.asarray(b1),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
    }


class _MockZeroRlPool:
    """Deterministic mock supporting selective termination, fork capture audit, timeout eval, & indep seeds."""

    def __init__(
        self,
        batch: int = 16,
        num_cohorts: int = 3,
        *,
        term_lanes: np.ndarray | None = None,
        timeout_lane0: bool = False,
    ) -> None:
        self.batch_per_cohort = batch
        self.num_cohorts = num_cohorts
        self.M = batch * 16
        self._step = [0] * num_cohorts
        self._term_lanes = (
            term_lanes if term_lanes is not None else np.ones((batch,), dtype=np.bool_)
        )
        self._timeout_lane0 = timeout_lane0
        self.saved_fork_snaps: list[tuple[int, np.ndarray]] = []
        self.eval_seed_calls: list[tuple[int, int, bool, bool]] = []
        self._views = [self._make_view(c) for c in range(num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B, M = self.batch_per_cohort, self.M
        rng = np.random.default_rng(500 + c * 31 + self._step[c])
        lcs = np.full((B,), 4, dtype=np.int32)
        offs = np.arange(B, dtype=np.int32) * 4
        gid = np.full((M,), B, dtype=np.int32)
        desc = np.full((M, 16), -1, dtype=np.int8)
        desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
        aids = np.zeros((M,), dtype=np.uint8)
        aids_bk = np.full((B, 32), -1, dtype=np.int32)
        for b in range(B):
            for k in range(4):
                idx = b * 4 + k
                gid[idx] = b
                desc[idx, 1] = 1
                desc[idx, 3] = k
                desc_bk[b, k, 1] = 1
                desc_bk[b, k, 3] = k
                aids[idx] = k
                aids_bk[b, k] = k
        b1 = np.zeros((B, 4, 37), dtype=np.uint8)
        b1[:, :, 0:8] = 1
        term = np.zeros((B,), dtype=np.uint8)
        if self._step[c] > 0 and (self._step[c] % 2 == 0):
            term[self._term_lanes] = 1
        if self._timeout_lane0:
            term[:4] = 0
        rk4 = np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1))
        if self._timeout_lane0:
            rk4[:4, :] = -1
        tok_pub = rng.integers(0x3C00, 0x3E00, size=(B, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        return {
            "tok_pub_u16": tok_pub,
            "tok_pub_pad128_u16": tok_pub.copy(),
            "priv_extra_u16": rng.integers(0x3C00, 0x3E00, size=(B, 39, 16), dtype=np.uint16),
            "events_u32": np.zeros((B, 72), dtype=np.uint32),
            "event_lens": np.ones((B,), dtype=np.int32),
            "desc_compact": desc,
            "desc_bk": desc_bk,
            "cand_action_id_bk": aids_bk,
            "cand_game_id": gid,
            "cand_action_id": aids,
            "cand_offsets": offs,
            "legal_counts": lcs,
            "b1_cd1_u8": b1,
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": (np.arange(B, dtype=np.int32) + self._step[c]) & 3,
            "prev_actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": term,
            "kyoku_done": term,
            "term_rank4": rk4,
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "scores4": np.full((B, 4), 250, dtype=np.int32),
            "quad_gen": np.ones((B,), dtype=np.int32),
            "round_key": np.zeros((B,), dtype=np.int32),
            "init_dealer": np.zeros((B,), dtype=np.int32),
            "kyotaku": np.zeros((B,), dtype=np.int32),
            "step_call_opp": np.ones((B,), dtype=np.uint8),
            "step_call_chosen": np.zeros((B,), dtype=np.uint8),
            "step_riichi_opp": np.ones((B,), dtype=np.uint8),
            "step_riichi_ch": np.zeros((B,), dtype=np.uint8),
            "step_win_legal": np.zeros((B,), dtype=np.uint8),
            "step_win_chosen": np.zeros((B,), dtype=np.uint8),
            "step_ron": np.zeros((B,), dtype=np.uint8),
            "step_tsumo": np.zeros((B,), dtype=np.uint8),
            "is_terminated": np.zeros((B,), dtype=np.uint8),
        }

    def reset_cohort(self, c: int, encode_priv: bool = True) -> None:
        self._step[c] = 0
        self._views[c] = self._make_view(c)

    def reset_eval_quads(
        self,
        c: int,
        seed: int,
        qoff: int,
        encode_priv: bool = False,
        skip_compact: bool = False,
        swap_seats: bool = False,
        indep_dir_seeds: bool = True,
    ) -> None:
        self.eval_seed_calls.append((seed, qoff, swap_seats, indep_dir_seeds))
        self._step[c] = 0
        self._views[c] = self._make_view(c)

    def step_and_encode(
        self,
        c: int,
        acts: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
        skip_compact: bool = False,
    ) -> int:
        self._step[c] += 1
        self._views[c] = self._make_view(c)
        return self.batch_per_cohort * 4

    def encode_priv_only(self, c: int) -> None:
        pass

    def save_fork_snaps(self, src_c: int, src_idx: np.ndarray, dst_off: int) -> None:
        self.saved_fork_snaps.append((src_c, np.asarray(src_idx, dtype=np.int32).copy()))

    def materialize_crn_forks(
        self, dst_c: int, num_pairs: int, pair_seed: int, encode_priv: bool = True
    ) -> None:
        self._step[dst_c] = 0
        self._views[dst_c] = self._make_view(dst_c)

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views[c]
