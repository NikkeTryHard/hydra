from __future__ import annotations

try:
    from _vr2_tpu_env import (
        _BUILD_W112,
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TABLES_DIR,
        _TPU_PKG_ROOT,
        _TPU_SCRIPTS_DIR,
    )
except ModuleNotFoundError:
    from tests._vr2_tpu_env import (
        _BUILD_W112,
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TABLES_DIR,
        _TPU_PKG_ROOT,
        _TPU_SCRIPTS_DIR,
    )


try:
    from _vr2_tpu_lib import (
        MULTI_UTILITY_PROFILES,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        VR2_AIVAT_CHANNELS,
        VR2_RIDGE_DIM,
        Any,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        Vr2AivatEstimator,
        actor_minibatch_loss,
        compute_vr2_trace_and_gram,
        init_model_params,
        jax,
        jnp,
        json,
        make_initial_train_state,
        np,
        os,
        payoff_vector,
        privq_minibatch_loss,
        reprice_q4_rel_from_rank4,
        reprice_q_rank4_st,
        solve_vr2_ridge_corr,
        sys,
        train_tpu_v72,
    )
except ModuleNotFoundError:
    from tests._vr2_tpu_lib import (
        MULTI_UTILITY_PROFILES,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        VR2_AIVAT_CHANNELS,
        VR2_RIDGE_DIM,
        Any,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        Vr2AivatEstimator,
        actor_minibatch_loss,
        compute_vr2_trace_and_gram,
        init_model_params,
        jax,
        jnp,
        json,
        make_initial_train_state,
        np,
        os,
        payoff_vector,
        privq_minibatch_loss,
        reprice_q4_rel_from_rank4,
        reprice_q_rank4_st,
        solve_vr2_ridge_corr,
        sys,
        train_tpu_v72,
    )


__all__ = [
    "MULTI_UTILITY_PROFILES",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "VR2_AIVAT_CHANNELS",
    "VR2_RIDGE_DIM",
    "_BUILD_W112",
    "_ENV_SETUP_DONE",
    "_REPO_ROOT",
    "_TABLES_DIR",
    "_TPU_PKG_ROOT",
    "_TPU_SCRIPTS_DIR",
    "Any",
    "Hydra3TpuTrainer",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "Vr2AivatEstimator",
    "_SyntheticVr2Pool",
    "_tiny_model_cfg",
    "_try_load_native_mext",
    "actor_minibatch_loss",
    "compute_vr2_trace_and_gram",
    "init_model_params",
    "jax",
    "jnp",
    "json",
    "make_initial_train_state",
    "np",
    "os",
    "payoff_vector",
    "privq_minibatch_loss",
    "reprice_q4_rel_from_rank4",
    "reprice_q_rank4_st",
    "solve_vr2_ridge_corr",
    "sys",
    "train_tpu_v72",
]


def _try_load_native_mext() -> Any | None:
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

        if hasattr(mext.MahCuTpuPool, "enable_aivat_vr2"):
            return mext
    except ImportError:
        return None
    return None


def _tiny_model_cfg(
    *,
    is_priv_qcritic: bool = False,
    enable_qboost_4seat: bool = False,
    depth: int = 2,
    enable_event_gru: bool = True,
) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_test",
        width=64,
        depth=depth,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=is_priv_qcritic,
        enable_event_gru=enable_event_gru,
        enable_attn_res=True,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=enable_qboost_4seat,
    )


class _SyntheticVr2Pool:
    """Faithful CPU fallback pool exposing exact MahCuTpuPool VR-2 & imag-deal views."""

    def __init__(
        self,
        batch_per_cohort: int,
        num_cohorts: int,
        *,
        seed: int = 123,
        fork_per_seat_draw_queues: bool = True,
        enable_aivat_vr2: bool = True,
    ) -> None:
        self.batch_per_cohort = int(batch_per_cohort)
        self.num_cohorts = int(num_cohorts)
        self.fork_per_seat_draw_queues = bool(fork_per_seat_draw_queues)
        self.enable_aivat_vr2 = bool(enable_aivat_vr2)
        self._rng = np.random.default_rng(seed)
        self._step_i = 0
        self._views: list[dict[str, Any]] = []
        self._imag_snaps: list[tuple[int, int, int, int]] = []
        for c in range(self.num_cohorts):
            self._views.append(self._make_views())
            self.reset_cohort(c, True)

    def _make_views(self) -> dict[str, Any]:
        B = self.batch_per_cohort
        M = B * 8
        d: dict[str, Any] = {
            "tok_pub_u16": np.zeros((B, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
            "tok_pub_pad128_u16": np.zeros((B, SEQ_LEN, 128), dtype=np.uint16),
            "priv_extra_u16": np.zeros((B, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
            "events_u32": np.zeros((B, 72), dtype=np.uint32),
            "event_lens": np.ones((B,), dtype=np.int32),
            "desc_compact": np.zeros((M, 16), dtype=np.int8),
            "desc_bk": np.zeros((B, 32, 16), dtype=np.int8),
            "cand_action_id_bk": np.zeros((B, 32), dtype=np.int32),
            "cand_game_id": np.full((M,), B, dtype=np.int32),
            "cand_action_id": np.zeros((M,), dtype=np.int32),
            "cand_offsets": (np.arange(B, dtype=np.int32) * 8),
            "legal_counts": np.full((B,), 4, dtype=np.int32),
            "b1_cd1_u8": np.zeros((B, 4, 37), dtype=np.uint8),
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_done": np.zeros((B,), dtype=np.uint8),
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1)),
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "scores4": np.full((B, 4), 250.0, dtype=np.float32),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }
        if self.enable_aivat_vr2:
            d["aivat_step_delta"] = np.zeros((B, 4, VR2_AIVAT_CHANNELS), dtype=np.float32)
            d["aivat_kyoku_ch20"] = np.zeros((B, 4, VR2_AIVAT_CHANNELS), dtype=np.float32)
        return d

    def _populate_obs(self, c: int) -> None:
        v = self._views[c]
        B = self.batch_per_cohort
        bf16_dt = np.dtype(jnp.bfloat16)
        pub_f = self._rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(bf16_dt)
        priv_f = self._rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(bf16_dt)
        v["tok_pub_u16"][:] = pub_f.view(np.uint16)
        v["tok_pub_pad128_u16"].fill(0)
        v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH] = v["tok_pub_u16"]
        v["priv_extra_u16"][:] = priv_f.view(np.uint16)
        v["desc_bk"].fill(0)
        for k in range(4):
            v["desc_bk"][:, k, 0] = k
            v["desc_bk"][:, k, 1] = 1
            v["cand_action_id_bk"][:, k] = k
        v["legal_counts"].fill(4)
        v["actor_seat"][:] = (np.arange(B, dtype=np.int32) + self._step_i) & 3
        v["b1_cd1_u8"].fill(0)
        v["b1_cd1_u8"][:, :, 0] = 1

    def reset_cohort(self, cohort: int, encode_priv: bool = True) -> None:
        del encode_priv
        self._populate_obs(cohort)

    def views(self, cohort: int) -> dict[str, Any]:
        return self._views[cohort]

    def step_and_encode(
        self,
        cohort: int,
        actions: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
        skip_compact: bool = False,
        stop_at_kyoku: bool = False,
        compute_aivat: bool = True,
    ) -> None:
        del actions, encode_priv, auto_reset, skip_compact, stop_at_kyoku
        self._step_i += 1
        v = self._views[cohort]
        B = self.batch_per_cohort
        self._populate_obs(cohort)
        kd = np.zeros((B,), dtype=np.uint8)
        td = np.zeros((B,), dtype=np.uint8)
        if (self._step_i % 2) == 0:
            kd[0] = 1
        if (self._step_i % 4) == 0:
            td[B - 1] = 1
            kd[B - 1] = 1
        v["kyoku_done"][:] = kd
        v["term_done"][:] = td
        v["ds4_pts"][:] = self._rng.normal(0.0, 5.0, size=(B, 4)).astype(np.float32)
        st = v["step_stats_u32"]
        st.fill(0)
        st[8] = int(np.sum(kd))
        st[9] = int(np.sum(td))
        if self.enable_aivat_vr2 and compute_aivat:
            v["aivat_step_delta"][:] = self._rng.normal(
                0.0, 0.25, size=(B, 4, VR2_AIVAT_CHANNELS)
            ).astype(np.float32)

    def clear_imag_deals(self) -> None:
        self._imag_snaps.clear()

    def capture_imag_deals(self, cohort: int, tick_meta: int = -1) -> int:
        v = self._views[cohort]
        added = 0
        for g in range(self.batch_per_cohort):
            if v["kyoku_done"][g] != 0 and v["term_done"][g] == 0:
                self._imag_snaps.append((cohort, g, int(tick_meta), g & 3))
                added += 1
        return added

    def materialize_captured_imag_deals(
        self,
        imag_deal_m: int = 4,
        seed: int = 1,
        include_real: bool = True,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed & 0xFFFFFFFF)
        n_k = len(self._imag_snaps)
        stride = imag_deal_m + (1 if include_real else 0)
        n_imag = n_k * stride
        bf16_dt = np.dtype(jnp.bfloat16)
        pub_f = rng.normal(0.0, 0.2, size=(n_imag, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(bf16_dt)
        priv_f = rng.normal(0.0, 0.2, size=(n_imag, SEQ_LEN, PRIV_EXTRA_COLS)).astype(bf16_dt)
        tok_pad = np.zeros((n_imag, SEQ_LEN, 128), dtype=np.uint16)
        tok_pad[:, :, :PUBLIC_WIRE_WIDTH] = pub_f.view(np.uint16)
        c_ids = np.zeros((n_imag,), dtype=np.int32)
        t_ids = np.zeros((n_imag,), dtype=np.int32)
        g_ids = np.zeros((n_imag,), dtype=np.int32)
        s_ids = np.zeros((n_imag,), dtype=np.int32)
        d_idx = np.zeros((n_imag,), dtype=np.int32)
        for k, (sc, sg, st_i, dlr) in enumerate(self._imag_snaps):
            for d in range(stride):
                row = k * stride + d
                c_ids[row] = sc
                t_ids[row] = st_i
                g_ids[row] = sg
                s_ids[row] = dlr
                d_idx[row] = d if include_real else (d + 1)
        return {
            "n_imag": n_imag,
            "n_kyoku": n_k,
            "imag_deal_m": imag_deal_m,
            "include_real": include_real,
            "cohort_ids": c_ids,
            "tick_ids": t_ids,
            "game_ids": g_ids,
            "seat_ids": s_ids,
            "draw_idx": d_idx,
            "tok_pub_u16": pub_f.view(np.uint16),
            "tok_pub_pad128_u16": tok_pad,
            "priv_extra_u16": priv_f.view(np.uint16),
            "events_u32": np.zeros((n_imag, 72), dtype=np.uint32),
            "event_lens": np.ones((n_imag,), dtype=np.int32),
        }
