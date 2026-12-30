from __future__ import annotations

try:
    from _qboost4_and_s3_replay_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )
except ModuleNotFoundError:
    from tests._qboost4_and_s3_replay_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )


try:
    from _qboost4_and_s3_replay_lib import (
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V73,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_EXT_COLS_V73,
        WIRE_VERSION_V73,
        Any,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _as_params_dict,
        compute_semimdp_gae,
        importlib,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
        pack_rollout_infer_params,
        payoff_vector,
        rollout_infer_params_to_dict,
        sys,
        time,
    )
except ModuleNotFoundError:
    from tests._qboost4_and_s3_replay_lib import (
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V73,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_EXT_COLS_V73,
        WIRE_VERSION_V73,
        Any,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _as_params_dict,
        compute_semimdp_gae,
        importlib,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
        pack_rollout_infer_params,
        payoff_vector,
        rollout_infer_params_to_dict,
        sys,
        time,
    )


__all__ = [
    "CAND_FEAT_COLS_V73",
    "MAX_EVENTS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "WIRE_VERSION_V73",
    "_ENV_SETUP_DONE",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Hydra3TpuTrainer",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_TinyV73MockPool",
    "_as_params_dict",
    "_f32_to_bf16_u16",
    "_load_script_module",
    "_ref_cuda_gae_4seat",
    "compute_semimdp_gae",
    "importlib",
    "init_model_params",
    "jax",
    "jnp",
    "make_initial_train_state",
    "np",
    "os",
    "pack_rollout_infer_params",
    "payoff_vector",
    "rollout_infer_params_to_dict",
    "sys",
    "time",
]


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


def _ref_cuda_gae_4seat(
    *,
    actor_seat: np.ndarray,
    rewards4: np.ndarray,
    ds4_pts: np.ndarray,
    term_done: np.ndarray,
    kyoku_done: np.ndarray,
    term_rank4_abs: np.ndarray,
    v_exp: np.ndarray,
    q_chosen: np.ndarray,
    boot_rp_abs: np.ndarray,
    u4: np.ndarray,
    v_exp4_rel: np.ndarray,
    q_chosen4_rel: np.ndarray,
    opp_cv_scale: float = 1.0,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lambda_critic: float = 1.0,
    gae_lam_inter: float | None = None,
    use_q_boost: bool = True,
    kyoku_vgrp_rp_abs: np.ndarray | None = None,
    vgrp_blend: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Direct scalar reference loop matching CUDA `v72_gae_4seat_semimdp_kernel` (v72_rl_ops.cu:1157-1183)."""
    T, B = actor_seat.shape
    u4_f = u4.astype(np.float32)
    use_vgrp = (kyoku_vgrp_rp_abs is not None) and (float(vgrp_blend) > 0.0)
    vgrp_b = float(min(max(vgrp_blend, 0.0), 1.0))
    c_inter = (
        float(gae_lam_inter) / max(float(gae_lambda), 1.0e-6)
        if ((not use_vgrp) and (gae_lam_inter is not None))
        else None
    )

    adv_out = np.zeros((T, B), dtype=np.float32)
    ret_out = np.zeros((T, B), dtype=np.float32)
    rk4_out = np.zeros((T, B, 4, 4), dtype=np.float32)
    hlg_out = np.zeros((T, B), dtype=np.float32)
    hlgm_out = np.zeros((T, B), dtype=np.float32)

    for b in range(B):
        gae_a = np.zeros(4, dtype=np.float32)
        gae_c = np.zeros(4, dtype=np.float32)
        opp_ar = np.zeros(4, dtype=np.float32)
        opp_gae = np.zeros(4, dtype=np.float32)
        rp = boot_rp_abs[b].astype(np.float32).copy()
        nv = np.sum(rp * u4_f[None, :], axis=-1).astype(np.float32)
        ar = np.zeros(4, dtype=np.float32)
        kp = np.zeros(4, dtype=np.float32)
        kres = np.zeros(4, dtype=np.bool_)

        for t in range(T - 1, -1, -1):
            is_term = bool(term_done[t, b])
            is_kyoku = is_term or bool(kyoku_done[t, b])
            if is_term:
                gae_a[:] = 0.0
                gae_c[:] = 0.0
                opp_ar[:] = 0.0
                opp_gae[:] = 0.0
                nv[:] = 0.0
                ar[:] = 0.0
                rp[:] = 0.0
                for s_i in range(4):
                    rk = int(np.clip(term_rank4_abs[t, b, s_i], 0, 3))
                    rp[s_i, rk] = 1.0
            if is_kyoku:
                kp[:] = 0.0
                kres[:] = True
            if use_vgrp and bool(kyoku_done[t, b]) and (not is_term):
                assert kyoku_vgrp_rp_abs is not None
                vrp = kyoku_vgrp_rp_abs[t, b].astype(np.float32)
                if float(np.sum(vrp)) > 0.5:
                    vu = np.sum(vrp * u4_f[None, :], axis=-1).astype(np.float32)
                    gae_a = (1.0 - vgrp_b) * gae_a
                    gae_c = (1.0 - vgrp_b) * gae_c
                    opp_ar = (1.0 - vgrp_b) * opp_ar
                    opp_gae = (1.0 - vgrp_b) * opp_gae
                    nv = (1.0 - vgrp_b) * nv + vgrp_b * vu
                    ar = (1.0 - vgrp_b) * ar
                    rp = (1.0 - vgrp_b) * rp + vgrp_b * vrp
            elif (c_inter is not None) and bool(kyoku_done[t, b]) and (not is_term):
                gae_a = np.float32(c_inter) * gae_a
                opp_gae = np.float32(c_inter) * opp_gae

            ar = ar + rewards4[t, b].astype(np.float32)
            kp = kp + ds4_pts[t, b].astype(np.float32)

            s_raw = int(actor_seat[t, b])
            act = s_raw & 3
            vt = float(v_exp[t, b])
            qt = float(q_chosen[t, b])
            opp_tr = float(opp_ar[act]) + (gamma * gae_lambda) * float(opp_gae[act])
            if use_q_boost:
                delta_plus = float(ar[act]) + gamma * float(nv[act]) - qt
                tr_a = delta_plus + (gamma * gae_lambda) * float(gae_a[act])
                tr_c = delta_plus + (gamma * gae_lambda_critic) * float(gae_c[act])
                adv_out[t, b] = np.float32((qt - vt) + tr_a + opp_tr)
                ret_out[t, b] = np.float32(qt + tr_c)
            else:
                delta = float(ar[act]) + gamma * float(nv[act]) - vt
                tr_a = delta + (gamma * gae_lambda) * float(gae_a[act])
                tr_c = delta + (gamma * gae_lambda_critic) * float(gae_c[act])
                adv_out[t, b] = np.float32(tr_a + opp_tr)
                ret_out[t, b] = np.float32(tr_c + vt)

            gae_a[act] = np.float32(tr_a)
            gae_c[act] = np.float32(tr_c)
            opp_gae[act] = np.float32(opp_tr)
            opp_ar[act] = np.float32(0.0)
            ar[act] = np.float32(0.0)
            nv[act] = np.float32(vt)

            if 0 <= s_raw < 4:
                d1 = opp_cv_scale * float(q_chosen4_rel[t, b, 1] - v_exp4_rel[t, b, 1])
                d2 = opp_cv_scale * float(q_chosen4_rel[t, b, 2] - v_exp4_rel[t, b, 2])
                d3 = opp_cv_scale * float(q_chosen4_rel[t, b, 3] - v_exp4_rel[t, b, 3])
                if act == 0:
                    opp_ar[1] -= np.float32(d1)
                    opp_ar[2] -= np.float32(d2)
                    opp_ar[3] -= np.float32(d3)
                elif act == 1:
                    opp_ar[2] -= np.float32(d1)
                    opp_ar[3] -= np.float32(d2)
                    opp_ar[0] -= np.float32(d3)
                elif act == 2:
                    opp_ar[3] -= np.float32(d1)
                    opp_ar[0] -= np.float32(d2)
                    opp_ar[1] -= np.float32(d3)
                else:
                    opp_ar[0] -= np.float32(d1)
                    opp_ar[1] -= np.float32(d2)
                    opp_ar[2] -= np.float32(d3)

            for rel in range(4):
                rk4_out[t, b, rel] = rp[(act + rel) & 3]
            hlg_out[t, b] = kp[act]
            hlgm_out[t, b] = np.float32(1.0 if kres[act] else 0.0)

    return adv_out, ret_out, rk4_out, hlg_out, hlgm_out


class _TinyV73MockPool:
    """Self-contained wire_version=7 CPU mock pool with valid suited descriptors & 96-slot events."""

    def __init__(self, num_cohorts: int, batch: int, seed: int = 2026) -> None:
        self.num_cohorts = int(num_cohorts)
        self.batch = int(batch)
        self._rng = np.random.default_rng(seed)
        self._step_i = 0
        self._views_by_c = [self._make_view(c) for c in range(self.num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B = self.batch
        rng = self._rng
        tok = _f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)))
        priv = _f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)))
        tok_ext = _f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)))
        cand_feat = _f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(B, 32, CAND_FEAT_COLS_V73)))

        ev = np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32)
        el = np.full((B,), 80, dtype=np.int32)
        for b in range(B):
            for t in range(80):
                rel_s = t & 3
                kind = 1 + (t % 7)
                tile37 = int(rng.integers(0, 34))
                meld_lo = int(rng.integers(0, 25)) if (3 <= kind <= 7) else 0
                word = (
                    (rel_s & 3)
                    | ((kind & 0xF) << 2)
                    | ((tile37 & 0x3F) << 6)
                    | ((meld_lo & 0x3F) << 16)
                )
                ev[b, t] = np.uint32(word)

        desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
        aids_bk = np.zeros((B, 32), dtype=np.int32)
        lc = np.full((B,), 4, dtype=np.int32)
        # 4 valid legal actions with suited faces so S_3 permutations actively remap tiles
        for k, (kind_k, face_k) in enumerate(((1, 2), (1, 12), (4, 21), (3, 5))):
            desc_bk[:, k, 0] = np.int8(face_k)
            desc_bk[:, k, 1] = np.int8(kind_k)
            desc_bk[:, k, 2] = np.int8(3 if kind_k == 4 else -1)
            desc_bk[:, k, 3] = np.int8(face_k)
            desc_bk[:, k, 6] = np.int8(1 if kind_k == 3 else 0)
            desc_bk[:, k, 7] = np.int8(face_k + 1 if kind_k == 4 else face_k)
            desc_bk[:, k, 8] = np.int8(face_k + 2 if kind_k == 4 else -1)
            desc_bk[:, k, 9:11] = np.int8(-1)
            aids_bk[:, k] = face_k

        b1 = np.zeros((B, 4, 37), dtype=np.uint8)
        b1[:, :, 0] = 1
        ranks = np.array([[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]], dtype=np.int32)
        term_rk = np.tile(ranks, ((B + 3) // 4, 1))[:B].copy()
        return {
            "tok_pub_u16": tok,
            "tok_pub_pad128_u16": tok,
            "priv_extra_u16": priv,
            "tok_ext_u16": tok_ext,
            "cand_feat_u16": cand_feat,
            "events_u32": ev,
            "event_lens": el,
            "desc_bk": desc_bk,
            "cand_action_id_bk": aids_bk,
            "cand_offsets": (np.arange(B, dtype=np.int32) * 4),
            "cand_action_id": aids_bk[:, :4].reshape(-1),
            "legal_counts": lc,
            "b1_cd1_u8": b1,
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": np.full((B,), c % 4, dtype=np.int32),
            "term_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_open_mask": np.zeros((B,), dtype=np.uint8),
            "kyoku_dama_win_mask": np.zeros((B, 4), dtype=np.uint8),
            "kyoku_open_win_mask": np.zeros((B, 4), dtype=np.uint8),
            "term_rank4": term_rk,
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "step_call_opp": np.zeros((B,), dtype=np.uint8),
            "step_call_chosen": np.zeros((B,), dtype=np.uint8),
            "step_riichi_opp": np.zeros((B,), dtype=np.uint8),
            "step_riichi_ch": np.zeros((B,), dtype=np.uint8),
            "step_win_legal": np.zeros((B,), dtype=np.uint8),
            "step_win_chosen": np.zeros((B,), dtype=np.uint8),
            "step_ron": np.zeros((B,), dtype=np.uint8),
            "step_tsumo": np.zeros((B,), dtype=np.uint8),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views_by_c[c]

    def step_and_encode(self, c: int, actions: np.ndarray, *_args: Any, **_kwargs: Any) -> None:
        del actions
        self._step_i += 1
        v = self._views_by_c[c]
        B = self.batch
        v["actor_seat"][:] = (v["actor_seat"] + 1) & 3
        is_k = (self._step_i % 2) == 0
        is_t = (self._step_i % 4) == 0
        v["kyoku_done"][:] = 1 if is_k else 0
        v["term_done"][:] = 1 if is_t else 0
        v["ds4_pts"].fill(0.0)
        if is_k:
            v["ds4_pts"][:, 0] = 60.0
            v["ds4_pts"][:, 1] = -60.0
            v["step_stats_u32"][:] = np.array(
                [B, 0, B, 0, B, B, B, 0, B, B if is_t else 0], dtype=np.uint32
            )
        else:
            v["step_stats_u32"].fill(0)
