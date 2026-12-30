from __future__ import annotations

try:
    from _eval_queue_tpu_common import (
        Any,
        np,
        struct,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._eval_queue_tpu_common import (
        Any,
        np,
        struct,
    )


class _DeterministicMockSearchMext:
    """Stateless per-root-seed deterministic mock for defensive_mis + physics + rank_cube."""

    def sample_conserved_worlds_b1_b2_batch(
        self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, seed: int = 1, **_kw: Any
    ) -> dict[str, Any]:
        g = len(sb_list)
        worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
        for r, sb in enumerate(sb_list):
            uid = struct.unpack("<Q", sb[:8])[0]
            rng = np.random.default_rng((int(seed) ^ int(uid) ^ (r * 0x9E3779B9)) & ((1 << 64) - 1))
            worlds[r, :, 0, 0] = rng.integers(1, 200, size=(K,), dtype=np.uint8)
        return {
            "worlds_4x37": worlds,
            "world_valid": np.ones((g, K), dtype=np.uint8),
            "log_lik_delta": np.zeros((g, K), dtype=np.float32),
            "raw_riichi_invalid": 0,
        }

    def sample_defensive_mis_worlds_batch(
        self,
        _sp: Any,
        sb_list: list[bytes],
        *_a: Any,
        k_ordinary: int = 32,
        k_marked_ron: int = 16,
        k_marked_hv: int = 16,
        seed: int = 1,
        root_seeds_u64: np.ndarray | None = None,
        **_kw: Any,
    ) -> dict[str, Any]:
        g = len(sb_list)
        k_tot = int(k_ordinary) + int(k_marked_ron) + int(k_marked_hv)
        worlds = np.zeros((g, k_tot, 4, 37), dtype=np.uint8)
        lw_mis = np.zeros((g, k_tot), dtype=np.float64)
        for r in range(g):
            r_seed = int(root_seeds_u64[r]) if root_seeds_u64 is not None else int(seed) + r
            rng = np.random.default_rng(r_seed & ((1 << 64) - 1))
            worlds[r, :, 0, 0] = rng.integers(1, 250, size=(k_tot,), dtype=np.uint8)
            lw_mis[r] = rng.normal(0.0, 0.15, size=(k_tot,))
        return {
            "worlds_4x37": worlds,
            "world_valid": np.ones((g, k_tot), dtype=np.uint8),
            "log_w_mis_f64": lw_mis,
            "log_w_base_f64": np.zeros((g, k_tot), dtype=np.float64),
            "branch_id_u8": np.zeros((g, k_tot), dtype=np.uint8),
            "in_e_u8": np.ones((g, k_tot), dtype=np.uint8),
            "in_v_u8": np.zeros((g, k_tot), dtype=np.uint8),
            "p_e_f64": np.full((g,), 0.5, dtype=np.float64),
            "p_v_f64": np.full((g,), 0.25, dtype=np.float64),
            "target_seat_i32": np.ones((g,), dtype=np.int32),
            "raw_riichi_invalid": 0,
            "dead_end_count": 0,
        }

    def compute_world_physics_batch(
        self,
        _sp: Any,
        sb_list: list[bytes],
        worlds: np.ndarray,
        _wv: np.ndarray,
        _flag: bool = True,
    ) -> np.ndarray:
        del sb_list, _flag
        g, k = int(worlds.shape[0]), int(worlds.shape[1])
        phys = np.zeros((g, k, 3, 4), dtype=np.uint32)
        phys[:, :, 0, 0] = worlds[:, :, 0, 0].astype(np.uint32)
        return phys


class _DeterministicMockSearchPool:
    """Stateless per-(root_uid, world, cand_act, wave_seed) search pool with `leaf_util4`."""

    def __init__(self) -> None:
        self.num_slots = 6
        self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
        self.shared_waves_seen = 0
        self.max_roots_in_wave = 0

    def load_vgrp(self, _path: str) -> None:
        return None

    def load_stage2_wave_ragged(
        self,
        sid: int,
        sb_w: list[bytes],
        w_arr: np.ndarray,
        pair_root_local: np.ndarray,
        pair_cand_act_id: np.ndarray,
        **kw: Any,
    ) -> int:
        k_w = int(w_arr.shape[1])
        n_p = int(pair_cand_act_id.size)
        n_l = n_p * k_w
        wave_seed = int(kw.get("wave_seed", 1))
        src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
        copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
        self.shared_waves_seen += 1
        self.max_roots_in_wave = max(self.max_roots_in_wave, len(sb_w))

        lu = np.zeros((n_l,), dtype=np.float32)
        lu4 = np.zeros((n_l, 4), dtype=np.float32)
        rseats = np.zeros((n_l,), dtype=np.int32)
        for p_i in range(n_p):
            rl = int(pair_root_local[p_i])
            act_id = int(pair_cand_act_id[p_i]) - 10
            uid = int(struct.unpack("<Q", sb_w[rl][:8])[0])
            seat_r = (uid >> 20) & 3
            for j in range(k_w):
                lane = p_i * k_w + j
                kw_g = int(src_kw[rl, j])
                c_id = int(copy_idx[rl, j])
                w_sig = int(w_arr[rl, j, 0, 0])
                h = (
                    (wave_seed ^ (uid * 2654435761) ^ (c_id * 17) ^ (kw_g * 31) ^ w_sig) & 0xFFFF
                ) / 65535.0
                # Make cand 1 slightly beat cand 0 on Hero EV, while leaking strongly to Opp 1
                # so Mode B `tau` / `mp_pikl_leak_weight` / `margin_gate_tau_m` genuinely diverge!
                hero_bonus = 0.08 if act_id == 1 else (0.04 if act_id == 2 else 0.0)
                opp1_leak = 0.35 if act_id == 1 else (0.05 if act_id == 2 else 0.0)
                val_h = float(hero_bonus + 0.05 * (h - 0.5))
                lu[lane] = np.float32(val_h)
                lu4[lane, 0] = np.float32(val_h)
                lu4[lane, 1] = np.float32(opp1_leak + 0.02 * h)
                lu4[lane, 2] = np.float32(-0.5 * opp1_leak)
                lu4[lane, 3] = np.float32(-0.5 * opp1_leak - val_h)
                rseats[lane] = int(seat_r)
        self.slots[sid] = {
            "active": np.ones((n_l,), dtype=np.uint8),
            "latched": np.zeros((n_l,), dtype=np.uint8),
            "leaf_util": lu,
            "leaf_util4": lu4,
            "root_seat": rseats,
            "ply": 0,
        }
        return n_l

    def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
        del sid
        return np.zeros((int(bucket) * 2,), dtype=np.uint32)

    def pack_slot_flat_pub_indexed_u32(
        self, sid: int, _lane_ids: np.ndarray, bucket: int
    ) -> np.ndarray:
        del sid
        return np.zeros((int(bucket) * 2,), dtype=np.uint32)

    def step_wave(self, sid: int, _acts: np.ndarray, **_kw: Any) -> int:
        st = self.slots[sid]
        st["ply"] += 1
        st["active"][:] = 0
        st["latched"][:] = 1
        return 0

    def get_slot_views(self, sid: int) -> dict[str, Any]:
        return self.slots[sid]


def _assert_job_summaries_bit_exact(
    queued: dict[str, Any], standalone: dict[str, Any], label: str
) -> None:
    for key in (
        "games_completed",
        "quads_completed",
        "decision_turns",
        "forced_turns",
        "hard_turns",
        "search_overrides",
        "latched_lanes",
        "total_lanes",
        "open_leaf_vgrp_evals",
        "mp_pikl_roots",
        "mp_pikl_stoch_flips",
        "margin_gate_roots",
        "margin_gate_blocks",
        "ggse_roots",
        "mis_roots",
        "cube_ess_roots",
    ):
        assert queued.get(key) == standalone.get(key), (
            f"{label}: mismatch on {key}: queued={queued.get(key)!r} != standalone={standalone.get(key)!r}"
        )
    for key in (
        "arena_pl120",
        "arena_pl_raw",
        "mean_score",
        "ess_ratio",
        "jensen_gap",
        "crn_se",
    ):
        np.testing.assert_allclose(
            float(queued[key]),
            float(standalone[key]),
            atol=1.0e-12,
            err_msg=f"{label}: float mismatch on {key}",
        )
    for list_k in (
        "rank_rates",
        "quad_pl120_net",
        "quad_raw_pl120_net",
        "quad_pl120_1v3",
        "quad_pl120_3v1_opp",
    ):
        if list_k in standalone:
            np.testing.assert_allclose(
                queued[list_k], standalone[list_k], atol=1.0e-12, err_msg=f"{label}: {list_k}"
            )
    assert queued["combat"] == standalone["combat"], f"{label}: combat mismatch"
    assert queued.get("combat_3v1") == standalone.get("combat_3v1"), f"{label}: combat_3v1 mismatch"
