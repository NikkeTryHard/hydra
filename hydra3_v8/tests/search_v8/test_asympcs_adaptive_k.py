from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    asympcs_prune_survivors,
    math,
    np,
    plan_adaptive_k_stages,
)


def test_asympcs_paired_crn_adaptive_k_early_stop_and_safety() -> None:
    """Verify AsympCS Adaptive-K stops easy roots at K=32, runs ties to K_max, and is safe."""
    assert plan_adaptive_k_stages(32, 256) == ((0, 32), (32, 64), (64, 128), (128, 256))
    assert plan_adaptive_k_stages(32, 64) == ((0, 32), (32, 64))
    assert plan_adaptive_k_stages(32, 16) == ((0, 16),)

    # Anytime-valid safety across 200 synthetic paired-CRN normal payoff trials:
    # True leader (index 1) leads by +0.08 with noisy paired diffs sigma=0.25 -> never eliminated!
    rng = np.random.default_rng(202612)
    n_mc = 200
    true_leader_eliminated = 0
    stages_256 = plan_adaptive_k_stages(32, 256)
    lp_4 = np.log(np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64))
    w_256 = np.ones((256,), dtype=np.float64)
    for _ in range(n_mc):
        base = rng.normal(0.0, 1.0, size=256)
        means = np.array([0.00, 0.08, -0.05, -0.15], dtype=np.float64)
        q_mc = base[None, :] + means[:, None] + rng.normal(0.0, 0.25, size=(4, 256))
        surv = np.arange(4, dtype=np.int32)
        for _, w_e in stages_256:
            if surv.size <= 1:
                break
            kl = asympcs_prune_survivors(lp_4[surv], q_mc[surv, :w_e], w_256[:w_e], 0.0, 0.05)
            surv = surv[kl]
        if 1 not in surv.tolist():
            true_leader_eliminated += 1
    assert true_leader_eliminated <= 5  # Strictly within anytime-valid alpha=0.05 envelope

    # End-to-end V8SearchEngine test with adaptive_k=True, k_worlds=128, adaptive_k_min=32:
    # Root 0: clearly separated winner (cand 1 beats 0 by +0.40, low noise) -> stops at K=32!
    # Root 1: tied candidates (equal payoffs) -> continues all the way to K=128!
    rolled_worlds_by_root: dict[int, set[int]] = {0: set(), 1: set()}

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"AK{i}".encode() for i in range(n)], aids

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _AdaptiveMockPool:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [{}, {}]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del sb_w
            k_w = int(w_arr.shape[1])
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_w
            leaf_u = np.zeros((n_lanes,), dtype=np.float32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                rg = (int(copy_idx[rl, 0]) >> 18) & 0xFFF
                ca = int(pair_cand_act_id[p_i])
                wks = src_kw[rl]
                rolled_worlds_by_root[rg].update(int(x) for x in wks.tolist())
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                luck = np.sin(wks.astype(np.float64) * 0.7) * 0.5
                if rg == 0:
                    # Clearly separated: cand 1 beats all others by +0.40 with tiny noise!
                    delta = 0.40 if ca == 1 else (0.0 if ca == 0 else -0.25)
                    leaf_u[sl] = (luck + delta + 0.01 * np.cos(wks + ca)).astype(np.float32)
                else:
                    # Tied root: cand 0 & 1 have identical mean with alternating noise -> K=128!
                    noise = np.where((wks % 2) == 0, 0.12, -0.12) * (1.0 if ca == 1 else -1.0)
                    leaf_u[sl] = (luck + (noise if ca <= 1 else -0.001)).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": leaf_u,
            }
            return 0  # Immediately latched on load!

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    logits = np.full((2, 32), -9.0, dtype=np.float32)
    logits[0, :3] = [1.0, 0.9, 0.8]
    logits[1, :2] = [1.0, 1.0]
    cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=128,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        adaptive_k=True,
        adaptive_alpha=0.05,
        adaptive_k_min=32,
    )
    eng = V8SearchEngine(
        cfg=cfg,
        mext=_MockMext(),
        eval_pool=_MockExtPool(),
        sp=_AdaptiveMockPool(),
        root_actor_fn=lambda *a: {"action_logits": logits},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128, 256, 512),
        wave_cap=512,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
    )
    out = eng.select_cohort_actions(
        0,
        {
            "n_hero": 2,
            "hero_tok_pad128_u16": np.zeros((2, 39, 128), dtype=np.uint16),
            "hero_events_u32": np.zeros((2, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((2,), dtype=np.int32),
            "hero_desc_bk": np.zeros((2, 32, 16), dtype=np.int8),
            "hero_legal_counts": np.array([3, 2], dtype=np.int32),
        },
    )
    assert out[0] == 1  # Root 0 overrode to cand 1
    assert len(rolled_worlds_by_root[0]) == 32  # Stopped early at K=32!
    assert len(rolled_worlds_by_root[1]) == 128  # Tied root continued all the way to K=128!
    td = eng.telemetry.to_dict()
    assert math.isclose(td["mean_k_used"], 80.0, abs_tol=1.0e-12)
    assert td["crn_se"] > 0.0  # Root 0 overrode with paired SE > 0!
