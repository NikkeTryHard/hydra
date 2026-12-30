from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    build_arg_parser,
    np,
)


def test_wave143c_mp_pikl_deterministic_mode_vs_sampled() -> None:
    """Verify --mp-pikl-deterministic picks exact argmax_a log p(a) with zero RNG dependence."""
    parser = build_arg_parser()
    cfg_def = V8SearchConfig(
        **vars(parser.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st"]))
    )
    assert cfg_def.mp_pikl_deterministic is False
    cfg_det = V8SearchConfig(
        **vars(
            parser.parse_args(
                [
                    "--cand-ckpt",
                    "a.st",
                    "--opp-ckpt",
                    "b.st",
                    "--mp-pikl-tau",
                    "0.08",
                    "--mp-pikl-leak-weight",
                    "0.25",
                    "--mp-pikl-deterministic",
                ]
            )
        )
    )
    cfg_det.validate()
    assert cfg_det.mp_pikl_deterministic is True

    n_roots = 16
    k_w = 8
    logits = np.full((n_roots, 32), -9.0, dtype=np.float32)
    # Close top-3 logits so stochastic MP-piKL has substantial probability on multiple candidates.
    logits[:, :3] = np.array([1.05, 1.00, 0.96], dtype=np.float32)
    prep = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.arange(n_roots, dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 3, dtype=np.int32),
    }

    class _DetExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"D{i:02d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _DetMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _DetPool:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [
                {
                    "leaf_util": np.zeros((1,), dtype=np.float32),
                    "leaf_util4": np.zeros((1, 4), dtype=np.float32),
                },
                {},
            ]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            _prl: np.ndarray,
            pca: np.ndarray,
            **_kw: Any,
        ) -> int:
            k_st = int(w_arr.shape[1])
            n_l = int(pca.size) * k_st
            cands = np.repeat(pca, k_st)
            # Candidate 1 has slightly better hero EV (+0.03) and zero opp leakage; candidate 2
            # has slightly higher hero EV (+0.04) but heavy opp leakage (+0.20) so leakage penalty
            # makes candidate 1 the exact deterministic argmax mode while pi_final stays soft!
            lu = np.where(cands == 1, 0.03, np.where(cands == 2, 0.04, 0.0)).astype(np.float32)
            lu4 = np.zeros((n_l, 4), dtype=np.float32)
            lu4[:, 0] = lu
            lu4[cands == 2, 1] = 0.20
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": lu,
                "leaf_util4": lu4,
                "root_seat": np.zeros((n_l,), dtype=np.int32),
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _run_seed(seed_v: int, *, det: bool) -> tuple[np.ndarray, dict[str, Any]]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            seed=seed_v,
            k_worlds=k_w,
            shortlist_m=3,
            tau=0.025,
            margin_thr=2.0,
            mp_pikl_tau=0.08,
            mp_pikl_leak_weight=0.25,
            mp_pikl_deterministic=det,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_DetMext(),
            eval_pool=_DetExtPool(),
            sp=_DetPool(),
            root_actor_fn=lambda *_a: {
                "action_logits": logits,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({32: lambda *_a: np.zeros((32,), dtype=np.int32)},),
            pub_splits={32: (32, 64)},
            rollout_buckets=(32,),
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )
        return eng.select_cohort_actions(0, prep), eng.telemetry.to_dict()

    # Deterministic mode MUST pick exact argmax_a log p(a) (= candidate 1) identically across seeds!
    det_acts = []
    for sd in (101, 202, 303, 404, 505):
        a_d, td_d = _run_seed(sd, det=True)
        det_acts.append(a_d.tolist())
        assert a_d.tolist() == [1] * n_roots
        assert td_d["mp_pikl_stoch_flips"] == 0
    assert len({tuple(x) for x in det_acts}) == 1

    # Stochastic default mode preserves sampling variance across seeds!
    stoch_acts = []
    total_flips = 0
    for sd in (101, 202, 303, 404, 505):
        a_s, td_s = _run_seed(sd, det=False)
        stoch_acts.append(a_s.tolist())
        total_flips += int(td_s["mp_pikl_stoch_flips"])
    assert total_flips > 0
    assert len({tuple(x) for x in stoch_acts}) >= 2
