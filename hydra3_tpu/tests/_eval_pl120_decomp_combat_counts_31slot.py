from __future__ import annotations

from ._eval_pl120_decomp_uniform_vertices_and_summary import _get_eval_ext_mod
from ._h3_pl120_common import np


def test_eval_combat_counts_31_slot_avoid4_buckets_and_add() -> None:
    """Exact 31-slot Avoid4 5-bucket counts, sums, and rate identities."""
    mod = _get_eval_ext_mod()
    raw_1v3 = np.array(
        [
            800,
            180,
            60,
            100,
            150,
            240,
            25,
            1080000,
            520000,
            20,
            5,
            40,
            4,
            50,
            18,
            # 15..20: Bucket 1
            60,
            21,
            400,
            44,
            80,
            12,
            # 21..24: Bucket 3
            130,
            39,
            25,
            10,
            # 25..28: Bucket 4
            200,
            64,
            50,
            15,
            # 29..30: Bucket 5
            45,
            18,
        ],
        dtype=np.int64,
    )
    raw_3v1 = np.array(
        [
            1200,
            270,
            90,
            150,
            210,
            360,
            35,
            1620000,
            780000,
            30,
            7,
            60,
            9,
            75,
            27,
            # 15..20: Bucket 1
            90,
            29,
            600,
            56,
            120,
            18,
            # 21..24: Bucket 3
            200,
            60,
            35,
            14,
            # 25..28: Bucket 4
            300,
            96,
            70,
            21,
            # 29..30: Bucket 5
            65,
            22,
        ],
        dtype=np.int64,
    )
    assert raw_1v3.shape == (31,) and raw_3v1.shape == (31,)

    c1 = mod.EvalCombatCounts.from_array(raw_1v3)
    c3 = mod.EvalCombatCounts.from_array(raw_3v1)
    call = c1 + c3
    assert call == mod.EvalCombatCounts.from_array(raw_1v3 + raw_3v1)

    d1 = mod.combat_counts_to_dict(c1)
    ab1 = d1["avoid4_buckets"]

    # Bucket 1: entry into 4th from 2nd/3rd.
    b1 = ab1["b1_entry_4th"]
    assert b1["s1_2nd_count"] == 40 and b1["s1_2nd_to_4th_count"] == 4
    assert b1["s1_3rd_count"] == 60 and b1["s1_3rd_to_4th_count"] == 21
    assert b1["s1_2nd3rd_count"] == 100 and b1["s1_2nd3rd_to_4th_count"] == 25
    assert abs(b1["s1_2nd_to_4th_rate"] - 0.10) < 1.0e-12
    assert abs(b1["s1_3rd_to_4th_rate"] - 0.35) < 1.0e-12
    assert abs(b1["s1_2nd3rd_to_4th_rate"] - 0.25) < 1.0e-12
    assert abs(b1["kyoku_2nd3rd_to_4th_rate"] - 44.0 / 400.0) < 1.0e-12
    assert abs(b1["s4_2nd3rd_to_4th_rate"] - 12.0 / 80.0) < 1.0e-12

    # Bucket 2: Oorasu escape from 4th.
    b2 = ab1["b2_oorasu_escape"]
    assert b2["s4_4th_count"] == 50 and b2["s4_4th_escape_count"] == 18
    assert abs(b2["s4_4th_escape_rate"] - 0.36) < 1.0e-12
    assert abs(b2["cert_bottom_win_share"] - 0.25) < 1.0e-12

    # Bucket 3: wins failing to improve placement.
    b3 = ab1["b3_wins_no_rank_gain"]
    assert b3["non1st_wins"] == 130 and b3["win_no_rank_improve"] == 39
    assert abs(b3["win_no_rank_improve_rate"] - 0.30) < 1.0e-12
    assert b3["oorasu_non1st_wins"] == 25 and b3["oorasu_win_no_rank_improve"] == 10
    assert abs(b3["oorasu_win_no_rank_improve_rate"] - 0.40) < 1.0e-12

    # Bucket 4: dealer continuation & extension.
    b4 = ab1["b4_dealer_extension"]
    assert b4["dealer_kyokus"] == 200 and b4["dealer_ext"] == 64
    assert abs(b4["dealer_ext_rate"] - 0.32) < 1.0e-12
    assert b4["dealer_4th_kyokus"] == 50 and b4["dealer_4th_ext"] == 15
    assert abs(b4["dealer_4th_ext_rate"] - 0.30) < 1.0e-12

    # Bucket 5: rank-changing vs non-rank-changing direct deal-ins.
    b5 = ab1["b5_dealin_rank_impact"]
    assert b5["dealins"] == 100
    assert b5["dealin_rank_drop"] == 45 and b5["dealin_non_rank_drop"] == 55
    assert b5["dealin_drop_to_4th"] == 18
    assert abs(b5["dealin_rank_drop_share"] - 0.45) < 1.0e-12
    assert abs(b5["dealin_non_rank_drop_share"] - 0.55) < 1.0e-12
    assert abs((b5["dealin_rank_drop_share"] + b5["dealin_non_rank_drop_share"]) - 1.0) < 1.0e-12
    assert abs(b5["dealin_drop_to_4th_share"] - 0.18) < 1.0e-12
    assert abs(b5["dealin_rank_drop_per_kyoku"] - d1["dealin_rate"] * 0.45) < 1.0e-12
    assert abs(b5["dealin_drop_to_4th_per_kyoku"] - 18.0 / 800.0) < 1.0e-12

    # Verify summed `combat_all` preserves exact additive counts across all 5 buckets.
    dall = mod.combat_counts_to_dict(call)
    ab_all = dall["avoid4_buckets"]
    assert ab_all["b1_entry_4th"]["s1_2nd3rd_count"] == 250
    assert ab_all["b1_entry_4th"]["s1_2nd3rd_to_4th_count"] == 63
    assert ab_all["b1_entry_4th"]["kyoku_2nd3rd_to_4th_count"] == 100
    assert ab_all["b1_entry_4th"]["s4_2nd3rd_to_4th_count"] == 30
    assert ab_all["b3_wins_no_rank_gain"]["win_no_rank_improve"] == 99
    assert ab_all["b4_dealer_extension"]["dealer_ext"] == 160
    assert ab_all["b4_dealer_extension"]["dealer_4th_ext"] == 36
    assert ab_all["b5_dealin_rank_impact"]["dealin_rank_drop"] == 110
    assert ab_all["b5_dealin_rank_impact"]["dealin_non_rank_drop"] == 140
    assert ab_all["b5_dealin_rank_impact"]["dealin_drop_to_4th"] == 40
