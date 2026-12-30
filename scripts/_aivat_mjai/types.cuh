// Exact, Provably Unbiased Tier-0 + Tier-1 GPU AIVAT Scorer for Unmasked MJAI .json.gz Logs.
//
// Mathematical guarantees (Factorization A, unified exchangeable unseen pool U):
//   - Every control variate C_j satisfies E[C_j | G^-_{t,h}] == 0 identically:
//       * Tier 0A: Exact analytical hypergeometric Ura-Dora AIVAT (DP for single-winner,
//                  64-sample without-replacement MC for rare double/triple ron) via frozen
//                  V71GrpMarkovTable (grp_v71.bin) + exact Tenhou game-end rules.
//       * Tier 0B: Exact 20-channel pre-reveal Luck Ledger (tsumo, shanten improvement,
//                  riichi forced deal-in, drawn danger/chance, kan-dora flips) + exact
//                  kyoku-start seat-exchangeable deal contrast.
//       * Tier 1A: Frozen GPU PrivQCritic (privq14m) kyoku-start deal AIVAT (K=16 Philox
//                  uniform phantom deals, 4-seat zero-sum centered, Factorization A).
//       * Tier 1B: Frozen GPU PrivQCritic (privq14m) pre-draw-gated stratified tenpai/riichi
//                  draw AIVAT (exact critical stratum + K_B=2 Philox brick draws, 37-tile
//                  pool with red-5s, 4-seat zero-sum centered, Factorization A).
//   - Factorization A zero-leakage: PrivQCritic NEVER sees real deck or ura_dora_indicators;
//     cols 102/103 are strictly 0.0 and wall_bag/wall_red5/opp_wait_live are computed strictly
//     from the unified pre-reveal unseen pool U scaled by (wall_rem / N_unseen).

#ifndef HYDRA3_AIVAT_MJAI_TYPES_CUH
#define HYDRA3_AIVAT_MJAI_TYPES_CUH

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <omp.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "hydra3/v71/rl.hpp"
#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/round.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::aivat {

using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U16 = std::uint16_t;
using U8 = std::uint8_t;
using Sz = std::size_t;

constexpr std::array<double, 4> kW7d = {90.0, 45.0, 0.0, -135.0};
constexpr std::array<double, 4> kW9d = {90.0, 45.0, 0.0, -165.0};
constexpr std::array<double, 4> kWMr = {1.0, 2.0, 3.0, 4.0};
constexpr std::array<double, 4> kWPl = {0.75, 5.0 / 12.0, -1.0 / 12.0, -13.0 / 12.0};

constexpr double kMean7d = 0.0;
constexpr double kMean9d = -7.5;
constexpr double kMeanMr = 2.5;
constexpr double kMeanPl = 0.0;

inline void ck_cuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

inline U64 splitmix64(U64& state) noexcept {
    U64 z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

inline int parse_mjai_tile(std::string_view s) noexcept {
    if (s.empty() || s == "?") {
        return -1;
    }
    if (s == "5mr")
        return 34;
    if (s == "5pr")
        return 35;
    if (s == "5sr")
        return 36;
    if (s.size() == 1U) {
        switch (s[0]) {
            case 'E':
                return 27;
            case 'S':
                return 28;
            case 'W':
                return 29;
            case 'N':
                return 30;
            case 'P':
                return 31;
            case 'F':
                return 32;
            case 'C':
                return 33;
            default:
                return -1;
        }
    }
    if (s.size() == 2U && s[0] >= '1' && s[0] <= '9') {
        const int r = s[0] - '1';
        if (s[1] == 'm')
            return r;
        if (s[1] == 'p')
            return 9 + r;
        if (s[1] == 's')
            return 18 + r;
    }
    return -1;
}

inline int tile_to_face(int t37) noexcept {
    return mahcu::to_tile_type(t37);
}

inline int dora_next_face(int f34) noexcept {
    if (f34 < 0 || f34 >= 34)
        return 0;
    if (f34 < 27) {
        const int suit = f34 / 9;
        const int rank = f34 % 9;
        return suit * 9 + ((rank + 1) % 9);
    }
    if (f34 < 31) {
        return 27 + ((f34 - 27 + 1) % 4);
    }
    return 31 + ((f34 - 31 + 1) % 3);
}

inline int ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

// Exact 4-metric expected utility vector {pt_7d, pt_9d, mean_rank, arena_pl_raw} from rank probs.
struct Util4 {
    double u7d = 0.0;
    double u9d = 0.0;
    double umr = 0.0;
    double upl = 0.0;

    Util4& operator+=(const Util4& o) noexcept {
        u7d += o.u7d;
        u9d += o.u9d;
        umr += o.umr;
        upl += o.upl;
        return *this;
    }

    Util4& operator-=(const Util4& o) noexcept {
        u7d -= o.u7d;
        u9d -= o.u9d;
        umr -= o.umr;
        upl -= o.upl;
        return *this;
    }

    Util4 operator-(const Util4& o) const noexcept {
        return {u7d - o.u7d, u9d - o.u9d, umr - o.umr, upl - o.upl};
    }

    Util4 operator*(double s) const noexcept {
        return {u7d * s, u9d * s, umr * s, upl * s};
    }
};

struct StyleCounts {
    long long rounds = 0;
    long long wins = 0;
    long long deal_ins = 0;
    long long riichi = 0;
    long long calls = 0;
    long long dama_wins = 0;
    long long open_wins = 0;
    long long exhaustive_draws = 0;
    long long tenpai_at_draw = 0;
    long long kyuushu_avail = 0;
    long long kyuushu_taken = 0;
    long long mangan_plus = 0;
    long long post_riichi_wins = 0;
    long long post_riichi_dealins = 0;
    long long post_riichi_score_delta = 0;
    long long post_call_wins = 0;
    long long post_call_dealins = 0;
    long long win_pts_sum = 0;
    long long open_win_pts_sum = 0;
    long long dama_win_pts_sum = 0;
    long long dealin_pts_sum = 0;
    long long busted_games = 0;
    long long total_games = 0;

    void merge(const StyleCounts& o) noexcept {
        rounds += o.rounds;
        wins += o.wins;
        deal_ins += o.deal_ins;
        riichi += o.riichi;
        calls += o.calls;
        dama_wins += o.dama_wins;
        open_wins += o.open_wins;
        exhaustive_draws += o.exhaustive_draws;
        tenpai_at_draw += o.tenpai_at_draw;
        kyuushu_avail += o.kyuushu_avail;
        kyuushu_taken += o.kyuushu_taken;
        mangan_plus += o.mangan_plus;
        post_riichi_wins += o.post_riichi_wins;
        post_riichi_dealins += o.post_riichi_dealins;
        post_riichi_score_delta += o.post_riichi_score_delta;
        post_call_wins += o.post_call_wins;
        post_call_dealins += o.post_call_dealins;
        win_pts_sum += o.win_pts_sum;
        open_win_pts_sum += o.open_win_pts_sum;
        dama_win_pts_sum += o.dama_win_pts_sum;
        dealin_pts_sum += o.dealin_pts_sum;
        busted_games += o.busted_games;
        total_games += o.total_games;
    }
};

struct GameRecord {
    int seed = 0;
    int split = 0;  // 0=a, 1=b, 2=c, 3=d == challenger seat == hero seat
    int final_rank = 0;
    int final_score = 25000;
    int kyokus = 0;
    int ura_events = 0;
    int ura_exact_matches = 0;
    int privq_deal_events = 0;
    int privq_draw_events = 0;

    // Tier 0A: Exact Ura-Dora AIVAT (E[V] - V(obs))
    Util4 c_ura{};

    // Tier 0B: 20 Exact Analytical Luck Ledger + Seat-Exchangeable Deal Channels (E[f] - f(obs))
    double l_own_tsumo_7d = 0.0;
    double l_opp_tsumo_7d = 0.0;
    double l_own_tsumo_mr = 0.0;
    double l_opp_tsumo_mr = 0.0;
    double l_own_imp1 = 0.0;
    double l_own_imp2 = 0.0;
    double l_own_imp3 = 0.0;
    double l_opp_imp1 = 0.0;
    double l_opp_imp2 = 0.0;
    double l_own_forced_di_7d = 0.0;
    double l_opp_forced_to_self_7d = 0.0;
    double l_opp_forced_to_other_7d = 0.0;
    double l_own_drawn_danger = 0.0;
    double l_opp_drawn_chance = 0.0;
    double l_dora_self = 0.0;
    double l_dora_opp = 0.0;
    double l_deal_sh_diff = 0.0;
    double l_deal_dora_diff = 0.0;
    double l_deal_sh_grp = 0.0;
    double l_deal_dora_grp = 0.0;

    // Tier 1A: Frozen GPU PrivQCritic Kyoku-Start Deal AIVAT (4-seat zero-sum centered)
    Util4 c_privq_deal{};
    // Tier 1B: Frozen GPU PrivQCritic Stratified Tenpai/Riichi Draw AIVAT (4-seat zero-sum centered)
    Util4 c_privq_draw{};

    StyleCounts chal_style{};
    StyleCounts champ_style{};
};

// Queued neural evaluation task for chunked GPU PrivQCritic evaluation
struct PrivQJobItem {
    int game_idx = 0;  // index into current chunk
    int kind = 0;  // 0 = deal, 1 = draw
    int hero_rel = 0;  // (hero_seat - actor) & 3
    double weight = 0.0;  // +p_h for expected terms, -1.0 for observed realization!
    std::array<U16, mahcu::kPrivTokenFloatsV72> tok{};
    std::array<U32, mahcu::kMaxEventsV72> evs{};
    int ev_len = 0;
};

struct LogFileInfo {
    std::string path;
    int seed = 0;
    int split = 0;
};

// Pending simultaneous hora events at kyoku end (for exact single & multi-ron Ura AIVAT)
struct HoraEvent {
    int actor = -1;
    int target = -1;
    std::array<int, 4> deltas{};
    std::vector<int> ura_markers;
    int win_tile = -1;
    bool is_chankan = false;
    bool is_rinshan = false;
    bool is_haitei = false;
    bool is_houtei = false;
    bool is_tenhou = false;
    bool is_chiihou = false;
};

struct GameCtx {
    const mahcu::Tables& tables;
    const hydra3::v71::V71GrpMarkovTable& grp;
    bool collect_privq;
    int k_deal;
    int k_brick;
    int chunk_game_idx;
    GameRecord& rec;
    std::vector<PrivQJobItem>& jobs;

    std::string log_path;
    int hero = 0;
    U64 rng = 0;
    mahcu::State st{};
    int unseen37[37] = {};
    int n_unseen = 0;
    int wall_rem = 70;
    int grand_kyoku = 0;
    int oya = 0;
    int honba = 0;
    int kyotaku = 0;
    std::array<int, 4> cur_scores = {25000, 25000, 25000, 25000};
    std::array<int, 4> start_scores = {25000, 25000, 25000, 25000};
    bool in_kyoku = false;
    bool pure_first_turn[4] = {true, true, true, true};
    bool any_call_this_kyoku = false;
    bool after_kan_draw = false;
    bool prev_was_kakan = false;
    int last_discard_tile = -1;
    bool pending_riichi[4] = {};
    bool called_in_kyoku[4] = {};
    bool riichi_in_kyoku[4] = {};
    bool discarded_face[4][34] = {};
    bool temp_furiten[4] = {};
    bool riichi_furiten[4] = {};
    int turn_count = 0;
    std::array<U32, mahcu::kMaxEventsV72> ev_buf{};
    int ev_len = 0;
    int n_dora_ind = 0;
    std::vector<HoraEvent> pending_horas;
    bool kyoku_had_ryukyoku = false;
    std::array<int, 4> ryukyoku_deltas{};
    double kyoku_grp_lev = 1.0;
    Util4 kyoku_base_u{};

    GameCtx(
        const LogFileInfo& info,
        int chunk_idx,
        const mahcu::Tables& tbl,
        const hydra3::v71::V71GrpMarkovTable& grp_table,
        bool collect,
        int kd,
        int kb,
        U64 rng_seed_base,
        GameRecord& out_rec,
        std::vector<PrivQJobItem>& out_jobs
    );

    void run();
    void push_ev(int abs_seat, U32 kind, int t37, int meld_lo);
    void encode_ev_for_actor(int actor, std::array<U32, mahcu::kMaxEventsV72>& out_ev);
    void add_hand(int p, int t37);
    void sub_hand(int p, int t37);
    void get_omote_dora34(mahcu::i8 out_dora[34]);
    void update_can_win_all();
    double compute_grp_leverage();
    bool eval_hand_no_ura(
        int p,
        int win_tile37,
        bool is_tsumo,
        bool is_riichi,
        bool is_dbl_riichi,
        bool is_ippatsu,
        bool is_rinshan,
        bool is_chankan,
        bool is_haitei,
        bool is_houtei,
        bool is_tenhou,
        bool is_chiihou,
        int& out_han,
        int& out_fu,
        bool& out_ym
    );
    void flush_kyoku();
    void on_start_kyoku(const std::string& ln);
    void on_tsumo(const std::string& ln);
    void on_reach(const std::string& ln);
    void on_dahai(const std::string& ln);
    void on_reach_accepted(const std::string& ln);
    void on_call(std::string_view typ, const std::string& ln);
    void on_ankan(const std::string& ln);
    void on_kakan(const std::string& ln);
    void on_dora(const std::string& ln);
    void on_hora(const std::string& ln);
    void on_ryukyoku(const std::string& ln);
    void on_end_kyoku();
    void on_end_game();
};

void process_single_game(
    const LogFileInfo& info,
    int chunk_game_idx,
    const mahcu::Tables& tables,
    const hydra3::v71::V71GrpMarkovTable& grp,
    bool collect_privq,
    int k_deal,
    int k_brick,
    U64 rng_seed_base,
    GameRecord& rec,
    std::vector<PrivQJobItem>& jobs
);

void evaluate_privq_jobs_gpu(
    const hydra3::v72::V72ModelParams& privq,
    hydra3::v72::V72ModelWorkspace& ws,
    int max_batch,
    const std::vector<PrivQJobItem>& jobs,
    std::vector<GameRecord>& recs,
    cudaStream_t stream
);

void run_self_test();

void write_style_json(
    const std::string& path,
    const StyleCounts& ch,
    const StyleCounts& cp,
    const std::string& dir
);

}  // namespace hydra3::aivat

#endif
