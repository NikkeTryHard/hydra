#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/v72/agari_order_certified.hpp"
#include "hydra3/v72/v72_ponder.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/rules.hpp"
#include "mahcu/shanten.hpp"

namespace hydra3::v72 {
namespace {

using U64 = std::uint64_t;
using Sz = std::size_t;

void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

inline void hash_mix(U64& h, U64 v) noexcept {
    h ^= v + static_cast<U64>(0x9E3779B97F4A7C15ULL) + (h << 6U) + (h >> 2U);
    h = (h ^ (h >> 30U)) * static_cast<U64>(0xBF58476D1CE4E5B9ULL);
    h ^= (h >> 27U);
}

mahcu::State make_speculative_draw_state(
    const mahcu::State& base,
    int hero,
    int tile37,
    const mahcu::Tables& tables,
    const mahcu::RuleConfig& rules
) noexcept {
    mahcu::State st = base;
    st.current_player = static_cast<mahcu::i8>(hero);
    const int live_left =
        static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1;
    if (live_left <= 0) {
        return st;
    }
    mahcu::i8 hand37[mahcu::kTileTypesWithRed];
    mahcu::copy_hand37(st.players.hand_with_red[hero], hand37);
    mahcu::hand_add37(hand37, tile37);

    // Recompute hero's 13-tile wait mask & river furiten BEFORE draw for exact Tsumo/Furiten.
    bool can_win[mahcu::kTileTypes]{};
    mahcu::hand_can_win_all(tables, st.players.hand_with_red[hero], can_win);
    for (int f = 0; f < mahcu::kTileTypes; ++f) {
        st.players.can_win[hero][f] = can_win[f];
    }
    bool furiten_by_river = false;
    for (int slot = 0; slot < mahcu::kMaxRiverTiles; ++slot) {
        const int rt = mahcu::river_tile(st.players.river[hero][slot]);
        if (rt >= 0 && can_win[mahcu::to_tile_type(rt)]) {
            furiten_by_river = true;
            break;
        }
    }
    st.players.furiten_by_discard[hero] = furiten_by_river;

    st.round.can_after_kan = false;
    st.round.kan_declared = false;
    st.round.can_robbing_kan = false;
    st.round.is_haitei = (live_left == 1);
    const int draw_face = mahcu::to_tile_type(tile37);
    st.players.has_yaku[hero][mahcu::kWinNextDraw] = false;
    st.players.fan[hero][mahcu::kWinNextDraw] = 0;
    st.players.fu[hero][mahcu::kWinNextDraw] = 0;
    if (!st.players.riichi[hero] && can_win[draw_face]) {
        // Compute open-hand Tsumo yaku strictly from public dora indicators (zero ura leakage).
        mahcu::i8 dora_pub[mahcu::kTileTypes]{};
        for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
            const int ind = st.round.dora_indicators[d];
            if (ind >= 0) {
                dora_pub[mahcu::dora_of_indicator(mahcu::to_tile_type(ind))] += 1;
            }
        }
        const auto yv = mahcu::judge_hand(tables, st, rules, hero, false, tile37, dora_pub);
        st.players.has_yaku[hero][mahcu::kWinNextDraw] = yv.has_yaku;
        st.players.fan[hero][mahcu::kWinNextDraw] = yv.fan;
        st.players.fu[hero][mahcu::kWinNextDraw] = yv.fu;
    }
    mahcu::u8 mask[mahcu::kMaxActions]{};
    if (st.players.riichi[hero]) {
        mahcu::mask_after_draw_in_riichi(tables, st, hand37, hero, tile37, mask);
    } else {
        mahcu::mask_after_draw(tables, st, hand37, hero, tile37, rules, -1, mask);
    }
    mahcu::clear_furiten_by_pass(st, hero);
    mahcu::promote_next_draw_yaku(st, hero);
    st.round.target = -1;
    st.round.next_deck_ix = st.round.next_deck_ix - 1;
    st.round.last_draw = static_cast<mahcu::i8>(tile37);
    st.round.draw_next = false;
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        st.players.legal_action_mask[hero][a] = mask[a];
        st.legal_action_mask[a] = mask[a];
    }
    mahcu::set_player_hand(st.players, hero, hand37);
    return st;
}

mahcu::State make_speculative_call_state(
    const mahcu::State& base,
    int hero,
    int opp_seat,
    int tile37,
    bool is_tsumogiri,
    const mahcu::Tables& tables,
    const mahcu::RuleConfig& rules,
    bool& has_non_pass_out
) noexcept {
    has_non_pass_out = false;
    mahcu::State st = base;
    const int r_idx = static_cast<int>(st.players.discard_counts[opp_seat]);
    const bool opp_riichi_decl = st.players.riichi_declared[opp_seat] != 0;
    if (r_idx < mahcu::kMaxRiverTiles) {
        st.players.river[opp_seat][r_idx] =
            mahcu::river_pack_discard(tile37, is_tsumogiri, opp_riichi_decl);
        st.players.discard_counts[opp_seat] = static_cast<mahcu::i8>(r_idx + 1);
    }
    if (st.round.round_step < mahcu::kActionHistoryLength) {
        const int rs = st.round.round_step++;
        st.round.action_history[0][rs] = static_cast<mahcu::i8>(opp_seat);
        st.round.action_history[1][rs] = static_cast<mahcu::i8>(tile37);
        st.round.action_history[2][rs] = is_tsumogiri ? 1 : 0;
    }
    st.current_player = static_cast<mahcu::i8>(hero);
    st.round.last_player = static_cast<mahcu::i8>(opp_seat);
    st.round.target = static_cast<mahcu::i8>(tile37);
    st.round.last_draw = -1;
    st.players.ippatsu[opp_seat] = false;
    st.round.can_after_kan = false;
    st.round.kan_declared = false;
    st.round.can_robbing_kan = false;

    mahcu::u8 mask[mahcu::kMaxActions]{};
    const int face = mahcu::to_tile_type(tile37);
    const int live_left =
        static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1;
    st.round.is_haitei = (live_left <= 0);

    // Check Ron legality (non-furiten + hand completes on face + exact yaku or houtei check).
    // Always refresh can_win and furiten_by_discard strictly from hero's current hand + river.
    bool can_win[mahcu::kTileTypes]{};
    mahcu::hand_can_win_all(tables, st.players.hand_with_red[hero], can_win);
    for (int f = 0; f < mahcu::kTileTypes; ++f) {
        st.players.can_win[hero][f] = can_win[f];
    }
    bool furiten_by_river = false;
    for (int slot = 0; slot < mahcu::kMaxRiverTiles; ++slot) {
        const int rt = mahcu::river_tile(st.players.river[hero][slot]);
        if (rt >= 0 && can_win[mahcu::to_tile_type(rt)]) {
            furiten_by_river = true;
            break;
        }
    }
    st.players.furiten_by_discard[hero] = furiten_by_river;
    if (can_win[face] && !mahcu::is_furiten(st.players, hero)) {
        mahcu::i8 dora_z[mahcu::kTileTypes]{};
        const auto yv = mahcu::judge_hand(tables, st, rules, hero, true, tile37, dora_z);
        if (yv.has_yaku || live_left <= 0) {
            mask[mahcu::kActionRon] = 1U;
            has_non_pass_out = true;
        }
    }
    int total_kans = 0;
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        total_kans += static_cast<int>(st.players.n_kan[p]);
    }
    // Check Pon / OpenKan / Chi legality only when Ron is not legal (matching claims_open_to /
    // mjai_serve Ron-exclusive claim priority), hero is not in Riichi, and wall > 0.
    if (mask[mahcu::kActionRon] == 0U && !st.players.riichi[hero] && live_left > 0) {
        const int hcnt = static_cast<int>(st.players.hand[hero][face]);
        const bool red_avail = rules.use_red_fives && mahcu::is_five_type(face) &&
            (st.players.hand_with_red[hero][mahcu::to_red(face)] > 0);
        if (hcnt >= 2) {
            if (red_avail && !mahcu::is_red_tile(tile37)) {
                mask[mahcu::kActionPonRed] = 1U;
                if (st.players.hand_with_red[hero][face] >= 2) {
                    mask[mahcu::kActionPon] = 1U;
                }
            } else {
                mask[mahcu::kActionPon] = 1U;
            }
            has_non_pass_out = true;
        }
        if (hcnt >= 3 && total_kans < mahcu::kMaxKansPerRound) {
            mask[mahcu::kActionOpenKan] = 1U;
            has_non_pass_out = true;
        }
        if (opp_seat == ((hero + 3) & 3) && face < 27) {
            mahcu::u8 cmask[mahcu::kMaxActions]{};
            mahcu::mask_for_chi(st.players.hand_with_red[hero], tile37, cmask);
            for (int a = mahcu::kActionChiL; a <= mahcu::kActionChiRRed; ++a) {
                if (cmask[a] != 0U) {
                    if (!rules.use_red_fives && mahcu::is_red_chi_action(a)) {
                        continue;
                    }
                    mask[a] = 1U;
                    has_non_pass_out = true;
                }
            }
        }
    }
    if (has_non_pass_out) {
        mask[mahcu::kActionPass] = 1U;
    }
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        st.players.legal_action_mask[hero][a] = mask[a];
        st.legal_action_mask[a] = mask[a];
    }
    return st;
}

}  // namespace

std::uint64_t v72_public_state_hash(const mahcu::State& st, int hero_seat) noexcept {
    const int hero = (hero_seat >= 0 && hero_seat < 4) ? hero_seat : (st.current_player & 3);
    U64 h = static_cast<U64>(0x72504F4E444552ULL);  // "v72PONDER"
    hash_mix(h, static_cast<U64>(hero));
    hash_mix(h, static_cast<U64>(st.current_player & 3));
    hash_mix(h, static_cast<U64>(static_cast<int>(st.round.round) + 16));
    hash_mix(h, static_cast<U64>(st.round.dealer & 3));
    hash_mix(h, static_cast<U64>(st.round.honba));
    hash_mix(h, static_cast<U64>(st.round.kyotaku));
    const int live_w = std::clamp(
        static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1,
        0,
        70
    );
    hash_mix(h, static_cast<U64>(live_w));
    hash_mix(h, static_cast<U64>(static_cast<int>(st.round.last_player) + 8));
    hash_mix(h, static_cast<U64>(static_cast<int>(st.round.target) + 8));
    hash_mix(h, static_cast<U64>(static_cast<int>(st.round.last_draw) + 8));
    hash_mix(h, static_cast<U64>(st.round.n_kan_doras));
    const int rstep =
        std::clamp(static_cast<int>(st.round.round_step), 0, mahcu::kActionHistoryLength);
    hash_mix(h, static_cast<U64>(rstep));
    for (int i = 0; i < rstep; ++i) {
        const U64 packed_ev =
            (static_cast<U64>(static_cast<std::uint8_t>(st.round.action_history[0][i])) << 16U) |
            (static_cast<U64>(static_cast<std::uint8_t>(st.round.action_history[1][i])) << 8U) |
            static_cast<U64>(static_cast<std::uint8_t>(st.round.action_history[2][i]));
        hash_mix(h, packed_ev);
    }
    hash_mix(h, static_cast<U64>(st.players.furiten_by_pass[hero] ? 1U : 0U));
    hash_mix(h, static_cast<U64>(st.round.is_haitei ? 1U : 0U));
    hash_mix(h, static_cast<U64>(st.round.can_after_kan ? 1U : 0U));
    hash_mix(h, static_cast<U64>(st.round.kan_declared ? 1U : 0U));
    hash_mix(h, static_cast<U64>(st.round.can_robbing_kan ? 1U : 0U));

    // Hero's own hand (strictly hero-only — NEVER touches opponent hands or hidden deck!)
    for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
        hash_mix(h, static_cast<U64>(st.players.hand_with_red[hero][f] & 0xFF));
    }
    // Public scores, initial winds, revealed dora indicators (NEVER ura-dora!)
    for (int p = 0; p < 4; ++p) {
        hash_mix(h, static_cast<U64>(static_cast<std::uint32_t>(st.round.score[p])));
        hash_mix(h, static_cast<U64>(st.round.init_wind[p] & 3));
        hash_mix(h, static_cast<U64>(st.players.riichi[p] ? 1U : 0U));
        hash_mix(h, static_cast<U64>(st.players.riichi_declared[p] ? 1U : 0U));
        hash_mix(h, static_cast<U64>(st.players.double_riichi[p] ? 1U : 0U));
        hash_mix(h, static_cast<U64>(st.players.ippatsu[p] ? 1U : 0U));
        const int dc = std::clamp(static_cast<int>(st.players.discard_counts[p]), 0, 24);
        hash_mix(h, static_cast<U64>(dc));
        for (int i = 0; i < dc; ++i) {
            hash_mix(h, static_cast<U64>(st.players.river[p][i]));
        }
        const int mc = std::clamp(static_cast<int>(st.players.meld_counts[p]), 0, 4);
        hash_mix(h, static_cast<U64>(mc));
        for (int m = 0; m < mc; ++m) {
            hash_mix(h, static_cast<U64>(st.players.melds[p][m]));
        }
    }
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
        hash_mix(h, static_cast<U64>(static_cast<int>(st.round.dora_indicators[d]) + 8));
    }
    // Current legal action mask
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        if (st.legal_action_mask[a] != 0U) {
            hash_mix(h, static_cast<U64>(a + 1));
        }
    }
    return h;
}

std::vector<V72PonderCandidate> v72_build_ponder_candidates(
    const mahcu::State& base_state,
    int hero_seat,
    const mahcu::Tables& host_tables,
    int max_callable,
    int max_draws,
    const mahcu::RuleConfig& rules
) {
    std::vector<V72PonderCandidate> out;
    const int hero = hero_seat & 3;

    // Extract strictly public unseen counts for all 37 faces (zero leakage!)
    mahcu::State tmp_hero = base_state;
    tmp_hero.current_player = static_cast<mahcu::i8>(hero);
    V72OorasuState oo{};
    float rows4[4]{};
    float cols37[37]{};
    const ScopedActiveAgariRuleConfig rc_guard(rules);
    v72_extract_public_search_state(tmp_hero, host_tables, oo, rows4, cols37);

    // Check hero hand tile count (13-mod-3 -> waiting for call or draw!)
    mahcu::i32 h34[34]{};
    int htot = 0;
    for (int f = 0; f < 34; ++f) {
        h34[f] = static_cast<mahcu::i32>(base_state.players.hand[hero][f]);
        htot += h34[f];
    }
    if (htot % 3 != 1) {
        return out;  // Already hero's 14-tile turn (no speculation needed)
    }

    const int base_sh =
        (host_tables.shanten != nullptr) ? mahcu::shanten_number(host_tables, h34) : 3;
    const int cur_player = static_cast<int>(base_state.current_player) & 3;
    const int kamicha = (hero + 3) & 3;

    // Partition Priority-0 (pending opponent discard) vs Priority-1 (imminent hero draw):
    // once Kamicha has already discarded (`target >= 0 && last_player == kamicha`) or Hero's
    // draw is next (`cur_player == hero && target < 0`), skip Priority-0 to avoid simulating a
    // double discard from Kamicha.
    const bool kamicha_just_discarded = (base_state.round.target >= 0) &&
        ((static_cast<int>(base_state.round.last_player) & 3) == kamicha);
    const bool opp_discard_pending =
        (base_state.round.target >= 0) ? !kamicha_just_discarded : (cur_player != hero);

    // Priority 0: Callable opponent discards (both tsumogiri and tedashi variants,
    // prioritizing tsumogiri=true first whenever the acting opponent is in Riichi!).
    if (max_callable > 0 && opp_discard_pending) {
        const int opp_src = (cur_player != hero) ? cur_player : kamicha;
        const bool opp_in_riichi = (base_state.players.riichi[opp_src] != 0);

        struct ScoredCall {
            int score = 0;
            V72PonderCandidate cand{};
        };

        std::vector<ScoredCall> calls;
        for (int t = 0; t < 37; ++t) {
            if (!rules.use_red_fives && t >= 34) {
                continue;
            }
            const int rem = static_cast<int>(cols37[t] + 0.5F);
            if (rem <= 0) {
                continue;
            }
            for (int tsu_i = 0; tsu_i < 2; ++tsu_i) {
                const bool is_tsu = (tsu_i == 1);
                bool has_call = false;
                mahcu::State cs = make_speculative_call_state(
                    base_state,
                    hero,
                    opp_src,
                    t,
                    is_tsu,
                    host_tables,
                    rules,
                    has_call
                );
                if (!has_call) {
                    break;  // Legality does not depend on tsumogiri flag
                }
                int sc = rem * 10;
                if (cs.legal_action_mask[mahcu::kActionRon] != 0U) {
                    sc += 1000;
                }
                if (cs.legal_action_mask[mahcu::kActionPon] != 0U ||
                    cs.legal_action_mask[mahcu::kActionPonRed] != 0U) {
                    sc += 100;
                }
                if (opp_in_riichi) {
                    // Post-Riichi non-kan discards are 100% tsumogiri: strongly prioritize!
                    sc += is_tsu ? 5000 : 0;
                } else {
                    sc += is_tsu ? 0 : 5;
                }
                V72PonderCandidate pc{};
                pc.priority = 0;
                pc.tile_37 = t;
                pc.source_seat = opp_src;
                pc.is_tsumogiri = is_tsu;
                pc.state = cs;
                pc.public_hash = v72_public_state_hash(cs, hero);
                calls.push_back({sc, std::move(pc)});
            }
        }
        std::sort(calls.begin(), calls.end(), [](const ScoredCall& a, const ScoredCall& b) {
            return a.score > b.score;
        });
        const Sz take_c = std::min<Sz>(calls.size(), static_cast<Sz>(max_callable));
        for (Sz i = 0U; i < take_c; ++i) {
            out.push_back(std::move(calls[i].cand));
        }
    }

    // Priority 1: Top-P highest-value unseen live hero draws (only when no opp discard is pending).
    if (!opp_discard_pending && max_draws > 0 && oo.live_wall > 0U) {
        struct ScoredDraw {
            int score = 0;
            int tile37 = 0;
        };

        std::vector<ScoredDraw> draws;
        for (int t = 0; t < 37; ++t) {
            if (!rules.use_red_fives && t >= 34) {
                continue;
            }
            const int rem = static_cast<int>(cols37[t] + 0.5F);
            if (rem <= 0) {
                continue;
            }
            const int f = mahcu::to_tile_type(t);
            int sh_gain = 0;
            if (host_tables.shanten != nullptr) {
                ++h34[f];
                const int new_sh = mahcu::shanten_number(host_tables, h34);
                --h34[f];
                if (new_sh < base_sh) {
                    sh_gain = (base_sh - new_sh) * 100;
                }
            }
            const int red_bonus = (t >= 34) ? 15 : 0;
            draws.push_back({sh_gain + rem * 10 + red_bonus, t});
        }
        std::sort(draws.begin(), draws.end(), [](const ScoredDraw& a, const ScoredDraw& b) {
            return a.score > b.score;
        });
        const Sz take_d = std::min<Sz>(draws.size(), static_cast<Sz>(max_draws));
        for (Sz i = 0U; i < take_d; ++i) {
            const int t = draws[i].tile37;
            mahcu::State ds = make_speculative_draw_state(base_state, hero, t, host_tables, rules);
            // Skip trivial 1-action forced draws (e.g. Riichi non-winning tsumogiri)
            int n_legal = 0;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                n_legal += (ds.legal_action_mask[a] != 0U) ? 1 : 0;
            }
            if (n_legal < 2) {
                continue;
            }
            V72PonderCandidate pc{};
            pc.priority = 1;
            pc.tile_37 = t;
            pc.source_seat = hero;
            pc.is_tsumogiri = false;
            pc.state = ds;
            pc.public_hash = v72_public_state_hash(ds, hero);
            out.push_back(std::move(pc));
        }
    }
    return out;
}

V72PonderEngine::~V72PonderEngine() {
    shutdown();
}

void V72PonderEngine::init(
    const V72ModelConfig& actor_cfg,
    const V72ModelConfig& privq_cfg,
    const BNetV72Config& bnet_cfg,
    const V72ModelConfig& fast_cfg,
    const mahcu::TableSet& host_tables,
    int max_worlds,
    int max_rollout_lanes
) {
    shutdown();
    try {
        host_tables_view_ = host_tables.view;
        engine_.init(
            actor_cfg,
            privq_cfg,
            bnet_cfg,
            fast_cfg,
            host_tables,
            max_worlds,
            max_rollout_lanes
        );
        ck(cudaStreamCreateWithFlags(&live_stream_, cudaStreamNonBlocking), "ponder live stream");
        ck(cudaStreamCreateWithFlags(&ponder_stream_, cudaStreamNonBlocking), "ponder bg stream");
        stop_worker_.store(false, std::memory_order_release);
        job_gen_.store(0ULL, std::memory_order_release);
        initialized_ = true;
        worker_ = std::thread(&V72PonderEngine::worker_loop, this);
    } catch (...) {
        shutdown();
        throw;
    }
}

void V72PonderEngine::shutdown() noexcept {
    // Unconditionally clean up even partially initialized resources when init() threw mid-way.
    job_gen_.fetch_add(1ULL, std::memory_order_acq_rel);
    stop_worker_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(work_mu_);
        has_pending_ = false;
        pending_ = {};
    }
    work_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        engine_.free_all();
        if (live_stream_ != nullptr) {
            (void)cudaStreamDestroy(live_stream_);
            live_stream_ = nullptr;
        }
        if (ponder_stream_ != nullptr) {
            (void)cudaStreamDestroy(ponder_stream_);
            ponder_stream_ = nullptr;
        }
    }
    clear_cache();
    initialized_ = false;
}

void V72PonderEngine::clear_cache() {
    std::lock_guard<std::mutex> lk(cache_mu_);
    cache_.clear();
}

void V72PonderEngine::store_cache(U64 key, const V72SearchR34Result& val, int cap) {
    std::lock_guard<std::mutex> lk(cache_mu_);
    if (cap > 0 && static_cast<int>(cache_.size()) >= cap) {
        cache_.erase(cache_.begin());
    }
    cache_[key] = val;
}

void V72PonderEngine::worker_loop() {
    while (true) {
        PendingJob job{};
        {
            std::unique_lock<std::mutex> lk(work_mu_);
            work_cv_.wait(lk, [&] {
                return stop_worker_.load(std::memory_order_acquire) || has_pending_;
            });
            if (stop_worker_.load(std::memory_order_acquire)) {
                return;
            }
            job = std::move(pending_);
            has_pending_ = false;
        }
        if (job.actor == nullptr) {
            continue;
        }
        const U64 my_gen = job.gen;
        for (const auto& cand : job.cands) {
            if (stop_worker_.load(std::memory_order_acquire) ||
                job_gen_.load(std::memory_order_acquire) != my_gen) {
                ponder_preemptions_.fetch_add(1ULL, std::memory_order_relaxed);
                break;
            }
            // Skip already-cached states
            {
                std::lock_guard<std::mutex> clk(cache_mu_);
                if (cache_.find(cand.public_hash) != cache_.end()) {
                    continue;
                }
            }
            V72SearchR34Result res{};
            bool ok = false;
            {
                std::lock_guard<std::mutex> glk(gpu_mu_);
                if (stop_worker_.load(std::memory_order_acquire) ||
                    job_gen_.load(std::memory_order_acquire) != my_gen) {
                    ponder_preemptions_.fetch_add(1ULL, std::memory_order_relaxed);
                    break;
                }
                try {
                    const ScopedActiveAgariRuleConfig rc_guard(job.cfg.rules);
                    res = engine_.search_state(
                        *job.actor,
                        job.privq,
                        job.bnet,
                        job.fast,
                        cand.state,
                        job.cfg.search,
                        ponder_stream_
                    );
                    ok = true;
                } catch (...) {
                    // Speculative pondering is best-effort: discard failed candidates cleanly
                    // instead of allowing a transient CUDA/runtime exception to terminate the
                    // process.
                    ok = false;
                }
            }
            if (!ok) {
                continue;
            }
            store_cache(cand.public_hash, res, job.cfg.max_cache_entries);
            ponder_evals_.fetch_add(1ULL, std::memory_order_relaxed);
            if (job_gen_.load(std::memory_order_acquire) != my_gen) {
                ponder_preemptions_.fetch_add(1ULL, std::memory_order_relaxed);
                break;
            }
        }
    }
}

void V72PonderEngine::start_ponder_async(
    const mahcu::State& base_state,
    int hero_seat,
    const V72ModelParams* actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72ModelParams* fast_opt,
    const V72PonderConfig& cfg
) {
    if (!initialized_ || actor == nullptr || !cfg.enable_background_thread) {
        return;
    }
    auto cands = v72_build_ponder_candidates(
        base_state,
        hero_seat,
        host_tables_view_,
        cfg.max_callable_candidates,
        cfg.max_draw_candidates,
        cfg.rules
    );
    if (cands.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(work_mu_);
        const U64 next_gen = job_gen_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
        pending_.gen = next_gen;
        pending_.cands = std::move(cands);
        pending_.actor = actor;
        pending_.privq = privq_opt;
        pending_.bnet = bnet_opt;
        pending_.fast = fast_opt;
        pending_.cfg = cfg;
        has_pending_ = true;
    }
    work_cv_.notify_one();
}

int V72PonderEngine::ponder_sync_budget(
    const mahcu::State& base_state,
    int hero_seat,
    const V72ModelParams& actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72ModelParams* fast_opt,
    const V72PonderConfig& cfg,
    int max_candidates
) {
    if (!initialized_ || max_candidates <= 0) {
        return 0;
    }
    job_gen_.fetch_add(1ULL, std::memory_order_acq_rel);
    auto cands = v72_build_ponder_candidates(
        base_state,
        hero_seat,
        host_tables_view_,
        cfg.max_callable_candidates,
        cfg.max_draw_candidates,
        cfg.rules
    );
    int done = 0;
    for (const auto& cand : cands) {
        if (done >= max_candidates) {
            break;
        }
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            if (cache_.find(cand.public_hash) != cache_.end()) {
                continue;
            }
        }
        V72SearchR34Result res{};
        {
            std::lock_guard<std::mutex> glk(gpu_mu_);
            const ScopedActiveAgariRuleConfig rc_guard(cfg.rules);
            res = engine_.search_state(
                actor,
                privq_opt,
                bnet_opt,
                fast_opt,
                cand.state,
                cfg.search,
                ponder_stream_
            );
        }
        store_cache(cand.public_hash, res, cfg.max_cache_entries);
        ponder_evals_.fetch_add(1ULL, std::memory_order_relaxed);
        ++done;
    }
    return done;
}

V72SearchR34Result V72PonderEngine::search_or_hit(
    const mahcu::State& live_state,
    const V72ModelParams& actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72ModelParams* fast_opt,
    const V72PonderConfig& cfg,
    bool* cache_hit_out
) {
    const auto t0 = std::chrono::steady_clock::now();
    // Preempt any speculative background candidate immediately via monotonic job_gen_ bump
    job_gen_.fetch_add(1ULL, std::memory_order_acq_rel);

    const U64 key = v72_public_state_hash(live_state, live_state.current_player & 3);
    {
        std::lock_guard<std::mutex> clk(cache_mu_);
        const auto it = cache_.find(key);
        if (it != cache_.end()) {
            const V72SearchR34Result hit = it->second;
            cache_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            if (cache_hit_out != nullptr) {
                *cache_hit_out = true;
            }
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();
            last_query_ms_.store(ms, std::memory_order_relaxed);
            return hit;
        }
    }

    cache_misses_.fetch_add(1ULL, std::memory_order_relaxed);
    if (cache_hit_out != nullptr) {
        *cache_hit_out = false;
    }
    V72SearchR34Result res{};
    {
        std::lock_guard<std::mutex> glk(gpu_mu_);
        const ScopedActiveAgariRuleConfig rc_guard(cfg.rules);
        res = engine_.search_state(
            actor,
            privq_opt,
            bnet_opt,
            fast_opt,
            live_state,
            cfg.search,
            live_stream_
        );
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    last_query_ms_.store(ms, std::memory_order_relaxed);
    return res;
}

V72PonderStats V72PonderEngine::stats() const noexcept {
    V72PonderStats s{};
    s.cache_hits = cache_hits_.load(std::memory_order_relaxed);
    s.cache_misses = cache_misses_.load(std::memory_order_relaxed);
    s.ponder_evals_done = ponder_evals_.load(std::memory_order_relaxed);
    s.ponder_preemptions = ponder_preemptions_.load(std::memory_order_relaxed);
    s.last_query_ms = last_query_ms_.load(std::memory_order_relaxed);
    return s;
}

}  // namespace hydra3::v72
