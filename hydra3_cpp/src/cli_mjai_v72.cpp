#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/v71/mjai_rung1_bridge.hpp"
#include "hydra3/v72/agari_order_certified.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_ponder.hpp"
#include "mahcu/action.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/tables_io.hpp"
#include "v72_bc_state_bridge.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v72 {
namespace {

constexpr std::uint8_t kUnsetSeat = 255U;
constexpr std::uint32_t kUnsetSlot = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint64_t kMaxSlot = 4096ULL;

struct ServeV72Options {
    std::string gpu_target;
    std::string cand_ckpt;
    std::string privq_ckpt;
    std::string bnet_ckpt;
    std::string fast_ckpt;
    std::string arch = "54m";
    std::string privq_arch = "auto";
    std::string fast_arch = "auto";
    std::string assets_dir = "mahcu/assets";
    int search_rung = 0;  // 0..4 = live search, 5 = Rung-4 + async opponent-turn pondering
    int search_worlds = 256;
    int search_depth = 4;
    int search_shortlist = 8;
    int rollout_lanes = 0;  // 0 => auto max(search_worlds, 256) matching eval-v72
    float search_tau = kV72DefaultSearchTau;
    float search_oorasu_tau = -1.0F;
    float search_dealin_blend = 0.35F;
    float search_voi_skip = 0.985F;
    bool search_sparta_guard = false;
    float search_sparta_z = 2.0F;
    bool search_control_variate = true;
    bool search_ataraxos_core = false;
    bool search_kyoku_end = false;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
    bool dist_q_rank4 = false;
    bool bank_aware = false;
    bool agari_certified = true;
    bool privq_factorization_a = false;
    bool privq_fact_a_explicit = false;
    bool search_bayes_reweight = false;
    float search_bayes_ess_floor = 0.45F;
    float search_bayes_eps_opp = 0.05F;
    int search_bayes_max_events = 3;
    int screen_worlds = 0;
    int confirm_worlds = 0;
    bool policy_portfolio = false;
    int ponder_max_calls = 6;
    int ponder_max_draws = 10;
    std::string override_log_path;
    std::uint64_t seed = 72900ULL;
};

void apply_ataraxos_core_to_options(ServeV72Options& opt) noexcept {
    V72SearchR34Config ac{};
    v72_apply_ataraxos_core_defaults(ac);
    opt.search_ataraxos_core = true;
    opt.search_tau = ac.tau;
    opt.search_oorasu_tau = ac.oorasu_tau;
    opt.search_dealin_blend = ac.dealin_blend;
    opt.search_voi_skip = ac.voi_skip_prob;
    opt.search_sparta_guard = ac.use_sparta_guard;
    opt.search_sparta_z = ac.sparta_z;
    opt.search_control_variate = ac.use_control_variate;
    opt.screen_worlds = ac.screen_worlds;
    opt.confirm_worlds = ac.confirm_worlds;
    opt.policy_portfolio = ac.enable_policy_portfolio;
    opt.search_shortlist = ac.init_shortlist;
    opt.search_depth = ac.rollout_depth;
}

void print_serve_v72_usage() {
    std::puts(
        "Usage: hydra3 mjai-serve-v72 --gpu <rtx5070|rtxpro6000|gh200|h100> "
        "--cand <v72.safetensors> [options]\n"
        "  --gpu <target>            REQUIRED exact GPU target (rtx5070|rtxpro6000|gh200|h100)\n"
        "  --arch <14m|14m_rec|mvp|18m|21m|27m|54m|fast12m> Actor preset (default: 54m)\n"
        "  --privq <ckpt>            Optional v7.2-PrivQCritic ckpt (Rung 1..5)\n"
        "  --privq-arch <auto|14m|...> Optional PrivQCritic preset (default: auto)\n"
        "  --bnet <ckpt>             Optional B-Net v7.2 ckpt (Rung 2..5)\n"
        "  --fast <ckpt>             Optional v7.2-Fast ckpt (Rung 4..5; optional with "
        "--search-ataraxos-core)\n"
        "  --fast-arch <auto|fast12m|14m> Optional Fast rollout preset (default: auto)\n"
        "  --assets <dir>            MahCu tables dir (default: mahcu/assets)\n"
        "  --search-rung <0..5>      0=0ply, 1=B1, 2=BNet, 3=DealIn+Oorasu, 4=FastHalving, "
        "5=Ponder\n"
        "  --search-worlds <K>       Belief worlds K (default: 256)\n"
        "  --search-depth <D>        Rung-4 rollout depth plies (default: 4; 12 in ataraxos-core)\n"
        "  --search-shortlist <M>    Rung-4 initial shortlist size (default: 8; 4 in "
        "ataraxos-core)\n"
        "  --search-tau <T>          God-Equation KL temperature (default: 0.25; 0.03 in "
        "ataraxos-core)\n"
        "  --search-oorasu-tau <T>   Oorasu pMCPA tau (<0=inherit tau, 0=exact argmax)\n"
        "  --search-voi-skip <P>     Non-Oorasu VoI skip prior threshold (default: 0.985; >1=off)\n"
        "  --search-ataraxos-core    Enable Clean Ataraxos-Core Rung-4 defaults (direct actor)\n"
        "  --search-kyoku-end        Latch Rung-4 rollout lanes at kyoku settlement\n"
        "  --search-sparta-guard     Require Welch LCB / signed z >= sparta-z to override prior\n"
        "  --search-sparta-z <Z>     Signed Welch z threshold (default: 2.0)\n"
        "  --override-log <path>     Append per-decision V72OverrideGateRecord JSONL diagnostics\n"
        "  --uma-lambda <L>          Placement Uma lambda (default: 8.5)\n"
        "  --utility-mode <tenhou|arena|mean_rank> Search utility mode (default: tenhou)\n"
        "  --rules <tenhou|majsoul|mleague> Active mahcu RuleConfig preset (default: tenhou)\n"
        "  --dist-q-rank4            Load distributional 4-rank PrivQCritic\n"
        "  --privq-fact-a            Enable VR-1B Factorization-A PrivQCritic wire in search\n"
        "  --no-privq-fact-a         Disable VR-1B Factorization-A auto-detection\n"
        "  --agari-certified         Enable exact reachable-ura AgariOrder.CERTIFIED (default: "
        "on)\n"
        "  --no-agari-certified      Disable AgariOrder.CERTIFIED terminal certification\n"
        "  --search-bayes-reweight   Enable ESS-tempered Bayesian opponent-action reweighting\n"
        "  --search-bayes-ess-floor <F> Bayesian auto-tempering ESS floor ratio (default: 0.45)\n"
        "  --search-bayes-eps-opp <F> Bayesian OOD uniform smoothing epsilon (default: 0.05)\n"
        "  --search-bayes-max-events <N> Max causal opponent events for Bayes reweight (default: "
        "3)\n"
        "  --bank-aware              Enable RiichiDev 3s-grace + 15s-bank clock allocator\n"
        "  --screen-worlds <N>       Two-phase stratified screening worlds (0=off)\n"
        "  --confirm-worlds <N>      Independent Maurer-Pontil confirmation worlds (0=off)\n"
        "  --policy-portfolio        Enable {neutral,safety,value} continuation portfolio\n"
        "  --ponder-draws <P>        Max speculative hero draws (default: 10)\n"
        "  --seed <U64>              RNG seed (default: 72900)"
    );
}

ServeV72Options parse_serve_v72_options(const std::vector<std::string>& args) {
    ServeV72Options opt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need = [&] -> const std::string& {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument("mjai-serve-v72: missing value for " + a);
            }
            return args[++i];
        };
        if (a == "-h" || a == "--help") {
            print_serve_v72_usage();
            opt.cand_ckpt = "__help__";
            return opt;
        }
        if (a == "--gpu") {
            opt.gpu_target = need();
        } else if (a == "--cand" || a == "--model") {
            opt.cand_ckpt = need();
        } else if (a == "--privq") {
            opt.privq_ckpt = need();
        } else if (a == "--privq-arch") {
            opt.privq_arch = need();
        } else if (a == "--bnet") {
            opt.bnet_ckpt = need();
        } else if (a == "--fast") {
            opt.fast_ckpt = need();
        } else if (a == "--fast-arch") {
            opt.fast_arch = need();
        } else if (a == "--arch") {
            opt.arch = need();
        } else if (a == "--assets" || a == "--assets-dir") {
            opt.assets_dir = need();
        } else if (a == "--search-rung") {
            opt.search_rung = std::stoi(need());
        } else if (a == "--search-worlds") {
            opt.search_worlds = std::stoi(need());
        } else if (a == "--search-depth") {
            opt.search_depth = std::stoi(need());
        } else if (a == "--search-shortlist") {
            opt.search_shortlist = std::stoi(need());
        } else if (a == "--search-tau") {
            opt.search_tau = std::stof(need());
        } else if (a == "--search-oorasu-tau") {
            opt.search_oorasu_tau = std::stof(need());
        } else if (a == "--search-voi-skip") {
            opt.search_voi_skip = std::stof(need());
        } else if (a == "--search-ataraxos-core") {
            apply_ataraxos_core_to_options(opt);
        } else if (a == "--search-kyoku-end") {
            opt.search_kyoku_end = true;
        } else if (a == "--search-sparta-guard") {
            opt.search_sparta_guard = true;
        } else if (a == "--search-sparta-z") {
            opt.search_sparta_z = std::stof(need());
        } else if (a == "--override-log") {
            opt.override_log_path = need();
        } else if (a == "--uma-lambda") {
            opt.uma_lambda = std::stof(need());
        } else if (a == "--utility-mode") {
            opt.utility_mode = v72_utility_mode_from_name(need());
        } else if (a == "--rules") {
            const std::string& rv = need();
            if (rv == "tenhou" || rv == "tenhou_houou") {
                opt.rules = mahcu::RuleConfig::tenhou_houou();
            } else if (rv == "majsoul" || rv == "majsoul_throne") {
                opt.rules = mahcu::RuleConfig::majsoul_throne();
            } else if (rv == "mleague") {
                opt.rules = mahcu::RuleConfig::mleague();
            } else {
                throw std::invalid_argument("mjai-serve-v72: unknown --rules preset " + rv);
            }
        } else if (a == "--dist-q-rank4") {
            opt.dist_q_rank4 = true;
        } else if (a == "--privq-fact-a" || a == "--privq-factorization-a") {
            opt.privq_factorization_a = true;
            opt.privq_fact_a_explicit = true;
        } else if (a == "--no-privq-fact-a" || a == "--no-privq-factorization-a") {
            opt.privq_factorization_a = false;
            opt.privq_fact_a_explicit = true;
        } else if (a == "--agari-certified") {
            opt.agari_certified = true;
        } else if (a == "--no-agari-certified") {
            opt.agari_certified = false;
        } else if (a == "--search-bayes-reweight") {
            opt.search_bayes_reweight = true;
        } else if (a == "--search-bayes-ess-floor") {
            opt.search_bayes_ess_floor = std::stof(need());
        } else if (a == "--search-bayes-eps-opp") {
            opt.search_bayes_eps_opp = std::stof(need());
        } else if (a == "--search-bayes-max-events") {
            opt.search_bayes_max_events = std::stoi(need());
        } else if (a == "--bank-aware") {
            opt.bank_aware = true;
        } else if (a == "--screen-worlds") {
            opt.screen_worlds = std::stoi(need());
        } else if (a == "--confirm-worlds") {
            opt.confirm_worlds = std::stoi(need());
        } else if (a == "--policy-portfolio") {
            opt.policy_portfolio = true;
        } else if (a == "--ponder-draws") {
            opt.ponder_max_draws = std::stoi(need());
        } else if (a == "--seed") {
            opt.seed = std::stoull(need());
        } else {
            throw std::invalid_argument("mjai-serve-v72: unknown option " + a);
        }
    }
    if (opt.cand_ckpt.empty()) {
        throw std::invalid_argument("mjai-serve-v72 requires --cand <v72.safetensors>");
    }
    return opt;
}

#ifdef HYDRA3_HAS_BC_RUST

std::string json_escape(std::string_view s) {
    std::string out = "\"";
    out.reserve(s.size() + 2U);
    for (char ch : s) {
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
            out.push_back(ch);
        } else if (ch == '\n') {
            out += "\\n";
        } else if (ch == '\r') {
            out += "\\r";
        } else if (ch == '\t') {
            out += "\\t";
        } else {
            out.push_back(ch);
        }
    }
    out.push_back('"');
    return out;
}

void write_line(std::ostream& out, std::string_view s) {
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
    out.put('\n');
    out.flush();
}

std::string format_override_log_jsonl(
    const V72SearchR34Result& sr,
    std::uint32_t slot,
    std::uint64_t turn_seq
) {
    const auto& r = sr.override_diag;
    auto fin = [](float v) noexcept -> float {
        return std::isfinite(v) ? v : 0.0F;
    };
    return std::format(
        R"({{"slot":{},"turn_seq":{},"voi_skipped":{},"prior_idx":{},"prior_mahcu_action":{},)"
        R"("challenger_idx":{},"challenger_mahcu_action":{},"final_mahcu_action":{},)"
        R"("action_kind_prior":{},"action_kind_challenger":{},"would_override":{},"did_override":{},)"
        R"("prior_top1_prob":{:.6f},"prior_top2_prob":{:.6f},"prior_entropy":{:.6f},)"
        R"("prior_log_gap":{:.6f},"num_legal_actions":{},"q_r3_gap":{:.6f},"q_r4_gap":{:.6f},)"
        R"("god_score_gap":{:.6f},"paired_se":{:.6f},"paired_z_raw":{:.6f},)"
        R"("sparta_z_vs_prior":{:.6f},"jensen_gap":{:.6f},"worlds_valid":{},"worlds_total":{},)"
        R"("rollout_depth":{},"rollout_plies":{},"tau_used":{:.6f},"round_num":{},"honba":{},)"
        R"("kyotaku":{},"live_wall":{},"hero_rank":{},"is_oorasu":{},"opp_riichi_count":{},)"
        R"("hero_riichi":{},"dealin_prob_prior":{:.6f},"dealin_prob_challenger":{:.6f},)"
        R"("agari_cert_applied":{},"bayes_beta_star":{:.6f},"bayes_ess_ratio":{:.6f},)"
        R"("bayes_n_events":{},"bayes_ms":{:.4f}}})",
        slot,
        turn_seq,
        sr.voi_skipped ? "true" : "false",
        r.prior_idx,
        r.prior_mahcu_action,
        r.challenger_idx,
        r.challenger_mahcu_action,
        r.final_mahcu_action,
        r.action_kind_prior,
        r.action_kind_challenger,
        r.would_override ? "true" : "false",
        r.did_override ? "true" : "false",
        fin(r.prior_top1_prob),
        fin(r.prior_top2_prob),
        fin(r.prior_entropy),
        fin(r.prior_log_gap),
        r.num_legal_actions,
        fin(r.q_r3_gap),
        fin(r.q_r4_gap),
        fin(r.god_score_gap),
        fin(r.paired_se),
        fin(r.paired_z_raw),
        fin(r.sparta_z_vs_prior),
        fin(r.jensen_gap),
        r.worlds_valid,
        r.worlds_total,
        r.rollout_depth,
        r.rollout_plies,
        fin(r.tau_used),
        r.round_num,
        r.honba,
        r.kyotaku,
        r.live_wall,
        r.hero_rank,
        r.is_oorasu ? "true" : "false",
        r.opp_riichi_count,
        r.hero_riichi ? "true" : "false",
        fin(r.dealin_prob_prior),
        fin(r.dealin_prob_challenger),
        static_cast<int>(r.agari_cert_applied),
        fin(r.bayes_beta_star),
        fin(r.bayes_ess_ratio),
        r.bayes_n_events,
        fin(r.bayes_ms)
    );
}

struct SlotPonHist {
    std::uint16_t pon_pos[4][34];
    std::uint8_t pon_has_red[4][34];  // 0=black-5/no-red hand pon, 1=hand red-5 pon, 2=unseen

    SlotPonHist() {
        reset();
    }

    void reset() noexcept {
        for (int p = 0; p < 4; ++p) {
            for (int f = 0; f < 34; ++f) {
                pon_pos[p][f] = 0xFFFFU;
                pon_has_red[p][f] = 2U;
            }
        }
    }

    void observe_pub(const H3MjaiPublicState& pub) noexcept {
        for (int p = 0; p < mahcu::kPlayers; ++p) {
            const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
            for (int m = 0; m < ml; ++m) {
                if (pub.meld_kind[p][m] != 5U) {  // Only Pon needs original call history & red-5
                    continue;
                }
                const int f = std::clamp<int>(pub.meld_faces[p][m][0], 0, 33);
                if (pon_pos[p][f] != 0xFFFFU) {
                    continue;
                }
                pon_pos[p][f] = pub.meld_call_pos[p][m];
                const int cs = std::clamp<int>(pub.meld_called_slot[p][m], 0, 2);
                const bool hand_red = (cs != 0 && pub.meld_red[p][m][0] != 0U) ||
                    (cs != 1 && pub.meld_red[p][m][1] != 0U) ||
                    (cs != 2 && pub.meld_red[p][m][2] != 0U);
                pon_has_red[p][f] = hand_red ? 1U : 0U;
            }
        }
    }
};

std::uint16_t find_kakan_pon_pos(
    const H3MjaiPublicState& pub,
    const SlotPonHist* pon_hist_opt,
    int p,
    int m
) noexcept {
    const int kf = std::clamp<int>(pub.meld_faces[p][m][0], 0, 33);
    if (pon_hist_opt != nullptr && pon_hist_opt->pon_pos[p][kf] != 0xFFFFU) {
        return pon_hist_opt->pon_pos[p][kf];
    }
    // Fallback when Pon and Kakan arrived in the same batch: scan backwards to locate the most
    // recent called gray copy of face kf (avoiding collision with an earlier Chi'd copy!).
    const int src_p = static_cast<int>(pub.meld_source_abs[p][m]) & 3;
    const int srl = std::clamp<int>(pub.river_len[src_p], 0, mahcu::kMaxRiverTiles);
    for (int r = srl - 1; r >= 0; --r) {
        const bool is_gray = (pub.river_flags[src_p][r] & 4U) != 0U;
        const int tf = mahcu::to_tile_type(std::clamp<int>(pub.river_tile37[src_p][r], 0, 36));
        if (is_gray && tf == kf && pub.river_pos[src_p][r] <= pub.meld_call_pos[p][m]) {
            return pub.river_pos[src_p][r];
        }
    }
    return pub.meld_call_pos[p][m];
}

template <typename T>
bool model_cfg_has_fact_a_cli(const T* p) noexcept {
    if constexpr (requires { p->cfg.privq_factorization_a; }) {
        return p != nullptr && p->cfg.privq_factorization_a;
    } else {
        (void)p;
        return false;
    }
}

bool detect_safetensors_privq_fact_a(const std::string& path) noexcept {
    try {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) {
            return false;
        }
        std::uint64_t hdr_len = 0ULL;
        ifs.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
        if (!ifs.good() || hdr_len == 0ULL || hdr_len > (16ULL << 20U)) {
            return false;
        }
        std::string hdr(static_cast<std::size_t>(hdr_len), '\0');
        ifs.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!ifs.good()) {
            return false;
        }
        const std::size_t kpos = hdr.find("\"privq_factorization_a\"");
        if (kpos == std::string::npos) {
            return false;
        }
        const std::size_t colon = hdr.find(':', kpos + 23U);
        if (colon == std::string::npos) {
            return false;
        }
        const std::size_t vbeg = hdr.find_first_not_of(" \t\r\n\"", colon + 1U);
        if (vbeg == std::string::npos) {
            return false;
        }
        return (hdr.compare(vbeg, 4U, "true") == 0) || (hdr.compare(vbeg, 1U, "1") == 0);
    } catch (...) {
        return false;
    }
}

// v7.2-isolated live MJAI -> MahCu public-state bridge preserving exact chronological melds
// (including Pon -> Kakan two-event chronology!) alongside discards & Riichi in `action_history`
// without modifying v7.1 behavior.
mahcu::State mahcu_state_from_mjai_public_v72(
    const H3MjaiPublicState& pub,
    const mahcu::Tables& tables,
    const SlotPonHist* pon_hist_opt = nullptr,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) noexcept {
    mahcu::State st = hydra3::v71::mahcu_state_from_mjai_public(pub, tables);

    // v7.2-only state hygiene: recompute has_nagashi_mangan from actual river (never leave
    // reset_state's default 1s active in live search!) and fix st.players.pon[p][f] packing.
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        std::memset(st.players.pon[p], 0, sizeof(st.players.pon[p]));
        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        for (int s = 0; s < ml; ++s) {
            const mahcu::u16 mw = st.players.melds[p][s];
            if (!mahcu::meld_is_empty(mw) && mahcu::meld_is_pon(mw)) {
                const int tf = mahcu::meld_target_type(mw);
                const int src = mahcu::meld_src(mw);
                if (tf >= 0 && tf < mahcu::kTileTypes) {
                    st.players.pon[p][tf] = static_cast<mahcu::u8>((src << 2) | (s & 3));
                }
            }
        }
        bool nagashi = true;
        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        for (int r = 0; r < rl; ++r) {
            const int tf = mahcu::to_tile_type(
                std::clamp<int>(pub.river_tile37[p][r], 0, mahcu::kTileTypesWithRed - 1)
            );
            const bool is_gray = (pub.river_flags[p][r] & 4U) != 0U;
            if (is_gray || !mahcu::is_terminal_or_honor(tf)) {
                nagashi = false;
                break;
            }
        }
        st.players.has_nagashi_mangan[p] = nagashi ? 1 : 0;
    }

    struct HistEvV72 {
        std::uint16_t pos = 0U;
        std::uint8_t ord = 0U;  // 0=riichi, 1=discard, 2=meld
        std::int8_t player = 0;
        std::int8_t action = 0;
        std::int8_t tsumo = -1;
    };

    std::vector<HistEvV72> evs;
    evs.reserve(128U);
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        for (int r = 0; r < rl; ++r) {
            const std::uint8_t fl = pub.river_flags[p][r];
            const std::uint16_t hp_pos = pub.river_pos[p][r];
            if ((fl & 2U) != 0U) {
                evs.push_back(
                    {hp_pos,
                     0U,
                     static_cast<std::int8_t>(p),
                     static_cast<std::int8_t>(mahcu::kActionRiichi),
                     -1}
                );
            }
            evs.push_back({
                hp_pos,
                1U,
                static_cast<std::int8_t>(p),
                static_cast<std::int8_t>(pub.river_tile37[p][r]),
                static_cast<std::int8_t>((fl & 1U) != 0U ? 1 : 0),
            });
        }
        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        for (int m = 0; m < ml; ++m) {
            const mahcu::u16 mw = st.players.melds[p][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            const int mact = mahcu::meld_action(mw);
            if (pub.meld_kind[p][m] == 8U) {  // Kakan: emit original Pon event + Kakan upgrade!
                const std::uint16_t orig_pos = find_kakan_pon_pos(pub, pon_hist_opt, p, m);
                const int kf = std::clamp<int>(pub.meld_faces[p][m][0], 0, 33);
                const bool has_red =
                    (pon_hist_opt != nullptr && pon_hist_opt->pon_has_red[p][kf] != 2U)
                    ? (pon_hist_opt->pon_has_red[p][kf] != 0U)
                    : mahcu::meld_contains_red(mw);
                const auto pon_act =
                    static_cast<std::int8_t>(has_red ? mahcu::kActionPonRed : mahcu::kActionPon);
                evs.push_back({orig_pos, 2U, static_cast<std::int8_t>(p), pon_act, -1});
                evs.push_back(
                    {pub.meld_call_pos[p][m],
                     3U,
                     static_cast<std::int8_t>(p),
                     static_cast<std::int8_t>(mact),
                     -1}
                );
            } else {
                evs.push_back(
                    {pub.meld_call_pos[p][m],
                     2U,
                     static_cast<std::int8_t>(p),
                     static_cast<std::int8_t>(mact),
                     -1}
                );
            }
        }
    }
    std::ranges::sort(evs, [](const HistEvV72& a, const HistEvV72& b) {
        return (a.pos != b.pos) ? (a.pos < b.pos) : (a.ord < b.ord);
    });
    const int n_hist = std::min<int>(static_cast<int>(evs.size()), mahcu::kActionHistoryLength);
    st.round.round_step = n_hist;
    for (int i = 0; i < n_hist; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        st.round.action_history[0][i] = evs[ui].player;
        st.round.action_history[1][i] = evs[ui].action;
        st.round.action_history[2][i] = evs[ui].tsumo;
    }
    populate_offered_win_yaku_for_hero(tables, rules, st);
    return st;
}

struct JsonCursor {
    std::string_view sv;
    std::size_t pos = 0U;

    void ws() {
        while (pos < sv.size() && std::isspace(static_cast<unsigned char>(sv[pos])) != 0) {
            ++pos;
        }
    }

    void expect(char ch) {
        ws();
        if (pos >= sv.size() || sv[pos] != ch) {
            throw std::runtime_error(std::string("mjai-serve-v72 json expected ") + ch);
        }
        ++pos;
    }

    std::string str() {
        expect('"');
        std::string out;
        while (pos < sv.size() && sv[pos] != '"') {
            if (sv[pos] == '\\' && pos + 1U < sv.size()) {
                ++pos;
                const char e = sv[pos++];
                if (e == 'n') {
                    out.push_back('\n');
                } else if (e == 'r') {
                    out.push_back('\r');
                } else if (e == 't') {
                    out.push_back('\t');
                } else {
                    out.push_back(e);
                }
            } else {
                out.push_back(sv[pos++]);
            }
        }
        expect('"');
        return out;
    }

    std::uint64_t u64(std::uint64_t hi) {
        ws();
        const std::size_t st = pos;
        while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos])) != 0) {
            ++pos;
        }
        std::uint64_t val = 0ULL;
        const auto res = std::from_chars(sv.data() + st, sv.data() + pos, val);
        if (res.ec != std::errc{} || res.ptr != sv.data() + pos || val > hi) {
            throw std::runtime_error("mjai-serve-v72 invalid integer");
        }
        return val;
    }

    std::int64_t i64(std::int64_t lo, std::int64_t hi) {
        ws();
        const std::size_t st = pos;
        if (pos < sv.size() && sv[pos] == '-') {
            ++pos;
        }
        while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos])) != 0) {
            ++pos;
        }
        std::int64_t val = 0;
        const auto res = std::from_chars(sv.data() + st, sv.data() + pos, val);
        if (res.ec != std::errc{} || res.ptr != sv.data() + pos || val < lo || val > hi) {
            throw std::runtime_error("mjai-serve-v72 invalid integer");
        }
        return val;
    }

    std::string_view skip_val() {
        ws();
        const std::size_t st = pos;
        if (pos >= sv.size()) {
            return {};
        }
        const char ch = sv[pos];
        if (ch == '"') {
            (void)str();
            return sv.substr(st, pos - st);
        }
        if (ch == '{' || ch == '[') {
            const char open = ch;
            const char close = (open == '{') ? '}' : ']';
            int depth = 0;
            bool in_str = false;
            while (pos < sv.size()) {
                const char c = sv[pos++];
                if (in_str) {
                    if (c == '\\' && pos < sv.size()) {
                        ++pos;
                    } else if (c == '"') {
                        in_str = false;
                    }
                } else if (c == '"') {
                    in_str = true;
                } else if (c == open) {
                    ++depth;
                } else if (c == close && --depth == 0) {
                    break;
                }
            }
            return sv.substr(st, pos - st);
        }
        while (pos < sv.size() && sv[pos] != ',' && sv[pos] != '}' && sv[pos] != ']' &&
               std::isspace(static_cast<unsigned char>(sv[pos])) == 0) {
            ++pos;
        }
        return sv.substr(st, pos - st);
    }

    template <class Fn>
    void list(char open, char close, const Fn& fn) {
        expect(open);
        ws();
        if (pos < sv.size() && sv[pos] == close) {
            ++pos;
            return;
        }
        while (true) {
            fn();
            ws();
            if (pos < sv.size() && sv[pos] == ',') {
                ++pos;
                continue;
            }
            expect(close);
            return;
        }
    }
};

struct RiichiDevClockV72 {
    bool present = false;
    int grace_ms = 3000;
    int bank_ms = 15000;
    int deadline_ms = 18000;
};

struct StateReqV72 {
    std::uint32_t slot = kUnsetSlot;
    std::uint8_t player_id = kUnsetSeat;
    std::string ev;
    std::string request_id;
    RiichiDevClockV72 clock{};
};

RiichiDevClockV72 parse_time_obj(JsonCursor& c) {
    RiichiDevClockV72 t{};
    t.present = true;
    c.list('{', '}', [&] {
        const std::string k = c.str();
        c.expect(':');
        if (k == "grace_ms") {
            t.grace_ms = static_cast<int>(std::max<std::int64_t>(0, c.i64(-600000LL, 600000LL)));
        } else if (k == "bank_ms") {
            t.bank_ms = static_cast<int>(std::max<std::int64_t>(0, c.i64(-600000LL, 600000LL)));
        } else if (k == "deadline_ms") {
            t.deadline_ms = static_cast<int>(std::max<std::int64_t>(0, c.i64(-600000LL, 600000LL)));
        } else {
            (void)c.skip_val();
        }
    });
    return t;
}

StateReqV72 parse_state_req(JsonCursor& c) {
    StateReqV72 r{};
    c.list('{', '}', [&] {
        const std::string k = c.str();
        c.expect(':');
        if (k == "index" || k == "slot" || k == "game_index") {
            r.slot = static_cast<std::uint32_t>(c.u64(kMaxSlot));
        } else if (k == "player_id") {
            r.player_id = static_cast<std::uint8_t>(c.u64(3ULL));
        } else if (k == "request_id") {
            c.ws();
            r.request_id =
                (c.pos < c.sv.size() && c.sv[c.pos] == '"') ? c.str() : std::string(c.skip_val());
        } else if (k == "time") {
            r.clock = parse_time_obj(c);
        } else if (k == "events" || k == "events_delta") {
            c.ws();
            r.ev =
                (c.pos < c.sv.size() && c.sv[c.pos] == '"') ? c.str() : std::string(c.skip_val());
        } else {
            (void)c.skip_val();
        }
    });
    return r;
}

inline constexpr int kR0MaxAct = 125;

void ck_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
void alloc_dev_zero(T*& ptr, std::size_t count) {
    void* raw = nullptr;
    ck_cuda(cudaMalloc(&raw, count * sizeof(T)), "mjai r0 malloc");
    ptr = static_cast<T*>(raw);
    ck_cuda(cudaMemset(ptr, 0, count * sizeof(T)), "mjai r0 memset");
}

template <typename T>
void free_dev(T*& ptr) noexcept {
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

struct R0AgariCertOutcome {
    int forced_action = -1;  // kActionTsumo or kActionRon on CertTop, else -1
    bool forbid_tsumo = false;  // true on Tsumo-only CertBottom with live_wall > 0
};

R0AgariCertOutcome evaluate_agari_cert(
    const mahcu::State& root_state,
    const mahcu::Tables& tables_view,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) noexcept {
    R0AgariCertOutcome out{};
    const bool can_tsumo = (root_state.legal_action_mask[mahcu::kActionTsumo] != 0U);
    const bool can_ron = (root_state.legal_action_mask[mahcu::kActionRon] != 0U);
    if (!can_tsumo && !can_ron) {
        return out;
    }
    V72OorasuState oo{};
    float rows4[4]{};
    float cols37[37]{};
    const ScopedActiveAgariRuleConfig rc_guard(rules);
    v72_extract_public_search_state(root_state, tables_view, oo, rows4, cols37);
    if (can_tsumo && oo.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
        out.forced_action = mahcu::kActionTsumo;
        return out;
    }
    if (can_ron && oo.ron_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
        out.forced_action = mahcu::kActionRon;
        return out;
    }
    if (can_tsumo && oo.live_wall > 0U &&
        oo.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertBottom)) {
        out.forbid_tsumo = true;
    }
    return out;
}

// Lightweight B=1 policy-only runner used when search_rung <= 0 (and no override log), avoiding
// full Rung-1..5 multi-world search workspaces, rollout batches, and ponder thread allocation.
class Rung0Runner {
public:
    Rung0Runner() = default;

    ~Rung0Runner() {
        free_all();
    }

    Rung0Runner(const Rung0Runner&) = delete;
    Rung0Runner& operator=(const Rung0Runner&) = delete;
    Rung0Runner(Rung0Runner&&) = delete;
    Rung0Runner& operator=(Rung0Runner&&) = delete;

    void init(
        const V72ModelConfig& acfg,
        const mahcu::TableSet& tables,
        const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
    ) {
        free_all();
        try {
            tables_view_ = tables.view;
            rules_ = rules;
            mahcu::EngineConfig ecfg{};
            ecfg.fused_riichi = true;
            ecfg.rules = rules;
            batch_ = std::make_unique<mahcu::CudaBatch>(tables.view, ecfg, 1, 72701ULL, false);
            ws_.allocate(acfg, 1, kR0MaxAct, true);
            ck_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "mjai r0 stream");
            alloc_dev_zero(d_tok71_, 39U * 64U);
            alloc_dev_zero(d_tok72_, static_cast<std::size_t>(kV72PublicWireFloats));
            alloc_dev_zero(d_desc_d_, static_cast<std::size_t>(kR0MaxAct) * 16U);
            alloc_dev_zero(d_desc_c_, static_cast<std::size_t>(kR0MaxAct) * 16U);
            alloc_dev_zero(d_ev_, 72U);
            alloc_dev_zero(d_evl_, 1U);
            alloc_dev_zero(d_off1_, 1U);
            alloc_dev_zero(d_lc1_, 1U);
        } catch (...) {
            free_all();
            throw;
        }
    }

    void free_all() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamSynchronize(stream_);
        }
        ws_.free_all();
        batch_.reset();
        free_dev(d_tok71_);
        free_dev(d_tok72_);
        free_dev(d_desc_d_);
        free_dev(d_desc_c_);
        free_dev(d_ev_);
        free_dev(d_evl_);
        free_dev(d_off1_);
        free_dev(d_lc1_);
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    int infer_action(
        const mahcu::State& root_state,
        const V72ModelParams& actor,
        bool enable_agari_certified
    ) {
        const R0AgariCertOutcome cert = enable_agari_certified
            ? evaluate_agari_cert(root_state, tables_view_, rules_)
            : R0AgariCertOutcome{};
        if (cert.forced_action >= 0) {
            return cert.forced_action;
        }
        // Declare all host DMA staging buffers BEFORE the RAII stream-sync guard so exception
        // unwinding synchronizes stream_ before any stack buffer goes out of scope (zero async
        // UAF!).
        std::array<std::int8_t, static_cast<std::size_t>(kR0MaxAct) * 16U> h_desc_d{};
        std::array<std::int8_t, static_cast<std::size_t>(kR0MaxAct) * 16U> h_desc_c{};
        std::array<float, static_cast<std::size_t>(kR0MaxAct)> h_logits{};
        std::int32_t h_evl = 0;
        std::uint8_t lc_u8 = 1U;
        std::int32_t evlen = 0;

        struct ScopedR0StreamSync {
            cudaStream_t s = nullptr;
            bool active = true;

            ScopedR0StreamSync(cudaStream_t st_in, bool act_in) noexcept
                : s(st_in), active(act_in) {}

            ~ScopedR0StreamSync() noexcept {
                if (active && s != nullptr) {
                    (void)cudaStreamSynchronize(s);
                }
            }

            ScopedR0StreamSync(const ScopedR0StreamSync&) = delete;
            ScopedR0StreamSync& operator=(const ScopedR0StreamSync&) = delete;
            ScopedR0StreamSync(ScopedR0StreamSync&&) = delete;
            ScopedR0StreamSync& operator=(ScopedR0StreamSync&&) = delete;
        } stream_sync_guard{stream_, true};

        batch_->upload_state_broadcast_async(root_state, 1, stream_);
        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = d_tok71_;
        pv.desc_i8 = d_desc_d_;
        pv.tok_v72_pub_bf16 = d_tok72_;
        pv.events_u32 = actor.cfg.enable_event_gru ? d_ev_ : nullptr;
        pv.event_lens = actor.cfg.enable_event_gru ? d_evl_ : nullptr;
        batch_->encode_packet_v72_dense_async(pv, stream_);

        ck_cuda(
            cudaMemcpyAsync(
                h_desc_d.data(),
                d_desc_d_,
                h_desc_d.size(),
                cudaMemcpyDeviceToHost,
                stream_
            ),
            "mjai r0 desc d2h"
        );
        if (actor.cfg.enable_event_gru) {
            ck_cuda(
                cudaMemcpyAsync(&h_evl, d_evl_, sizeof(h_evl), cudaMemcpyDeviceToHost, stream_),
                "mjai r0 evl d2h"
            );
        }
        ck_cuda(cudaStreamSynchronize(stream_), "mjai r0 enc sync");

        int num_act = 0;
        for (int a = 0; a < kR0MaxAct; ++a) {
            const std::size_t src = static_cast<std::size_t>(a) * 16U;
            if (h_desc_d[src] >= 0) {
                const std::size_t dst = static_cast<std::size_t>(num_act) * 16U;
                std::memcpy(h_desc_c.data() + dst, h_desc_d.data() + src, 16U);
                ++num_act;
            }
        }
        num_act = std::max(1, num_act);
        lc_u8 = static_cast<std::uint8_t>(num_act);
        evlen = std::clamp(h_evl, 0, kV72MaxEvents);
        ck_cuda(
            cudaMemcpyAsync(
                d_desc_c_,
                h_desc_c.data(),
                static_cast<std::size_t>(num_act) * 16U,
                cudaMemcpyHostToDevice,
                stream_
            ),
            "mjai r0 desc_c h2d"
        );
        ck_cuda(
            cudaMemcpyAsync(d_lc1_, &lc_u8, sizeof(lc_u8), cudaMemcpyHostToDevice, stream_),
            "mjai r0 lc h2d"
        );
        if (actor.cfg.enable_event_gru && evlen > 0) {
            ck_cuda(
                cudaMemcpyAsync(d_evl_, &evlen, sizeof(evlen), cudaMemcpyHostToDevice, stream_),
                "mjai r0 evl h2d"
            );
        }

        V72ForwardInput fin{};
        fin.batch = 1;
        fin.total_cands = num_act;
        fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_tok72_);
        fin.desc_i8 = d_desc_c_;
        fin.offsets = d_off1_;
        fin.legal_count = d_lc1_;
        fin.events_u32 = (actor.cfg.enable_event_gru && evlen > 0) ? d_ev_ : nullptr;
        fin.event_lens = (actor.cfg.enable_event_gru && evlen > 0) ? d_evl_ : nullptr;
        fin.event_seq_len = (actor.cfg.enable_event_gru && evlen > 0) ? evlen : 0;
        fin.skip_value_head = true;
        fin.skip_belief_heads = true;
        V72ForwardOutput fout{};
        v72_model_forward(actor, ws_, fin, fout, false, stream_);
        if (fout.action_logits == nullptr) {
            throw std::runtime_error("mjai-serve-v72: null Rung-0 action logits");
        }

        ck_cuda(
            cudaMemcpyAsync(
                h_logits.data(),
                fout.action_logits,
                static_cast<std::size_t>(num_act) * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream_
            ),
            "mjai r0 logits d2h"
        );
        ck_cuda(cudaStreamSynchronize(stream_), "mjai r0 fwd sync");
        stream_sync_guard.active = false;
        int best_i = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int idx = 0; idx < num_act; ++idx) {
            const int cand_act = static_cast<int>(h_desc_c[static_cast<std::size_t>(idx) * 16U]);
            if (cert.forbid_tsumo && num_act >= 2 && cand_act == mahcu::kActionTsumo) {
                continue;
            }
            const float lv = h_logits[static_cast<std::size_t>(idx)];
            if (best_i < 0 || lv > best_v) {
                best_v = lv;
                best_i = idx;
            }
        }
        if (best_i < 0) {
            best_i = 0;
        }
        return static_cast<int>(h_desc_c[static_cast<std::size_t>(best_i) * 16U]);
    }

private:
    mahcu::Tables tables_view_{};
    mahcu::RuleConfig rules_{};
    std::unique_ptr<mahcu::CudaBatch> batch_;
    V72ModelWorkspace ws_;
    cudaStream_t stream_ = nullptr;
    std::uint16_t* d_tok71_ = nullptr;
    std::uint16_t* d_tok72_ = nullptr;
    std::int8_t* d_desc_d_ = nullptr;
    std::int8_t* d_desc_c_ = nullptr;
    std::uint32_t* d_ev_ = nullptr;
    std::int32_t* d_evl_ = nullptr;
    std::uint32_t* d_off1_ = nullptr;
    std::uint8_t* d_lc1_ = nullptr;
};

class MjaiV72Server {
public:
    explicit MjaiV72Server(ServeV72Options o, std::ostream& out_stream)
        : opt_(std::move(o)), out_(out_stream) {
        if (opt_.search_rung >= 1 && opt_.privq_ckpt.empty()) {
            throw std::invalid_argument(
                "mjai-serve-v72: --search-rung >= 1 requires --privq <ckpt> (or __synthetic__)"
            );
        }
        if (opt_.search_rung >= 2 && opt_.bnet_ckpt.empty()) {
            throw std::invalid_argument(
                "mjai-serve-v72: --search-rung >= 2 requires --bnet <ckpt> (or __synthetic__)"
            );
        }
        if (opt_.search_rung >= 4 && !opt_.search_ataraxos_core && opt_.fast_ckpt.empty()) {
            throw std::invalid_argument(
                "mjai-serve-v72: --search-rung >= 4 requires --fast <ckpt> (or __synthetic__)"
            );
        }
        if (opt_.rollout_lanes <= 0) {
            const int flat_lanes = opt_.search_ataraxos_core
                ? std::min(
                      512,
                      std::max(1, opt_.search_shortlist) * std::max(1, opt_.search_worlds)
                  )
                : 256;
            opt_.rollout_lanes = std::max({opt_.search_worlds, 256, flat_lanes});
        }
        std::string err;
        if (!mahcu::load_tables(opt_.assets_dir, tables_, err)) {
            throw std::runtime_error("mjai-serve-v72 load_tables: " + err);
        }
        acfg_ = v72_actor_config_from_name(opt_.arch);
        qcfg_ = v72_privq_config_from_names(opt_.privq_arch, opt_.arch);
        qcfg_.enable_dist_q_rank4 = opt_.dist_q_rank4;
        // Alias fcfg_ to acfg_ whenever --fast is omitted on Rung 1..3 (so --search-bayes-reweight
        // can evaluate opponent likelihoods with `actor` instead of silently skipping!) or under
        // --search-ataraxos-core.
        const bool omit_fast_use_actor =
            (opt_.search_rung < 4 || opt_.search_ataraxos_core) && opt_.fast_ckpt.empty();
        const bool same_fast_ckpt = !opt_.fast_ckpt.empty() && opt_.fast_ckpt == opt_.cand_ckpt;
        const bool alias_fast_to_actor =
            omit_fast_use_actor || (same_fast_ckpt && opt_.fast_ckpt != "__synthetic__");
        fcfg_ = alias_fast_to_actor
            ? acfg_
            : v72_fast_config_from_names(opt_.fast_arch, acfg_, same_fast_ckpt);
        bcfg_.enc_width = acfg_.width;

        actor_.allocate_and_init(acfg_, opt_.seed + 1ULL, false);
        if (opt_.cand_ckpt != "__synthetic__") {
            actor_.load_safetensors(opt_.cand_ckpt, false);
        }
        if (opt_.search_rung >= 1 && !opt_.privq_ckpt.empty()) {
            privq_ = std::make_unique<V72ModelParams>();
            privq_->allocate_and_init(qcfg_, opt_.seed + 2ULL, false);
            if (opt_.privq_ckpt != "__synthetic__") {
                privq_->load_safetensors(opt_.privq_ckpt, false);
                if (!opt_.privq_fact_a_explicit &&
                    detect_safetensors_privq_fact_a(opt_.privq_ckpt)) {
                    opt_.privq_factorization_a = true;
                }
            }
            if (!opt_.privq_fact_a_explicit && model_cfg_has_fact_a_cli(privq_.get())) {
                opt_.privq_factorization_a = true;
            }
        }
        if (opt_.search_rung >= 2 && !opt_.bnet_ckpt.empty()) {
            bnet_ = std::make_unique<BNetV72Params>();
            bnet_->allocate_and_init(bcfg_, opt_.seed + 3ULL);
            if (opt_.bnet_ckpt != "__synthetic__") {
                bnet_->load_safetensors(opt_.bnet_ckpt);
            }
        }
        const bool need_fast_model =
            opt_.search_rung >= 4 || (opt_.search_bayes_reweight && !opt_.fast_ckpt.empty());
        if (need_fast_model) {
            if (alias_fast_to_actor) {
                fast_ptr_ = &actor_;
            } else if (!opt_.fast_ckpt.empty()) {
                fast_ = std::make_unique<V72ModelParams>();
                fast_->allocate_and_init(fcfg_, opt_.seed + 4ULL, false);
                if (opt_.fast_ckpt != "__synthetic__") {
                    fast_->load_safetensors(opt_.fast_ckpt, false);
                }
                fast_ptr_ = fast_.get();
            }
        }
        if (!opt_.override_log_path.empty()) {
            override_log_.open(opt_.override_log_path, std::ios::out | std::ios::app);
            if (!override_log_.is_open()) {
                throw std::runtime_error(
                    "mjai-serve-v72: failed to open --override-log " + opt_.override_log_path
                );
            }
        }

        use_r0_fast_ = (opt_.search_rung <= 0) && opt_.override_log_path.empty();
        if (use_r0_fast_) {
            r0_.init(acfg_, tables_, opt_.rules);
        } else {
            const int init_max_worlds = std::max(
                {1,
                 opt_.search_bayes_reweight ? (2 * opt_.search_worlds) : opt_.search_worlds,
                 opt_.screen_worlds}
            );
            ponder_.init(
                acfg_,
                qcfg_,
                bcfg_,
                fcfg_,
                tables_,
                init_max_worlds,
                std::max({1, opt_.rollout_lanes, 2 * opt_.confirm_worlds})
            );
        }
        session_ = h3_mjai_session_new_v71(opt_.assets_dir.c_str());
        if (session_ == nullptr) {
            throw std::runtime_error(h3_bc_last_error());
        }
    }

    ~MjaiV72Server() {
        if (use_r0_fast_) {
            r0_.free_all();
        } else {
            ponder_.shutdown();
        }
        if (session_ != nullptr) {
            h3_mjai_session_free(session_);
            session_ = nullptr;
        }
    }

    MjaiV72Server(const MjaiV72Server&) = delete;
    MjaiV72Server& operator=(const MjaiV72Server&) = delete;
    MjaiV72Server(MjaiV72Server&&) = delete;
    MjaiV72Server& operator=(MjaiV72Server&&) = delete;

    bool handle_line(std::string_view line) {
        const ScopedActiveAgariRuleConfig rc_guard(opt_.rules);
        JsonCursor c{line, 0U};
        std::string op;
        std::uint32_t slot = kUnsetSlot;
        std::uint8_t pid = kUnsetSeat;
        std::string ev;
        std::string top_req_id;
        int ponder_steps = 1;
        int ack_elapsed_ms = -1;
        int ack_bank_consumed_ms = -1;
        int ack_bank_ms = -1;
        std::vector<std::uint8_t> pids;
        std::vector<StateReqV72> states;
        c.list('{', '}', [&] {
            const std::string k = c.str();
            c.expect(':');
            if (k == "op") {
                op = c.str();
            } else if (k == "index" || k == "slot" || k == "game_index") {
                slot = static_cast<std::uint32_t>(c.u64(kMaxSlot));
            } else if (k == "player_id") {
                pid = static_cast<std::uint8_t>(c.u64(3ULL));
            } else if (k == "request_id") {
                c.ws();
                top_req_id = (c.pos < c.sv.size() && c.sv[c.pos] == '"')
                    ? c.str()
                    : std::string(c.skip_val());
            } else if (k == "elapsed_ms") {
                ack_elapsed_ms = static_cast<int>(c.u64(600000ULL));
            } else if (k == "bank_consumed_ms") {
                ack_bank_consumed_ms = static_cast<int>(c.u64(600000ULL));
            } else if (k == "bank_ms") {
                ack_bank_ms =
                    static_cast<int>(std::max<std::int64_t>(0, c.i64(-600000LL, 600000LL)));
            } else if (k == "events" || k == "events_delta") {
                c.ws();
                ev = (c.pos < c.sv.size() && c.sv[c.pos] == '"') ? c.str()
                                                                 : std::string(c.skip_val());
            } else if (k == "mcmc_steps" || k == "ponder_steps") {
                ponder_steps = static_cast<int>(c.u64(64ULL));
            } else if (k == "player_ids") {
                c.list('[', ']', [&] {
                    pids.push_back(static_cast<std::uint8_t>(c.u64(3ULL)));
                });
            } else if (k == "states") {
                c.list('[', ']', [&] {
                    states.push_back(parse_state_req(c));
                });
            } else {
                (void)c.skip_val();
            }
        });

        if (op == "quit") {
            return false;
        }
        if (op == "action_ack") {
            // Track observed round-trip overhead so reserve_ms adapts safely to network/queue lag!
            if (ack_elapsed_ms >= 0 && last_local_ms_ >= 0.0) {
                const double obs_overhead =
                    std::max(0.0, static_cast<double>(ack_elapsed_ms) - last_local_ms_);
                const double target_res = std::clamp(1.5 * obs_overhead + 150.0, 200.0, 1000.0);
                reserve_ms_ = 0.8 * reserve_ms_ + 0.2 * target_res;
            }
            if (ack_bank_ms >= 0) {
                last_bank_ms_ = ack_bank_ms;
            }
            (void)ack_bank_consumed_ms;
            write_line(
                out_,
                R"({"ok":true,"reserve_ms":)" + std::to_string(std::lround(reserve_ms_)) + "}"
            );
            return true;
        }
        if (op == "feed" || op == "ponder") {
            if (slot == kUnsetSlot) {
                throw std::runtime_error(op + " requires slot");
            }
            if (pid < 4U && (slot >= slots_.size() || slots_[slot] != pid)) {
                reset_slot(slot, pid);
            }
            if (!ev.empty() && h3_mjai_session_feed(session_, slot, ev.data(), ev.size()) != 0) {
                throw std::runtime_error(h3_bc_last_error());
            }
            int sweeps = 0;
            if (slot < slots_.size() && slots_[slot] < 4U) {
                if (ev.contains("\"start_kyoku\"")) {
                    slot_pon_hist_[slot].reset();
                }
                H3MjaiPublicState pub{};
                if (h3_mjai_session_public_state(session_, slot, &pub) == 0 && pub.valid != 0U) {
                    slot_pon_hist_[slot].observe_pub(pub);
                    if (opt_.search_rung >= 5) {
                        const mahcu::State mst = mahcu_state_from_mjai_public_v72(
                            pub,
                            tables_.view,
                            &slot_pon_hist_[slot],
                            opt_.rules
                        );
                        const auto pcfg = make_ponder_cfg();
                        if (op == "ponder") {
                            sweeps = ponder_.ponder_sync_budget(
                                mst,
                                static_cast<int>(slots_[slot]),
                                actor_,
                                privq_.get(),
                                bnet_.get(),
                                fast_ptr_,
                                pcfg,
                                std::max(1, ponder_steps)
                            );
                        } else {
                            ponder_.start_ponder_async(
                                mst,
                                static_cast<int>(slots_[slot]),
                                &actor_,
                                privq_.get(),
                                bnet_.get(),
                                fast_ptr_,
                                pcfg
                            );
                        }
                    }
                }
            }
            write_line(out_, R"({"ok":true,"sweeps":)" + std::to_string(sweeps) + "}");
            return true;
        }
        if (op == "react_batch") {
            handle_react_batch(states, top_req_id);
            return true;
        }
        if (op == "set_player_ids") {
            if (pids.size() > static_cast<std::size_t>(kMaxSlot) + 1U) {
                throw std::runtime_error("mjai-serve-v72: set_player_ids exceeds kMaxSlot");
            }
            slots_.assign(pids.size(), kUnsetSeat);
            slot_pon_hist_.assign(pids.size(), SlotPonHist{});
            for (std::size_t i = 0U; i < pids.size(); ++i) {
                reset_slot(static_cast<std::uint32_t>(i), pids[i]);
            }
        } else if (op == "start_game" || op == "end_game") {
            if (slot == kUnsetSlot) {
                throw std::runtime_error(op + " requires slot");
            }
            if (pid == kUnsetSeat && static_cast<std::size_t>(slot) < slots_.size()) {
                pid = slots_[static_cast<std::size_t>(slot)];
            }
            if (pid < 4U) {
                reset_slot(slot, pid);
            }
            last_bank_ms_ = 15000;
            if (!use_r0_fast_) {
                ponder_.clear_cache();
            }
        } else if (op == "end_kyoku") {
            if (slot != kUnsetSlot && static_cast<std::size_t>(slot) < slot_pon_hist_.size()) {
                slot_pon_hist_[static_cast<std::size_t>(slot)].reset();
            } else {
                for (auto& h : slot_pon_hist_) {
                    h.reset();
                }
            }
            last_bank_ms_ = 15000;
            if (!use_r0_fast_) {
                ponder_.clear_cache();
            }
        } else {
            throw std::runtime_error("mjai-serve-v72 unknown op: " + op);
        }
        write_line(out_, "{\"ok\":true}");
        return true;
    }

private:
    void handle_react_batch(const std::vector<StateReqV72>& states, const std::string& top_req_id) {
        const auto t_req0 = std::chrono::steady_clock::now();
        std::string reply = R"({"reactions":[)";
        std::string req_ids_json;
        bool any_req_id = false;
        std::array<char, 256U> buf{};
        auto fmt_req_id = [](const std::string& rid) -> std::string {
            if (rid.empty()) {
                return "\"\"";
            }
            bool all_digits = true;
            for (const char ch : rid) {
                if (ch < '0' || ch > '9') {
                    all_digits = false;
                    break;
                }
            }
            // RFC-8259: bare JSON integers cannot have leading zeroes (except "0").
            const bool unquoted_num = (rid == "0") || (!rid.empty() && rid[0] != '0' && all_digits);
            return unquoted_num ? rid : json_escape(rid);
        };
        for (std::size_t i = 0U; i < states.size(); ++i) {
            const auto& st = states[i];
            if (!st.request_id.empty()) {
                any_req_id = true;
            }
            req_ids_json += (i > 0U ? "," : "") + fmt_req_id(st.request_id);
            if (st.slot == kUnsetSlot || st.player_id >= 4U) {
                throw std::runtime_error("react_batch missing slot/player_id");
            }
            if (st.slot >= slots_.size() || slots_[st.slot] != st.player_id) {
                reset_slot(st.slot, st.player_id);
            }
            if (st.ev.contains("\"start_kyoku\"")) {
                slot_pon_hist_[st.slot].reset();
            }
            std::uint8_t lc = 0U;
            if (h3_mjai_session_encode(
                    session_,
                    st.slot,
                    st.ev.empty() ? "" : st.ev.data(),
                    st.ev.size(),
                    tok_buf_.data(),
                    act_buf_.data(),
                    125U,
                    &lc,
                    aid_buf_.data()
                ) != 0) {
                throw std::runtime_error(h3_bc_last_error());
            }
            if (lc == 0U) {
                throw std::runtime_error("mjai-serve-v72: zero legal actions");
            }
            // Observe public state & Pon history BEFORE the lc > 1 early return so forced
            // single-legal-action turns never miss a Pon -> Kakan transition in slot_pon_hist_.
            H3MjaiPublicState pub{};
            const bool have_pub =
                (h3_mjai_session_public_state(session_, st.slot, &pub) == 0 && pub.valid != 0U);
            if (have_pub) {
                slot_pon_hist_[st.slot].observe_pub(pub);
            }
            std::uint8_t aid = aid_buf_[0];
            if (lc > 1U) {
                if (!have_pub) {
                    throw std::runtime_error("mjai-serve-v72: public_state unavailable");
                }
                const mahcu::State mst = mahcu_state_from_mjai_public_v72(
                    pub,
                    tables_.view,
                    &slot_pon_hist_[st.slot],
                    opt_.rules
                );
                int best_mahcu_action = 0;
                if (use_r0_fast_) {
                    best_mahcu_action = r0_.infer_action(mst, actor_, opt_.agari_certified);
                } else {
                    const auto pcfg = make_ponder_cfg(&st.clock, mst.round.round >= 7);
                    const auto sr = ponder_.search_or_hit(
                        mst,
                        actor_,
                        privq_.get(),
                        bnet_.get(),
                        fast_ptr_,
                        pcfg,
                        nullptr
                    );
                    if (override_log_.is_open()) {
                        override_log_ << format_override_log_jsonl(sr, st.slot, turn_seq_) << '\n';
                        override_log_.flush();
                    }
                    best_mahcu_action = sr.base.best_mahcu_action;
                }
                const auto cand_aid =
                    static_cast<std::uint8_t>(std::clamp(best_mahcu_action, 0, 124));
                bool found = false;
                for (std::uint8_t k = 0U; k < lc; ++k) {
                    if (aid_buf_[k] == cand_aid) {
                        found = true;
                        break;
                    }
                }
                aid = found ? cand_aid : aid_buf_[0];
            }
            std::size_t len = 0U;
            if (h3_mjai_session_format_action(
                    session_,
                    st.slot,
                    aid,
                    buf.data(),
                    buf.size(),
                    &len
                ) != 0) {
                throw std::runtime_error(h3_bc_last_error());
            }
            reply += (i > 0U ? "," : "") + json_escape(std::string_view(buf.data(), len));
        }
        last_local_ms_ =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req0)
                .count();
        reply += ']';
        if (any_req_id) {
            reply += ",\"request_ids\":[" + req_ids_json + ']';
        }
        if (!top_req_id.empty()) {
            reply += ",\"request_id\":" + fmt_req_id(top_req_id);
        }
        write_line(out_, reply + '}');
    }

    void reset_slot(std::uint32_t slot, std::uint8_t pid) {
        if (static_cast<std::size_t>(slot) >= slots_.size()) {
            slots_.resize(static_cast<std::size_t>(slot) + 1U, kUnsetSeat);
        }
        if (static_cast<std::size_t>(slot) >= slot_pon_hist_.size()) {
            slot_pon_hist_.resize(static_cast<std::size_t>(slot) + 1U);
        }
        if (h3_mjai_session_reset_game(session_, slot, pid) != 0) {
            throw std::runtime_error(h3_bc_last_error());
        }
        slots_[slot] = pid;
        slot_pon_hist_[slot].reset();
    }

    V72PonderConfig make_ponder_cfg(
        const RiichiDevClockV72* clk = nullptr,
        bool is_oorasu = false
    ) {
        V72PonderConfig pcfg{};
        pcfg.rules = opt_.rules;
        int eff_r = std::clamp(opt_.search_rung, 0, 4);
        int eff_w = opt_.search_worlds;
        int eff_screen = opt_.screen_worlds;
        int eff_confirm = opt_.confirm_worlds;
        bool eff_portfolio = opt_.policy_portfolio;

        // Bank-aware RiichiDev clock budget allocator (3s grace + 15s bank, Frontier §5.1):
        //   D_work = max(0, min(5000, deadline_ms, grace_ms + bank_ms) - reserve_ms)
        if (opt_.bank_aware || (clk != nullptr && clk->present)) {
            const int grace = (clk != nullptr && clk->present) ? clk->grace_ms : 3000;
            const int bank = (clk != nullptr && clk->present) ? clk->bank_ms : last_bank_ms_;
            const int dl = (clk != nullptr && clk->present) ? clk->deadline_ms : (grace + bank);
            const int d_work = std::max(
                0,
                std::min({5000, dl, grace + bank}) - static_cast<int>(std::lround(reserve_ms_))
            );
            if (d_work < 60) {
                eff_r = 0;  // Emergency Rung-0 (<2 ms) guarantees zero timeouts!
                eff_screen = 0;
                eff_confirm = 0;
                eff_portfolio = false;
            } else if (d_work < 400) {
                eff_r = std::min(eff_r, 2);
                eff_w = std::min(eff_w, 64);
                eff_screen = 0;
                eff_confirm = 0;
                eff_portfolio = false;
            } else if ((!is_oorasu && bank < 5000) || (is_oorasu && bank < 1500)) {
                // Conserve low bank for Oorasu / high-stakes decisions; stay well inside 3s grace.
                eff_confirm = 0;
                eff_portfolio = false;
            }
        }

        if (opt_.search_ataraxos_core) {
            v72_apply_ataraxos_core_defaults(pcfg.search);
        }
        pcfg.search.rung = static_cast<V72Rung>(eff_r);
        pcfg.search.num_worlds = eff_w;
        pcfg.search.init_shortlist = opt_.search_shortlist;
        pcfg.search.rollout_depth = opt_.search_depth;
        pcfg.search.rollout_to_kyoku_end = opt_.search_kyoku_end;
        pcfg.search.max_rollout_lanes = opt_.rollout_lanes;
        pcfg.search.tau = opt_.search_tau;
        pcfg.search.oorasu_tau = opt_.search_oorasu_tau;
        pcfg.search.dealin_blend = opt_.search_dealin_blend;
        pcfg.search.voi_skip_prob = opt_.search_voi_skip;
        pcfg.search.use_sparta_guard = opt_.search_sparta_guard;
        pcfg.search.sparta_z = opt_.search_sparta_z;
        pcfg.search.use_control_variate = opt_.search_control_variate;
        pcfg.search.uma_lambda = opt_.uma_lambda;
        pcfg.search.utility_mode = opt_.utility_mode;
        pcfg.search.screen_worlds = eff_screen;
        pcfg.search.confirm_worlds = eff_confirm;
        pcfg.search.enable_policy_portfolio = eff_portfolio;
        pcfg.search.privq_factorization_a = opt_.privq_factorization_a;
        pcfg.search.enable_agari_certified = opt_.agari_certified;
        pcfg.search.enable_bayes_reweight = opt_.search_bayes_reweight;
        pcfg.search.bayes_ess_floor = opt_.search_bayes_ess_floor;
        pcfg.search.bayes_eps_opp = opt_.search_bayes_eps_opp;
        pcfg.search.bayes_max_events = opt_.search_bayes_max_events;
        pcfg.search.rng_seed =
            opt_.seed ^ ((++turn_seq_) * static_cast<std::uint64_t>(0x9E3779B97F4A7C15ULL));
        pcfg.max_callable_candidates = opt_.ponder_max_calls;
        pcfg.max_draw_candidates = opt_.ponder_max_draws;
        pcfg.enable_background_thread = (opt_.search_rung >= 5);
        return pcfg;
    }

    ServeV72Options opt_;
    std::ostream& out_;
    mahcu::TableSet tables_{};
    V72ModelConfig acfg_{};
    V72ModelConfig qcfg_{};
    V72ModelConfig fcfg_{};
    BNetV72Config bcfg_{};
    V72ModelParams actor_;
    std::unique_ptr<V72ModelParams> privq_;
    std::unique_ptr<BNetV72Params> bnet_;
    std::unique_ptr<V72ModelParams> fast_;
    const V72ModelParams* fast_ptr_ = nullptr;
    std::ofstream override_log_;
    bool use_r0_fast_ = false;
    V72PonderEngine ponder_;
    Rung0Runner r0_;
    H3MjaiSession* session_ = nullptr;
    std::vector<std::uint8_t> slots_;
    std::vector<SlotPonHist> slot_pon_hist_;
    std::array<std::uint16_t, 39U * 64U> tok_buf_{};
    std::array<std::int8_t, 125U * 16U> act_buf_{};
    std::array<std::uint8_t, 125U> aid_buf_{};
    std::uint64_t turn_seq_ = 0ULL;
    double reserve_ms_ = 300.0;
    double last_local_ms_ = -1.0;
    int last_bank_ms_ = 15000;
};

#endif

}  // namespace

int run_mjai_serve_v72_io(
    const std::vector<std::string>& args,
    std::istream& in,
    std::ostream& out
) {
    const auto opt = parse_serve_v72_options(args);
    if (opt.cand_ckpt == "__help__") {
        return 0;
    }
    v72_select_gpu_target_by_name(opt.gpu_target);
#ifndef HYDRA3_HAS_BC_RUST
    (void)in;
    (void)out;
    throw std::runtime_error("hydra3 mjai-serve-v72 requires HYDRA3_HAS_BC_RUST");
#else
    MjaiV72Server srv(opt, out);
    std::string line;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        try {
            if (!srv.handle_line(line)) {
                return 0;
            }
        } catch (const std::exception& ex) {
            write_line(out, "{\"error\":" + json_escape(ex.what()) + "}");
            return 1;
        }
    }
    return 0;
#endif
}

int cmd_mjai_serve_v72(const std::vector<std::string>& args) {
    return run_mjai_serve_v72_io(args, std::cin, std::cout);
}

}  // namespace hydra3::v72
