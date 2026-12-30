#pragma once

#include <array>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iosfwd>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_ponder.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v72::mjai_v72_detail {

inline constexpr std::uint8_t kUnsetSeat = 255U;
inline constexpr std::uint32_t kUnsetSlot = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::uint64_t kMaxSlot = 4096ULL;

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

void apply_ataraxos_core_to_options(ServeV72Options& opt) noexcept;
void print_serve_v72_usage();
ServeV72Options parse_serve_v72_options(const std::vector<std::string>& args);

struct JsonCursor {
    std::string_view sv;
    std::size_t pos = 0U;

    void ws();
    void expect(char ch);
    std::string str();
    std::uint64_t u64(std::uint64_t hi);
    std::int64_t i64(std::int64_t lo, std::int64_t hi);
    std::string_view skip_val();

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

RiichiDevClockV72 parse_time_obj(JsonCursor& c);
StateReqV72 parse_state_req(JsonCursor& c);

std::string json_escape(std::string_view s);
void write_line(std::ostream& out, std::string_view s);
std::string format_override_log_jsonl(
    const V72SearchR34Result& sr,
    std::uint32_t slot,
    std::uint64_t turn_seq
);

#ifdef HYDRA3_HAS_BC_RUST

struct SlotPonHist {
    std::uint16_t pon_pos[4][34];
    std::uint8_t pon_has_red[4][34];  // 0=black-5/no-red hand pon, 1=hand red-5 pon, 2=unseen

    SlotPonHist();
    void reset() noexcept;
    void observe_pub(const H3MjaiPublicState& pub) noexcept;
};

std::uint16_t find_kakan_pon_pos(
    const H3MjaiPublicState& pub,
    const SlotPonHist* pon_hist_opt,
    int p,
    int m
) noexcept;

bool detect_safetensors_privq_fact_a(const std::string& path) noexcept;

mahcu::State mahcu_state_from_mjai_public_v72(
    const H3MjaiPublicState& pub,
    const mahcu::Tables& tables,
    const SlotPonHist* pon_hist_opt = nullptr,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) noexcept;

class Rung0Runner {
public:
    Rung0Runner() = default;
    ~Rung0Runner();

    Rung0Runner(const Rung0Runner&) = delete;
    Rung0Runner& operator=(const Rung0Runner&) = delete;
    Rung0Runner(Rung0Runner&&) = delete;
    Rung0Runner& operator=(Rung0Runner&&) = delete;

    void init(
        const V72ModelConfig& acfg,
        const mahcu::TableSet& tables,
        const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
    );
    void free_all() noexcept;
    int infer_action(
        const mahcu::State& root_state,
        const V72ModelParams& actor,
        bool enable_agari_certified
    );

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
    explicit MjaiV72Server(ServeV72Options o, std::ostream& out_stream);
    ~MjaiV72Server();

    MjaiV72Server(const MjaiV72Server&) = delete;
    MjaiV72Server& operator=(const MjaiV72Server&) = delete;
    MjaiV72Server(MjaiV72Server&&) = delete;
    MjaiV72Server& operator=(MjaiV72Server&&) = delete;

    bool handle_line(std::string_view line);

private:
    void handle_react_batch(const std::vector<StateReqV72>& states, const std::string& top_req_id);
    void reset_slot(std::uint32_t slot, std::uint8_t pid);
    V72PonderConfig make_ponder_cfg(const RiichiDevClockV72* clk = nullptr, bool is_oorasu = false);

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

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace hydra3::v72::mjai_v72_detail
