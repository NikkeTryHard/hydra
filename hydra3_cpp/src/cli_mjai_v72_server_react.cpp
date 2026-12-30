#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli_mjai_v72_internal.hpp"
#include "hydra3/v71/mjai_rung1_bridge.hpp"

namespace hydra3::v72::mjai_v72_detail {

#ifdef HYDRA3_HAS_BC_RUST

void MjaiV72Server::handle_react_batch(
    const std::vector<StateReqV72>& states,
    const std::string& top_req_id
) {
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
            const auto cand_aid = static_cast<std::uint8_t>(std::clamp(best_mahcu_action, 0, 124));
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
        if (h3_mjai_session_format_action(session_, st.slot, aid, buf.data(), buf.size(), &len) !=
            0) {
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

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace hydra3::v72::mjai_v72_detail
