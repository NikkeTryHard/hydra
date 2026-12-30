#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli_mjai_v72_internal.hpp"
#include "hydra3/v72/agari_order_certified.hpp"

namespace hydra3::v72::mjai_v72_detail {

#ifdef HYDRA3_HAS_BC_RUST

bool MjaiV72Server::handle_line(std::string_view line) {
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
            top_req_id =
                (c.pos < c.sv.size() && c.sv[c.pos] == '"') ? c.str() : std::string(c.skip_val());
        } else if (k == "elapsed_ms") {
            ack_elapsed_ms = static_cast<int>(c.u64(600000ULL));
        } else if (k == "bank_consumed_ms") {
            ack_bank_consumed_ms = static_cast<int>(c.u64(600000ULL));
        } else if (k == "bank_ms") {
            ack_bank_ms = static_cast<int>(std::max<std::int64_t>(0, c.i64(-600000LL, 600000LL)));
        } else if (k == "events" || k == "events_delta") {
            c.ws();
            ev = (c.pos < c.sv.size() && c.sv[c.pos] == '"') ? c.str() : std::string(c.skip_val());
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

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace hydra3::v72::mjai_v72_detail
