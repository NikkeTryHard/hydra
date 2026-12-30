#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "cli_mjai_v72_internal.hpp"

namespace hydra3::v72::mjai_v72_detail {

void JsonCursor::ws() {
    while (pos < sv.size() && std::isspace(static_cast<unsigned char>(sv[pos])) != 0) {
        ++pos;
    }
}

void JsonCursor::expect(char ch) {
    ws();
    if (pos >= sv.size() || sv[pos] != ch) {
        throw std::runtime_error(std::string("mjai-serve-v72 json expected ") + ch);
    }
    ++pos;
}

std::string JsonCursor::str() {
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

std::uint64_t JsonCursor::u64(std::uint64_t hi) {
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

std::int64_t JsonCursor::i64(std::int64_t lo, std::int64_t hi) {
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

std::string_view JsonCursor::skip_val() {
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

}  // namespace hydra3::v72::mjai_v72_detail
