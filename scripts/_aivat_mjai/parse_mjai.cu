#include "types.cuh"
#include "util.cuh"

namespace hydra3::aivat {

std::vector<std::string> read_gz_lines(const std::string& path) {
    gzFile f = gzopen(path.c_str(), "rb");
    if (!f) {
        throw std::runtime_error("gzopen failed: " + path);
    }
    std::vector<std::string> lines;
    lines.reserve(1400);
    std::string cur;
    char buf[16384];
    while (true) {
        const char* r = gzgets(f, buf, sizeof(buf));
        if (!r)
            break;
        cur.append(r);
        if (!cur.empty() && cur.back() == '\n') {
            cur.pop_back();
            if (!cur.empty() && cur.back() == '\r')
                cur.pop_back();
            if (!cur.empty())
                lines.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty())
        lines.push_back(std::move(cur));
    gzclose(f);
    return lines;
}

void GameCtx::run() {
    const auto lines = read_gz_lines(log_path);
    for (const auto& ln : lines) {
        const auto typ = json_get_str(ln, "type");
        if (typ == "start_kyoku") {
            on_start_kyoku(ln);
        } else if (typ == "tsumo" && in_kyoku) {
            on_tsumo(ln);
        } else if (typ == "reach" && in_kyoku) {
            on_reach(ln);
        } else if (typ == "dahai" && in_kyoku) {
            on_dahai(ln);
        } else if (typ == "reach_accepted" && in_kyoku) {
            on_reach_accepted(ln);
        } else if ((typ == "chi" || typ == "pon" || typ == "daiminkan") && in_kyoku) {
            on_call(typ, ln);
        } else if (typ == "ankan" && in_kyoku) {
            on_ankan(ln);
        } else if (typ == "kakan" && in_kyoku) {
            on_kakan(ln);
        } else if (typ == "dora" && in_kyoku) {
            on_dora(ln);
        } else if (typ == "hora" && in_kyoku) {
            on_hora(ln);
        } else if (typ == "ryukyoku" && in_kyoku) {
            on_ryukyoku(ln);
        } else if (typ == "end_kyoku") {
            on_end_kyoku();
        } else if (typ == "end_game") {
            on_end_game();
        }
    }

    // Final game scores & ranks: Tenhou/MahJax/RiichiEnv award any leftover kyotaku
    // on an abortive/exhaustive end_game to the top seat (preserving sum == 100,000).
    if (kyotaku > 0) {
        const int tot_sc = cur_scores[0] + cur_scores[1] + cur_scores[2] + cur_scores[3];
        if (tot_sc + kyotaku * 1000 == 100000) {
            const auto pre_rks = compute_ranks_from_scores(cur_scores);
            for (int p = 0; p < 4; ++p) {
                if (pre_rks[p] == 0) {
                    cur_scores[p] += kyotaku * 1000;
                    break;
                }
            }
            kyotaku = 0;
        }
    }
    const auto rks = compute_ranks_from_scores(cur_scores);
    rec.final_rank = rks[hero];
    rec.final_score = cur_scores[hero];
    ++rec.chal_style.total_games;
    rec.champ_style.total_games += 3;
    for (int p = 0; p < 4; ++p) {
        if (cur_scores[p] < 0) {
            if (p == hero)
                ++rec.chal_style.busted_games;
            else
                ++rec.champ_style.busted_games;
        }
    }
}

// Replays one complete MJAI log, computing exact Tier-0 AIVAT + Style Telemetry,
// and optionally queuing Tier-1 GPU PrivQCritic items into `jobs`.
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
) {
    GameCtx ctx(
        info,
        chunk_game_idx,
        tables,
        grp,
        collect_privq,
        k_deal,
        k_brick,
        rng_seed_base,
        rec,
        jobs
    );
    ctx.run();
}

}  // namespace hydra3::aivat
