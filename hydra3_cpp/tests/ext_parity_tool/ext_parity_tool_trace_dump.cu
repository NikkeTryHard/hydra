#include "ext_parity_tool_support.hpp"

void emit_start_kyoku_json(std::ostream& out, const State& s) {
    static constexpr const char* kWinds[4] = {"E", "S", "W", "N"};
    const int rw = clamp_int(static_cast<int>(s.round.round) / 4, 0, 3);
    const int ky = (static_cast<int>(s.round.round) % 4) + 1;
    out << "{\"type\":\"start_kyoku\",\"bakaze\":\"" << kWinds[rw] << "\",\"dora_marker\":\""
        << tile37_mjai(s.round.dora_indicators[0]) << "\",\"kyoku\":" << ky
        << ",\"honba\":" << s.round.honba << ",\"kyotaku\":" << static_cast<int>(s.round.kyotaku)
        << ",\"oya\":" << static_cast<int>(s.round.dealer) << ",\"scores\":["
        << (s.round.score[0] * 100) << "," << (s.round.score[1] * 100) << ","
        << (s.round.score[2] * 100) << "," << (s.round.score[3] * 100) << "],\"tehais\":[";
    for (int p = 0; p < 4; ++p) {
        if (p > 0)
            out << ",";
        out << "[";
        int cnt[37];
        for (int t = 0; t < 37; ++t)
            cnt[t] = static_cast<int>(s.players.hand_with_red[p][t]);
        if (p == static_cast<int>(s.round.dealer) && s.round.last_draw >= 0 &&
            s.round.last_draw < 37) {
            cnt[s.round.last_draw] -= 1;
        }
        bool first = true;
        for (int t = 0; t < 34; ++t) {
            int red_t = -1;
            if (t == 4)
                red_t = 34;
            else if (t == 13)
                red_t = 35;
            else if (t == 22)
                red_t = 36;
            if (red_t >= 0) {
                for (int k = 0; k < cnt[red_t]; ++k) {
                    if (!first)
                        out << ",";
                    out << "\"" << tile37_mjai(red_t) << "\"";
                    first = false;
                }
            }
            for (int k = 0; k < cnt[t]; ++k) {
                if (!first)
                    out << ",";
                out << "\"" << tile37_mjai(t) << "\"";
                first = false;
            }
        }
        out << "]";
    }
    out << "]}\n";
    if (s.round.last_draw >= 0) {
        out << "{\"type\":\"tsumo\",\"actor\":" << static_cast<int>(s.round.dealer) << ",\"pai\":\""
            << tile37_mjai(s.round.last_draw) << "\"}\n";
    }
}

struct TraceDecHeader {
    std::int32_t game_id;
    std::int32_t event_idx;  // 1-based count of MJAI lines emitted BEFORE this decision
    std::int32_t actor;
    std::int32_t mortal_act;
    std::int32_t eps_act;
    std::int32_t last_draw;
    std::int32_t target;
    std::uint32_t em0;
    std::uint32_t em1;
    std::uint32_t em2;
};

int run_dump_mahcu_trace(
    const std::string& assets_dir,
    const std::string& mortal_w,
    const std::string& eps_w,
    const std::string& prec_s,
    int n_games,
    int max_decisions,
    const std::string& out_prefix
) {
    TableSet ts{};
    std::string err;
    if (!load_tables(assets_dir, ts, err)) {
        throw std::runtime_error("load_tables failed: " + err);
    }
    EngineConfig ecfg{};
    ecfg.fused_riichi = true;

    MortalV4Config mcfg{};
    mcfg.weights_safetensors = mortal_w;
    mcfg.precision = (prec_s == "bf16")
        ? MortalPrecision::Bf16
        : ((prec_s == "tf32") ? MortalPrecision::Tf32 : MortalPrecision::Fp32);
    MortalV4GpuEngine mortal_eng(mcfg, 1);

    EpsilonPrismConfig pcfg{};
    pcfg.weights_bin = eps_w;
    pcfg.precision = (prec_s == "bf16")
        ? EpsilonPrecision::Bf16
        : ((prec_s == "tf32") ? EpsilonPrecision::Tf32 : EpsilonPrecision::Fp32);
    EpsilonPrismGpuEngine eps_eng(pcfg, 1);

    CudaBatch batch(ts.view, ecfg, 1, 777001ULL, false);

    CudaDevBuf<float> d_obs;
    CudaDevBuf<std::uint8_t> d_mask;
    CudaDevBuf<float> d_q;
    CudaDevBuf<std::int32_t> d_m_act;
    CudaDevBuf<std::int32_t> d_e_act;
    CudaDevBuf<std::int32_t> d_step_act;
    d_obs.alloc(1012U * 34U, "t d_obs");
    d_mask.alloc(46U, "t d_mask");
    d_q.alloc(46U, "t d_q");
    d_m_act.alloc(1U, "t d_m_act");
    d_e_act.alloc(1U, "t d_e_act");
    d_step_act.alloc(1U, "t d_step_act");

    std::vector<float> h_obs(1012U * 34U);
    std::vector<std::uint8_t> h_mask(46U);
    std::vector<float> h_q(46U);

    std::ofstream dec_out(out_prefix + "_decisions.bin", std::ios::binary);
    if (!dec_out) {
        throw std::runtime_error("failed to open " + out_prefix + "_decisions.bin for writing");
    }
    std::int32_t placeholder_n = 0;
    dec_out.write(reinterpret_cast<const char*>(&placeholder_n), sizeof(placeholder_n));

    int total_dec = 0;
    for (int gid = 0; gid < n_games && total_dec < max_decisions; ++gid) {
        State cur{};
        for (int tries = 0; tries < 64; ++tries) {
            const u64 seed = static_cast<u64>(910000) +
                static_cast<u64>(gid) * static_cast<u64>(131) +
                static_cast<u64>(tries) * static_cast<u64>(997);
            batch.reset_with_host_seeds(&seed);
            batch.download_states(&cur);
            if (cur.round.dealer == 0)
                break;
        }

        std::ofstream mjai_out(out_prefix + "_g" + std::to_string(gid) + ".jsonl");
        if (!mjai_out) {
            throw std::runtime_error(
                "failed to open " + out_prefix + "_g" + std::to_string(gid) + ".jsonl for writing"
            );
        }
        int ev_idx = 0;
        auto emit_line = [&](const std::string& line) {
            mjai_out << line << "\n";
            ++ev_idx;
        };
        emit_line("{\"type\":\"start_game\"}");
        {
            std::ostringstream oss;
            emit_start_kyoku_json(oss, cur);
            std::string line;
            std::istringstream iss(oss.str());
            while (std::getline(iss, line)) {
                if (!line.empty())
                    emit_line(line);
            }
        }

        int pending_riichi_actor = -1;
        int emitted_kan_doras = 0;
        // Track each player's open PON tiles so KAKAN can emit exact `consumed`!
        std::array<std::array<std::array<int, 3>, 34>, 4> pon_tiles{};
        for (int step = 0; step < 3000 && !cur.terminated && total_dec < max_decisions; ++step) {
            // Check legal actions
            int legal_cnt = 0;
            u32 em0 = 0U, em1 = 0U, em2 = 0U;
            for (int a = 0; a < kMaxActions; ++a) {
                if (cur.legal_action_mask[a] != 0U) {
                    ++legal_cnt;
                    if (a < 32)
                        em0 |= (1U << static_cast<u32>(a));
                    else if (a < 64)
                        em1 |= (1U << static_cast<u32>(a - 32));
                    else
                        em2 |= (1U << static_cast<u32>(a - 64));
                }
            }
            const bool is_dummy = (cur.legal_action_mask[kActionDummy] != 0U);
            int chosen_act = kActionDummy;
            if (!is_dummy) {
                mortal_eng
                    .encode_obs_from_batch_async(batch, d_obs.ptr, d_mask.ptr, false, nullptr);
                mortal_eng.forward_net_async(d_obs.ptr, d_mask.ptr, 1, d_q.ptr, nullptr, nullptr);
                mortal_eng.infer_batch_actions_async(batch, nullptr, d_m_act.ptr, nullptr);
                eps_eng.infer_batch_actions_async(batch, nullptr, d_e_act.ptr, nullptr);
                ck(cudaDeviceSynchronize(), "t sync");
                std::int32_t m_act = 0, e_act = 0;
                ck(cudaMemcpy(&m_act, d_m_act.ptr, sizeof(m_act), cudaMemcpyDeviceToHost), "d2h m");
                ck(cudaMemcpy(&e_act, d_e_act.ptr, sizeof(e_act), cudaMemcpyDeviceToHost), "d2h e");
                ck(cudaMemcpy(
                       h_obs.data(),
                       d_obs.ptr,
                       h_obs.size() * sizeof(float),
                       cudaMemcpyDeviceToHost
                   ),
                   "d2h obs");
                ck(cudaMemcpy(h_mask.data(), d_mask.ptr, 46U, cudaMemcpyDeviceToHost), "d2h mask");
                ck(cudaMemcpy(h_q.data(), d_q.ptr, 46U * sizeof(float), cudaMemcpyDeviceToHost),
                   "d2h q");

                // Record every genuine decision (legal_cnt >= 2, or riichi turn with choices)
                if (legal_cnt >= 2) {
                    TraceDecHeader hdr{};
                    hdr.game_id = gid;
                    hdr.event_idx = ev_idx;
                    hdr.actor = static_cast<std::int32_t>(cur.current_player);
                    hdr.mortal_act = m_act;
                    hdr.eps_act = e_act;
                    hdr.last_draw = static_cast<std::int32_t>(cur.round.last_draw);
                    hdr.target = static_cast<std::int32_t>(cur.round.target);
                    hdr.em0 = em0;
                    hdr.em1 = em1;
                    hdr.em2 = em2;
                    dec_out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
                    dec_out.write(
                        reinterpret_cast<const char*>(h_obs.data()),
                        static_cast<std::streamsize>(h_obs.size() * sizeof(float))
                    );
                    dec_out.write(reinterpret_cast<const char*>(h_mask.data()), 46);
                    dec_out.write(
                        reinterpret_cast<const char*>(h_q.data()),
                        static_cast<std::streamsize>(46U * sizeof(float))
                    );
                    ++total_dec;
                }
                // Alternate driving games with Mortal and Epsilon so trajectories cover both styles!
                chosen_act = ((gid & 1) == 0) ? m_act : e_act;
            }

            // Step mahcu
            const std::int32_t act_i32 = chosen_act;
            ck(cudaMemcpy(d_step_act.ptr, &act_i32, sizeof(act_i32), cudaMemcpyHostToDevice),
               "h2d act");
            batch.step_cohort_async(d_step_act.ptr, nullptr, true);
            ck(cudaDeviceSynchronize(), "t step sync");
            State nxt{};
            batch.download_states(&nxt);

            // Emit MJAI events corresponding to (cur, chosen_act) -> nxt
            const int p = static_cast<int>(cur.current_player);
            const bool kyoku_changed = nxt.terminated || (nxt.round.round != cur.round.round) ||
                (nxt.round.honba != cur.round.honba) ||
                (nxt.round.round_step < cur.round.round_step);

            if (!is_dummy) {
                if (is_fused_riichi_action(chosen_act)) {
                    emit_line("{\"type\":\"reach\",\"actor\":" + std::to_string(p) + "}");
                    const int d_act = fused_riichi_discard_action(chosen_act);
                    const bool is_tg = (d_act == kActionTsumogiri);
                    const int t37 = is_tg ? static_cast<int>(cur.round.last_draw) : d_act;
                    emit_line(
                        "{\"type\":\"dahai\",\"actor\":" + std::to_string(p) + ",\"pai\":\"" +
                        tile37_mjai(t37) + "\",\"tsumogiri\":" + (is_tg ? "true" : "false") + "}"
                    );
                    pending_riichi_actor = p;
                } else if (
                    (chosen_act >= 0 && chosen_act < kTileTypesWithRed) ||
                    chosen_act == kActionTsumogiri
                ) {
                    const bool is_tg = (chosen_act == kActionTsumogiri);
                    const int t37 = is_tg ? static_cast<int>(cur.round.last_draw) : chosen_act;
                    emit_line(
                        "{\"type\":\"dahai\",\"actor\":" + std::to_string(p) + ",\"pai\":\"" +
                        tile37_mjai(t37) + "\",\"tsumogiri\":" + (is_tg ? "true" : "false") + "}"
                    );
                } else if (is_chi_action(chosen_act)) {
                    if (pending_riichi_actor >= 0) {
                        emit_line(
                            "{\"type\":\"reach_accepted\",\"actor\":" +
                            std::to_string(pending_riichi_actor) + "}"
                        );
                        pending_riichi_actor = -1;
                    }
                    const int tgt = static_cast<int>(cur.round.target);
                    const int ci = chi_index(chosen_act);
                    const int lo = to_tile_type(tgt) - ci;
                    const bool use_r = is_red_chi_action(chosen_act);
                    int c[2] = {}, nc = 0;
                    for (int k = 0; k < 3; ++k) {
                        const int f = lo + k;
                        if (f == to_tile_type(tgt))
                            continue;
                        c[nc++] = (use_r && is_five_type(f)) ? to_red(f) : f;
                    }
                    emit_line(
                        "{\"type\":\"chi\",\"actor\":" + std::to_string(p) +
                        ",\"target\":" + std::to_string(static_cast<int>(cur.round.last_player)) +
                        ",\"pai\":\"" + tile37_mjai(tgt) + "\",\"consumed\":[\"" +
                        tile37_mjai(c[0]) + "\",\"" + tile37_mjai(c[1]) + "\"]}"
                    );
                } else if (chosen_act == kActionPon || chosen_act == kActionPonRed) {
                    if (pending_riichi_actor >= 0) {
                        emit_line(
                            "{\"type\":\"reach_accepted\",\"actor\":" +
                            std::to_string(pending_riichi_actor) + "}"
                        );
                        pending_riichi_actor = -1;
                    }
                    const int tgt = static_cast<int>(cur.round.target);
                    const int f = to_tile_type(tgt);
                    const bool use_r = (chosen_act == kActionPonRed);
                    const int c0 = use_r ? to_red(f) : f;
                    const int c1 = f;
                    pon_tiles[static_cast<std::size_t>(p)][static_cast<std::size_t>(f)] = {
                        tgt,
                        c0,
                        c1
                    };
                    emit_line(
                        "{\"type\":\"pon\",\"actor\":" + std::to_string(p) +
                        ",\"target\":" + std::to_string(static_cast<int>(cur.round.last_player)) +
                        ",\"pai\":\"" + tile37_mjai(tgt) + "\",\"consumed\":[\"" + tile37_mjai(c0) +
                        "\",\"" + tile37_mjai(c1) + "\"]}"
                    );
                } else if (chosen_act == kActionOpenKan) {
                    if (pending_riichi_actor >= 0) {
                        emit_line(
                            "{\"type\":\"reach_accepted\",\"actor\":" +
                            std::to_string(pending_riichi_actor) + "}"
                        );
                        pending_riichi_actor = -1;
                    }
                    const int tgt = static_cast<int>(cur.round.target);
                    const int f = to_tile_type(tgt);
                    const int c0 = (is_five_type(f) && !is_red_tile(tgt)) ? to_red(f) : f;
                    emit_line(
                        "{\"type\":\"daiminkan\",\"actor\":" + std::to_string(p) +
                        ",\"target\":" + std::to_string(static_cast<int>(cur.round.last_player)) +
                        ",\"pai\":\"" + tile37_mjai(tgt) + "\",\"consumed\":[\"" + tile37_mjai(c0) +
                        "\",\"" + tile37_mjai(f) + "\",\"" + tile37_mjai(f) + "\"]}"
                    );
                } else if (is_self_kan_action(chosen_act)) {
                    const int f = chosen_act - kTileTypesWithRed;
                    if (cur.players.pon[p][f] > 0U) {
                        const auto& pt =
                            pon_tiles[static_cast<std::size_t>(p)][static_cast<std::size_t>(f)];
                        const bool has_r =
                            is_five_type(f) && cur.players.hand_with_red[p][to_red(f)] > 0;
                        const int add_t = has_r ? to_red(f) : f;
                        emit_line(
                            "{\"type\":\"kakan\",\"actor\":" + std::to_string(p) + ",\"pai\":\"" +
                            tile37_mjai(add_t) + "\",\"consumed\":[\"" + tile37_mjai(pt[0]) +
                            "\",\"" + tile37_mjai(pt[1]) + "\",\"" + tile37_mjai(pt[2]) + "\"]}"
                        );
                    } else {
                        const int c0 = is_five_type(f) ? to_red(f) : f;
                        emit_line(
                            "{\"type\":\"ankan\",\"actor\":" + std::to_string(p) +
                            ",\"consumed\":[\"" + tile37_mjai(c0) + "\",\"" + tile37_mjai(f) +
                            "\",\"" + tile37_mjai(f) + "\",\"" + tile37_mjai(f) + "\"]}"
                        );
                    }
                }
            }

            if (kyoku_changed) {
                emit_line("{\"type\":\"end_kyoku\"}");
                pending_riichi_actor = -1;
                emitted_kan_doras = 0;
                if (!nxt.terminated) {
                    std::ostringstream oss;
                    emit_start_kyoku_json(oss, nxt);
                    std::string line;
                    std::istringstream iss(oss.str());
                    while (std::getline(iss, line)) {
                        if (!line.empty())
                            emit_line(line);
                    }
                }
            } else {
                // Same kyoku: check reach_accepted, new kan-dora (emitted once drew!), and new tsumo!
                const bool drew =
                    (nxt.round.next_deck_ix != cur.round.next_deck_ix ||
                     nxt.round.last_deck_ix != cur.round.last_deck_ix);
                if (pending_riichi_actor >= 0 && drew) {
                    emit_line(
                        "{\"type\":\"reach_accepted\",\"actor\":" +
                        std::to_string(pending_riichi_actor) + "}"
                    );
                    pending_riichi_actor = -1;
                }
                if (drew && nxt.round.n_kan_doras > emitted_kan_doras) {
                    for (int k = emitted_kan_doras + 1; k <= nxt.round.n_kan_doras; ++k) {
                        emit_line(
                            "{\"type\":\"dora\",\"dora_marker\":\"" +
                            tile37_mjai(nxt.round.dora_indicators[k]) + "\"}"
                        );
                    }
                    emitted_kan_doras = nxt.round.n_kan_doras;
                }
                if (drew && nxt.round.last_draw >= 0) {
                    emit_line(
                        "{\"type\":\"tsumo\",\"actor\":" +
                        std::to_string(static_cast<int>(nxt.current_player)) + ",\"pai\":\"" +
                        tile37_mjai(nxt.round.last_draw) + "\"}"
                    );
                }
            }
            cur = nxt;
        }
        emit_line("{\"type\":\"end_game\"}");
    }

    dec_out.seekp(0);
    const std::int32_t final_n = total_dec;
    dec_out.write(reinterpret_cast<const char*>(&final_n), sizeof(final_n));
    dec_out.close();

    std::cout << "DUMP_TRACE_OK decisions=" << total_dec << " prefix=" << out_prefix << "\n";
    return 0;
}
