#include "types.cuh"

using namespace hydra3::aivat;

int main(int argc, char** argv) {
    try {
        std::string logs_dir;
        std::string direction = "1v3";
        std::string assets_dir = "/home/cachybtw/dev/hydra3/mahcu/assets";
        std::string grp_path = "/home/cachybtw/dev/hydra3/v7/v7.1/assets/grp_v71.bin";
        std::string privq_ckpt;
        std::string privq_arch = "14m";
        std::string out_csv;
        std::string out_style_json;
        int k_deal = 16;
        int k_brick = 2;
        int chunk_games = 64;
        int gpu_batch = 1024;
        bool self_test = false;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto need = [&]() -> std::string {
                if (i + 1 >= argc)
                    throw std::invalid_argument("missing arg for " + a);
                return argv[++i];
            };
            if (a == "--logs-dir")
                logs_dir = need();
            else if (a == "--direction")
                direction = need();
            else if (a == "--assets")
                assets_dir = need();
            else if (a == "--grp")
                grp_path = need();
            else if (a == "--privq")
                privq_ckpt = need();
            else if (a == "--privq-arch")
                privq_arch = need();
            else if (a == "--out-csv")
                out_csv = need();
            else if (a == "--out-style-json")
                out_style_json = need();
            else if (a == "--k-deal")
                k_deal = std::stoi(need());
            else if (a == "--k-brick")
                k_brick = std::stoi(need());
            else if (a == "--chunk-games")
                chunk_games = std::stoi(need());
            else if (a == "--gpu-batch")
                gpu_batch = std::stoi(need());
            else if (a == "--self-test")
                self_test = true;
            else
                throw std::invalid_argument("unknown arg: " + a);
        }

        if (self_test) {
            run_self_test();
            if (logs_dir.empty())
                return 0;
        }
        if (logs_dir.empty() || out_csv.empty()) {
            std::cerr << "Usage: aivat_mjai_scorer --logs-dir <dir> --out-csv <csv> [--privq "
                         "<ckpt>] [--self-test]\n";
            return 1;
        }

        mahcu::TableSet tables_owner{};
        std::string err;
        if (!mahcu::load_tables(assets_dir, tables_owner, err)) {
            throw std::runtime_error("load_tables failed: " + err);
        }
        hydra3::v71::V71GrpMarkovTable grp{};
        grp.load_h3grp1(grp_path);

        // Scan .json.gz files and parse {seed}_{key}_{a|b|c|d}.json.gz
        std::vector<LogFileInfo> files;
        for (const auto& ent : std::filesystem::directory_iterator(logs_dir)) {
            if (!ent.is_regular_file())
                continue;
            const std::string fn = ent.path().filename().string();
            if (fn.size() < 10U || fn.substr(fn.size() - 8U) != ".json.gz")
                continue;
            const std::string stem = fn.substr(0, fn.size() - 8U);  // {seed}_{key}_{split}
            const Sz u1 = stem.find('_');
            const Sz u2 = stem.rfind('_');
            if (u1 == std::string::npos || u2 == std::string::npos || u2 + 1U >= stem.size())
                continue;
            const int seed = std::stoi(stem.substr(0, u1));
            const char spc = stem[u2 + 1U];
            const int split =
                (spc == 'a') ? 0 : (spc == 'b' ? 1 : (spc == 'c' ? 2 : (spc == 'd' ? 3 : -1)));
            if (split < 0)
                continue;
            files.push_back({ent.path().string(), seed, split});
        }
        std::sort(files.begin(), files.end(), [](const LogFileInfo& a, const LogFileInfo& b) {
            return (a.seed != b.seed) ? (a.seed < b.seed) : (a.split < b.split);
        });
        std::cout << "[aivat] direction=" << direction << " files=" << files.size()
                  << " privq=" << (privq_ckpt.empty() ? "OFF(tier0-only)" : privq_ckpt) << "\n"
                  << std::flush;

        // Optional GPU PrivQCritic
        const bool use_privq = !privq_ckpt.empty();
        if (use_privq && k_brick <= 0) {
            throw std::invalid_argument("--k-brick must be > 0 when --privq is enabled");
        }
        std::unique_ptr<hydra3::v72::V72ModelParams> privq;
        std::unique_ptr<hydra3::v72::V72ModelWorkspace> ws;
        cudaStream_t stream = nullptr;
        if (use_privq) {
            auto q_cfg = hydra3::v72::v72_privq_config_from_names("auto", privq_arch);
            q_cfg.enable_dist_q_rank4 = true;
            privq = std::make_unique<hydra3::v72::V72ModelParams>();
            privq->allocate_and_init(q_cfg, 72999ULL, false);
            privq->load_safetensors(privq_ckpt, false);
            ws = std::make_unique<hydra3::v72::V72ModelWorkspace>();
            ws->allocate(q_cfg, gpu_batch, 0, true);
            ck_cuda(cudaStreamCreate(&stream), "aivat stream");
        }

        std::vector<GameRecord> all_recs(files.size());
        StyleCounts tot_chal{};
        StyleCounts tot_champ{};
        long long tot_ura_ev = 0;
        long long tot_ura_ok = 0;
        long long tot_deal_ev = 0;
        long long tot_draw_ev = 0;

        const int n_files = static_cast<int>(files.size());
        const double t0 = omp_get_wtime();

        for (int beg = 0; beg < n_files; beg += chunk_games) {
            const int cnt = std::min(chunk_games, n_files - beg);
            std::vector<GameRecord> chunk_recs(static_cast<Sz>(cnt));
            std::vector<std::vector<PrivQJobItem>> tls_jobs(static_cast<Sz>(cnt));

#pragma omp parallel for schedule(dynamic, 2)
            for (int i = 0; i < cnt; ++i) {
                process_single_game(
                    files[static_cast<Sz>(beg + i)],
                    i,
                    tables_owner.view,
                    grp,
                    use_privq,
                    k_deal,
                    k_brick,
                    0x72A1FA7001234567ULL,
                    chunk_recs[static_cast<Sz>(i)],
                    tls_jobs[static_cast<Sz>(i)]
                );
            }

            if (use_privq) {
                Sz tot_j = 0;
                for (int i = 0; i < cnt; ++i)
                    tot_j += tls_jobs[static_cast<Sz>(i)].size();
                std::vector<PrivQJobItem> flat_jobs;
                flat_jobs.reserve(tot_j);
                for (int i = 0; i < cnt; ++i) {
                    for (auto& it : tls_jobs[static_cast<Sz>(i)]) {
                        flat_jobs.push_back(std::move(it));
                    }
                    tls_jobs[static_cast<Sz>(i)].clear();
                }
                evaluate_privq_jobs_gpu(*privq, *ws, gpu_batch, flat_jobs, chunk_recs, stream);
            }

            for (int i = 0; i < cnt; ++i) {
                const auto& r = chunk_recs[static_cast<Sz>(i)];
                tot_chal.merge(r.chal_style);
                tot_champ.merge(r.champ_style);
                tot_ura_ev += r.ura_events;
                tot_ura_ok += r.ura_exact_matches;
                tot_deal_ev += r.privq_deal_events;
                tot_draw_ev += r.privq_draw_events;
                all_recs[static_cast<Sz>(beg + i)] = r;
            }
            if (((beg + cnt) % 512 == 0) || (beg + cnt == n_files)) {
                const double dt = omp_get_wtime() - t0;
                std::cout << "  [aivat " << direction << "] " << (beg + cnt) << "/" << n_files
                          << " games (" << std::fixed << std::setprecision(1)
                          << (static_cast<double>(beg + cnt) / std::max(dt, 1.0e-6)) << " g/s, "
                          << dt << "s)\n"
                          << std::flush;
            }
        }

        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }

        std::ofstream csv(out_csv);
        csv << "seed,split,final_rank,final_score,kyokus,"
               "c_ura_7d,c_ura_9d,c_ura_mr,c_ura_pl,"
               "l_own_tsumo_7d,l_opp_tsumo_7d,l_own_tsumo_mr,l_opp_tsumo_mr,"
               "l_own_imp1,l_own_imp2,l_own_imp3,l_opp_imp1,l_opp_imp2,"
               "l_own_forced_di_7d,l_opp_forced_to_self_7d,l_opp_forced_to_other_7d,"
               "l_own_drawn_danger,l_opp_drawn_chance,l_dora_self,l_dora_opp,"
               "l_deal_sh_diff,l_deal_dora_diff,l_deal_sh_grp,l_deal_dora_grp,"
               "c_privq_deal_7d,c_privq_deal_9d,c_privq_deal_mr,c_privq_deal_pl,"
               "c_privq_draw_7d,c_privq_draw_9d,c_privq_draw_mr,c_privq_draw_pl\n";
        csv << std::setprecision(9);
        for (const auto& r : all_recs) {
            csv << r.seed << ',' << r.split << ',' << r.final_rank << ',' << r.final_score << ','
                << r.kyokus << ',' << r.c_ura.u7d << ',' << r.c_ura.u9d << ',' << r.c_ura.umr << ','
                << r.c_ura.upl << ',' << r.l_own_tsumo_7d << ',' << r.l_opp_tsumo_7d << ','
                << r.l_own_tsumo_mr << ',' << r.l_opp_tsumo_mr << ',' << r.l_own_imp1 << ','
                << r.l_own_imp2 << ',' << r.l_own_imp3 << ',' << r.l_opp_imp1 << ',' << r.l_opp_imp2
                << ',' << r.l_own_forced_di_7d << ',' << r.l_opp_forced_to_self_7d << ','
                << r.l_opp_forced_to_other_7d << ',' << r.l_own_drawn_danger << ','
                << r.l_opp_drawn_chance << ',' << r.l_dora_self << ',' << r.l_dora_opp << ','
                << r.l_deal_sh_diff << ',' << r.l_deal_dora_diff << ',' << r.l_deal_sh_grp << ','
                << r.l_deal_dora_grp << ',' << r.c_privq_deal.u7d << ',' << r.c_privq_deal.u9d
                << ',' << r.c_privq_deal.umr << ',' << r.c_privq_deal.upl << ','
                << r.c_privq_draw.u7d << ',' << r.c_privq_draw.u9d << ',' << r.c_privq_draw.umr
                << ',' << r.c_privq_draw.upl << '\n';
        }
        csv.close();

        if (!out_style_json.empty()) {
            write_style_json(out_style_json, tot_chal, tot_champ, direction);
        }

        const double dt_all = omp_get_wtime() - t0;
        std::cout << "[aivat DONE] direction=" << direction << " games=" << n_files
                  << " wall=" << std::fixed << std::setprecision(2) << dt_all << "s"
                  << " ura_events=" << tot_ura_ev << " (exact_delta_match=" << tot_ura_ok << "/"
                  << tot_ura_ev << " = "
                  << (tot_ura_ev > 0 ? 100.0 * static_cast<double>(tot_ura_ok) /
                              static_cast<double>(tot_ura_ev)
                                     : 100.0)
                  << "%)"
                  << " deal_ev=" << tot_deal_ev << " draw_ev=" << tot_draw_ev << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[aivat ERROR] " << ex.what() << "\n";
        return 1;
    }
}
