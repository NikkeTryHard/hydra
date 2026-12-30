#include "v72_bc_detail.cuh"

namespace hydra3::v72 {

namespace {

std::string join_csv(const std::vector<std::string>& items) {
    std::string out;
    for (Sz i = 0U; i < items.size(); ++i) {
        if (i > 0U) {
            out.push_back(',');
        }
        out += items[i];
    }
    return out;
}

std::filesystem::path common_parent_path(const std::vector<std::filesystem::path>& paths) {
    if (paths.empty()) {
        return {};
    }
    std::vector<std::filesystem::path> comps;
    for (const auto& part : paths[0]) {
        comps.push_back(part);
    }
    for (Sz i = 1U; i < paths.size(); ++i) {
        Sz k = 0U;
        for (const auto& part : paths[i]) {
            if (k >= comps.size() || comps[k] != part) {
                break;
            }
            ++k;
        }
        comps.resize(k);
    }
    std::filesystem::path out;
    for (const auto& part : comps) {
        out /= part;
    }
    return out;
}

}  // namespace

#ifdef HYDRA3_HAS_BC_RUST

U64 mix_u64_bc(U64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

float wsd_lr_bc(
    float base_lr,
    float min_ratio,
    float warmup_frac,
    float stable_frac,
    U64 step,
    U64 total_steps
) noexcept {
    const double tot = static_cast<double>(std::max<U64>(1ULL, total_steps));
    const double wf = std::clamp(static_cast<double>(warmup_frac), 0.0, 0.5);
    const double sf = std::clamp(static_cast<double>(stable_frac), 0.0, 1.0);
    const double warmup_steps = std::max(0.0, std::floor(wf * tot));
    const double s = static_cast<double>(step);
    if (warmup_steps >= 1.0 && s <= warmup_steps) {
        return base_lr * static_cast<float>(std::clamp(s / warmup_steps, 0.01, 1.0));
    }
    const double mr = std::clamp(static_cast<double>(min_ratio), 0.0, 1.0);
    if (mr >= 0.9999) {
        return base_lr;
    }
    const double post_warmup = std::max(1.0, tot - warmup_steps);
    const double decay_start = warmup_steps + sf * post_warmup;
    if (s <= decay_start) {
        return base_lr;
    }
    const double decay_len = std::max(1.0, tot - decay_start);
    const double tau = std::clamp((s - decay_start) / decay_len, 0.0, 1.0);
    const double mult = mr + (1.0 - mr) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * tau));
    return base_lr * static_cast<float>(mult);
}

std::string infer_arch_name(const V72ModelConfig& c) {
    if (c.width == 256 && c.depth == 6 && c.swiglu_ff == 512) {
        return c.enable_attn_res ? "5m" : "5m_clean";
    }
    if (c.width == 256 && c.depth == 4 && c.rec_loops > 1) {
        return "5m_rec";
    }
    if (c.width == 256 && c.depth == 4) {
        return "4m";
    }
    if (c.width == 256 && c.depth == 6 && c.swiglu_ff == 768) {
        return "6m";
    }
    if (c.width == 256 && c.depth == 8) {
        return "5m_d8";
    }
    if (c.width == 384 && c.depth == 6 && c.swiglu_ff == 1024) {
        if (!c.enable_attn_res) {
            return "fast12m";
        }
        return (c.rec_loops > 1) ? "14m_rec" : "14m";
    }
    if (c.width == 384 && c.depth == 8) {
        return "18m";
    }
    if (c.width == 512 && c.depth == 6) {
        return "21m";
    }
    if (c.width == 512 && c.depth == 8) {
        return "27m";
    }
    if (c.width == 640 && c.depth == 10) {
        return "54m";
    }
    return "w" + std::to_string(c.width) + "_d" + std::to_string(c.depth);
}

ResolvedCorpusArgs resolve_corpus_dirs(const V72BcConfig& cfg) {
    if (cfg.dirs.empty()) {
        throw std::invalid_argument("run_v72_bc_ddp: cfg.dirs must contain at least one directory");
    }
    namespace fs = std::filesystem;
    if (cfg.dirs.size() == 1U && cfg.val_dirs.empty()) {
        return {cfg.dirs[0], {}, {}};
    }

    std::vector<fs::path> existing_train;
    existing_train.reserve(cfg.dirs.size());
    for (const auto& d : cfg.dirs) {
        existing_train.push_back(fs::weakly_canonical(fs::path(d)));
    }

    bool all_val_existing_dirs = !cfg.val_dirs.empty();
    std::vector<fs::path> existing_val;
    for (const auto& v : cfg.val_dirs) {
        const fs::path vp(v);
        if (vp.is_absolute() || fs::is_directory(vp)) {
            existing_val.push_back(fs::weakly_canonical(vp));
        } else {
            all_val_existing_dirs = false;
            break;
        }
    }

    if (cfg.dirs.size() == 1U && !all_val_existing_dirs) {
        return {cfg.dirs[0], {}, join_csv(cfg.val_dirs)};
    }

    std::vector<fs::path> all_paths = existing_train;
    if (all_val_existing_dirs) {
        all_paths.insert(all_paths.end(), existing_val.begin(), existing_val.end());
    }
    fs::path root = common_parent_path(all_paths);
    if (root.empty()) {
        root = existing_train[0].parent_path();
    }

    std::vector<std::string> allow_rels;
    bool root_is_train = false;
    for (const auto& tp : existing_train) {
        if (tp == root) {
            root_is_train = true;
            break;
        }
        allow_rels.push_back(fs::relative(tp, root).generic_string());
    }

    std::vector<std::string> val_rels;
    if (all_val_existing_dirs) {
        for (const auto& vp : existing_val) {
            val_rels.push_back(fs::relative(vp, root).generic_string());
        }
    } else {
        val_rels = cfg.val_dirs;
    }

    return {
        root.string(),
        root_is_train ? std::string{} : join_csv(allow_rels),
        join_csv(val_rels)
    };
}

#endif

}  // namespace hydra3::v72
