#pragma once
#ifdef HYDRA3_HAS_BC_RUST

#include "types.hpp"

namespace hydra3::tpu_host {

namespace bc_detail {

struct ResolvedCorpusArgs {
    std::string root_dir;
    std::string allow_dirs_csv;
    std::string val_dirs_csv;
};

inline std::string join_csv(const std::vector<std::string>& items) {
    std::string out;
    for (std::size_t i = 0U; i < items.size(); ++i) {
        if (i > 0U) {
            out.push_back(',');
        }
        out += items[i];
    }
    return out;
}

inline std::filesystem::path normalize_dir_path(const std::filesystem::path& raw) {
    namespace fs = std::filesystem;
    fs::path p = fs::weakly_canonical(raw).lexically_normal();
    while (!p.has_filename() && p.has_parent_path() && p != p.root_path()) {
        p = p.parent_path();
    }
    return p;
}

inline std::filesystem::path common_parent_path(const std::vector<std::filesystem::path>& paths) {
    if (paths.empty()) {
        return {};
    }
    std::vector<std::filesystem::path> comps;
    for (const auto& part : paths[0]) {
        comps.push_back(part);
    }
    for (std::size_t i = 1U; i < paths.size(); ++i) {
        std::size_t k = 0U;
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

inline ResolvedCorpusArgs resolve_corpus_dirs(
    const std::vector<std::string>& train_dirs,
    const std::vector<std::string>& val_dirs
) {
    if (train_dirs.empty()) {
        throw std::invalid_argument("BcTpuPrefetcher: train_dirs must contain at least one path");
    }
    namespace fs = std::filesystem;
    if (train_dirs.size() == 1U && val_dirs.empty()) {
        return {normalize_dir_path(fs::path(train_dirs[0])).string(), {}, {}};
    }

    std::vector<fs::path> existing_train;
    existing_train.reserve(train_dirs.size());
    for (const auto& d : train_dirs) {
        existing_train.push_back(normalize_dir_path(fs::path(d)));
    }

    bool all_val_existing_dirs = !val_dirs.empty();
    std::vector<fs::path> existing_val;
    for (const auto& v : val_dirs) {
        const fs::path vp(v);
        if (vp.is_absolute() || fs::is_directory(vp)) {
            existing_val.push_back(normalize_dir_path(vp));
        } else {
            all_val_existing_dirs = false;
            break;
        }
    }

    if (train_dirs.size() == 1U && !all_val_existing_dirs) {
        return {existing_train[0].string(), {}, join_csv(val_dirs)};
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
        val_rels = val_dirs;
    }

    return {
        root.string(),
        root_is_train ? std::string{} : join_csv(allow_rels),
        join_csv(val_rels)
    };
}

class ManifestGuard {
public:
    ManifestGuard() = default;

    explicit ManifestGuard(H3BcManifest* p) noexcept : ptr_(p) {}

    ~ManifestGuard() {
        reset();
    }

    ManifestGuard(const ManifestGuard&) = delete;
    ManifestGuard& operator=(const ManifestGuard&) = delete;

    ManifestGuard(ManifestGuard&& o) noexcept : ptr_(o.ptr_) {
        o.ptr_ = nullptr;
    }

    ManifestGuard& operator=(ManifestGuard&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            o.ptr_ = nullptr;
        }
        return *this;
    }

    void reset(H3BcManifest* p = nullptr) noexcept {
        if (ptr_ != nullptr) {
            h3_bc_manifest_free(ptr_);
        }
        ptr_ = p;
    }

    [[nodiscard]] H3BcManifest* get() const noexcept {
        return ptr_;
    }

private:
    H3BcManifest* ptr_ = nullptr;
};

}  // namespace bc_detail

}  // namespace hydra3::tpu_host
#endif  // HYDRA3_HAS_BC_RUST
