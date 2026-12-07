#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/v71/rl.hpp"

namespace hydra3::v71 {

namespace {

constexpr std::array<std::uint8_t, 8> kGrpMagic = {
    static_cast<std::uint8_t>('H'),
    static_cast<std::uint8_t>('3'),
    static_cast<std::uint8_t>('G'),
    static_cast<std::uint8_t>('R'),
    static_cast<std::uint8_t>('P'),
    static_cast<std::uint8_t>('1'),
    0U,
    0U,
};

// Lexicographic permutations of {0, 1, 2, 3}: kPerms24[perm][rank0] = seat_abs.
constexpr std::array<std::array<std::uint8_t, 4>, kGrpPermCount> kPerms24 = {{
    {0U, 1U, 2U, 3U}, {0U, 1U, 3U, 2U}, {0U, 2U, 1U, 3U}, {0U, 2U, 3U, 1U}, {0U, 3U, 1U, 2U},
    {0U, 3U, 2U, 1U}, {1U, 0U, 2U, 3U}, {1U, 0U, 3U, 2U}, {1U, 2U, 0U, 3U}, {1U, 2U, 3U, 0U},
    {1U, 3U, 0U, 2U}, {1U, 3U, 2U, 0U}, {2U, 0U, 1U, 3U}, {2U, 0U, 3U, 1U}, {2U, 1U, 0U, 3U},
    {2U, 1U, 3U, 0U}, {2U, 3U, 0U, 1U}, {2U, 3U, 1U, 0U}, {3U, 0U, 1U, 2U}, {3U, 0U, 2U, 1U},
    {3U, 1U, 0U, 2U}, {3U, 1U, 2U, 0U}, {3U, 2U, 0U, 1U}, {3U, 2U, 1U, 0U},
}};

[[nodiscard]] double sigmoid_f64(double x) noexcept {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

[[nodiscard]] std::array<double, kGrpInputDim> kyoku_features(const V71KyokuState& k) noexcept {
    return {
        static_cast<double>(k.grand_kyoku) / 12.0,
        static_cast<double>(k.honba) / 8.0,
        static_cast<double>(k.kyotaku) / 4.0,
        static_cast<double>(k.scores[0] - 25000) / 10000.0,
        static_cast<double>(k.scores[1] - 25000) / 10000.0,
        static_cast<double>(k.scores[2] - 25000) / 10000.0,
        static_cast<double>(k.scores[3] - 25000) / 10000.0,
    };
}

[[nodiscard]] std::uint32_t read_u32_le(const std::vector<std::uint8_t>& bytes, std::size_t& off) {
    if (off + 4U > bytes.size()) {
        throw std::runtime_error("truncated H3GRP1 header");
    }
    const std::uint32_t v = static_cast<std::uint32_t>(bytes[off]) |
        (static_cast<std::uint32_t>(bytes[off + 1U]) << 8U) |
        (static_cast<std::uint32_t>(bytes[off + 2U]) << 16U) |
        (static_cast<std::uint32_t>(bytes[off + 3U]) << 24U);
    off += 4U;
    return v;
}

[[nodiscard]] std::vector<double> read_f32_vec_as_f64(
    const std::vector<std::uint8_t>& bytes,
    std::size_t& off,
    std::size_t count
) {
    if (count > (bytes.size() - off) / 4U) {
        throw std::runtime_error("truncated H3GRP1 weight payload");
    }
    std::vector<double> out;
    out.reserve(count);
    for (std::size_t i = 0U; i < count; ++i) {
        const std::uint32_t bits = read_u32_le(bytes, off);
        const auto val = std::bit_cast<float>(bits);
        if (!std::isfinite(val)) {
            throw std::runtime_error("non-finite weight in H3GRP1 binary");
        }
        out.push_back(static_cast<double>(val));
    }
    return out;
}

[[nodiscard]] std::vector<std::uint8_t> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("failed to open H3GRP1 file: " + path.string());
    }
    const std::streampos end_pos = ifs.tellg();
    if (end_pos < 24) {
        throw std::runtime_error("H3GRP1 file too small: " + path.string());
    }
    const auto sz = static_cast<std::size_t>(end_pos);
    std::vector<std::uint8_t> bytes(sz);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz))) {
        throw std::runtime_error("failed to read H3GRP1 bytes: " + path.string());
    }
    return bytes;
}

[[nodiscard]] double dot_row(const double* row, const double* x, std::size_t n) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0U; i < n; ++i) {
        acc += row[i] * x[i];
    }
    return acc;
}

}  // namespace

void V71GrpMarkovTable::load_h3grp1(const std::filesystem::path& path) {
    const std::vector<std::uint8_t> bytes = read_file_bytes(path);
    if (std::memcmp(bytes.data(), kGrpMagic.data(), kGrpMagic.size()) != 0) {
        throw std::runtime_error("invalid H3GRP1 magic header");
    }

    std::size_t off = kGrpMagic.size();
    const std::uint32_t input_dim = read_u32_le(bytes, off);
    const std::uint32_t hidden = read_u32_le(bytes, off);
    const std::uint32_t num_layers = read_u32_le(bytes, off);
    const std::uint32_t out_dim = read_u32_le(bytes, off);

    if (input_dim != static_cast<std::uint32_t>(kGrpInputDim)) {
        throw std::runtime_error("unsupported H3GRP1 input_dim=" + std::to_string(input_dim));
    }
    if (out_dim != static_cast<std::uint32_t>(kGrpPermCount)) {
        throw std::runtime_error("unsupported H3GRP1 out_dim=" + std::to_string(out_dim));
    }
    if (num_layers < 1U || num_layers > 8U || hidden < 1U || hidden > 512U) {
        throw std::runtime_error("invalid H3GRP1 GRU dimensions");
    }

    const auto h_sz = static_cast<std::size_t>(hidden);
    const std::size_t gates = 3U * h_sz;
    std::vector<GruLayer> loaded_layers;
    loaded_layers.reserve(static_cast<std::size_t>(num_layers));
    for (std::uint32_t l = 0U; l < num_layers; ++l) {
        const auto in_sz = (l == 0U) ? static_cast<std::size_t>(input_dim) : h_sz;
        GruLayer layer{};
        layer.in_dim = static_cast<int>(in_sz);
        layer.w_ih = read_f32_vec_as_f64(bytes, off, gates * in_sz);
        layer.w_hh = read_f32_vec_as_f64(bytes, off, gates * h_sz);
        layer.b_ih = read_f32_vec_as_f64(bytes, off, gates);
        layer.b_hh = read_f32_vec_as_f64(bytes, off, gates);
        loaded_layers.push_back(std::move(layer));
    }

    std::vector<double> loaded_head_w =
        read_f32_vec_as_f64(bytes, off, static_cast<std::size_t>(out_dim) * h_sz);
    std::vector<double> loaded_head_b =
        read_f32_vec_as_f64(bytes, off, static_cast<std::size_t>(out_dim));

    if (off != bytes.size()) {
        throw std::runtime_error("trailing bytes in H3GRP1 binary");
    }

    hidden_ = static_cast<int>(hidden);
    layers_ = std::move(loaded_layers);
    head_w_ = std::move(loaded_head_w);
    head_b_ = std::move(loaded_head_b);
}

bool V71GrpMarkovTable::has_offline_model() const noexcept {
    if (hidden_ <= 0 || layers_.empty()) {
        return false;
    }
    const auto h_sz = static_cast<std::size_t>(hidden_);
    const auto out_sz = static_cast<std::size_t>(kGrpPermCount);
    return head_w_.size() == out_sz * h_sz && head_b_.size() == out_sz;
}

std::array<float, kGrpPermCount> V71GrpMarkovTable::predict_perms_seq(
    const std::vector<V71KyokuState>& seq
) const {
    std::array<float, kGrpPermCount> out{};
    if (!has_offline_model() || seq.empty()) {
        out.fill(1.0F / static_cast<float>(kGrpPermCount));
        return out;
    }

    const auto h_dim = static_cast<std::size_t>(hidden_);
    const std::size_t gates = 3U * h_dim;
    std::vector<std::vector<double>> h_states(layers_.size(), std::vector<double>(h_dim, 0.0));
    std::vector<double> gi(gates, 0.0);
    std::vector<double> gh(gates, 0.0);
    std::vector<double> next_h(h_dim, 0.0);
    std::vector<double> layer_in(std::max(h_dim, static_cast<std::size_t>(kGrpInputDim)), 0.0);

    for (const V71KyokuState& st : seq) {
        const std::array<double, kGrpInputDim> feats = kyoku_features(st);
        std::ranges::copy(feats, layer_in.begin());

        for (std::size_t l = 0U; l < layers_.size(); ++l) {
            const GruLayer& layer = layers_[l];
            const auto in_sz = static_cast<std::size_t>(layer.in_dim);
            std::vector<double>& h = h_states[l];

            for (std::size_t g = 0U; g < gates; ++g) {
                gi[g] = layer.b_ih[g] + dot_row(&layer.w_ih[g * in_sz], layer_in.data(), in_sz);
                gh[g] = layer.b_hh[g] + dot_row(&layer.w_hh[g * h_dim], h.data(), h_dim);
            }
            for (std::size_t i = 0U; i < h_dim; ++i) {
                const double r = sigmoid_f64(gi[i] + gh[i]);
                const double z = sigmoid_f64(gi[h_dim + i] + gh[h_dim + i]);
                const double n = std::tanh(gi[2U * h_dim + i] + r * gh[2U * h_dim + i]);
                next_h[i] = (1.0 - z) * n + z * h[i];
            }
            std::ranges::copy(next_h, h.begin());
            std::ranges::copy(next_h, layer_in.begin());
        }
    }

    std::array<double, kGrpPermCount> logits{};
    double max_l = -std::numeric_limits<double>::infinity();
    for (std::size_t p = 0U; p < static_cast<std::size_t>(kGrpPermCount); ++p) {
        const double v = head_b_[p] + dot_row(&head_w_[p * h_dim], layer_in.data(), h_dim);
        logits[p] = v;
        max_l = std::max(max_l, v);
    }

    std::array<double, kGrpPermCount> exps{};
    double sum = 0.0;
    for (std::size_t p = 0U; p < static_cast<std::size_t>(kGrpPermCount); ++p) {
        const double e = std::exp(logits[p] - max_l);
        exps[p] = e;
        sum += e;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : (1.0 / static_cast<double>(kGrpPermCount));
    for (std::size_t p = 0U; p < static_cast<std::size_t>(kGrpPermCount); ++p) {
        out[p] = static_cast<float>(exps[p] * inv_sum);
    }
    return out;
}

std::array<std::array<float, 4>, 4> V71GrpMarkovTable::predict_marginals(
    const V71KyokuState& st
) const {
    const std::array<float, kGrpPermCount> perms = predict_perms_seq({st});
    std::array<std::array<double, 4>, 4> marg{};
    for (std::size_t p = 0U; p < static_cast<std::size_t>(kGrpPermCount); ++p) {
        const auto pr = static_cast<double>(perms[p]);
        for (std::size_t rank0 = 0U; rank0 < 4U; ++rank0) {
            const auto seat = static_cast<std::size_t>(kPerms24[p][rank0]);
            marg[seat][rank0] += pr;
        }
    }
    std::array<std::array<float, 4>, 4> out{};
    for (std::size_t s = 0U; s < 4U; ++s) {
        for (std::size_t r = 0U; r < 4U; ++r) {
            out[s][r] = static_cast<float>(marg[s][r]);
        }
    }
    return out;
}

int V71GrpMarkovTable::bucket_index(const V71KyokuState& st, int seat) noexcept {
    const int s = std::clamp(seat, 0, 3);
    const int rb = std::clamp(static_cast<int>(st.grand_kyoku), 0, kRoundBuckets - 1);
    double sum_other = 0.0;
    for (int j = 0; j < 4; ++j) {
        if (j != s) {
            sum_other += static_cast<double>(st.scores[static_cast<std::size_t>(j)]);
        }
    }
    const double diff =
        static_cast<double>(st.scores[static_cast<std::size_t>(s)]) - (sum_other / 3.0);
    const auto raw_db = static_cast<int>(std::llround((diff + 24000.0) / 2000.0));
    const int db = std::clamp(raw_db, 0, kDiffBuckets - 1);
    return rb * kDiffBuckets + db;
}

void V71GrpMarkovTable::record_transitions(const std::vector<V71KyokuTransition>& transitions) {
    for (const V71KyokuTransition& tr : transitions) {
        for (int seat = 0; seat < 4; ++seat) {
            const auto slot = static_cast<std::size_t>(bucket_index(tr.state, seat));
            const int rank =
                std::clamp(static_cast<int>(tr.final_ranks[static_cast<std::size_t>(seat)]), 0, 3);
            bucket_counts_[slot][static_cast<std::size_t>(rank)] += 1.0;
            bucket_totals_[slot] += 1.0;
            ++total_samples_;
        }
    }
}

void V71GrpMarkovTable::refresh_online_table(float prior_strength) {
    online_prior_ = std::max(prior_strength, 0.0F);
    for (std::size_t slot = 0U; slot < kTableSlots; ++slot) {
        const double tot = bucket_totals_[slot];
        if (tot > 0.0) {
            const double inv = 1.0 / tot;
            for (std::size_t r = 0U; r < 4U; ++r) {
                cached_online_[slot][r] = static_cast<float>(bucket_counts_[slot][r] * inv);
            }
        } else {
            cached_online_[slot] = {0.25F, 0.25F, 0.25F, 0.25F};
        }
    }
    online_ready_ = true;
}

std::array<float, 4> V71GrpMarkovTable::seat_placement_probs(
    const V71KyokuState& st,
    int seat
) const {
    const int s = std::clamp(seat, 0, 3);
    const std::array<std::array<float, 4>, 4> marg = predict_marginals(st);
    const std::array<float, 4>& p_off = marg[static_cast<std::size_t>(s)];
    if (!online_ready_) {
        return p_off;
    }

    const auto slot = static_cast<std::size_t>(bucket_index(st, s));
    const double cnt = bucket_totals_[slot];
    const auto prior = static_cast<double>(online_prior_);
    const double denom = cnt + prior;
    if (cnt <= 0.0 || denom <= 0.0) {
        return p_off;
    }

    std::array<double, 4> blended{};
    double sum = 0.0;
    for (std::size_t r = 0U; r < 4U; ++r) {
        const double val = (cnt * static_cast<double>(cached_online_[slot][r]) +
                            prior * static_cast<double>(p_off[r])) /
            denom;
        blended[r] = val;
        sum += val;
    }
    const double inv = (sum > 0.0) ? (1.0 / sum) : 0.25;
    return {
        static_cast<float>(blended[0] * inv),
        static_cast<float>(blended[1] * inv),
        static_cast<float>(blended[2] * inv),
        static_cast<float>(blended[3] * inv),
    };
}

float V71GrpMarkovTable::placement_utility(
    const std::array<float, 4>& p4,
    float ppo_lambda
) noexcept {
    return 90.0F * p4[0] + 45.0F * p4[1] - 15.0F * ppo_lambda * p4[3];
}

}  // namespace hydra3::v71
