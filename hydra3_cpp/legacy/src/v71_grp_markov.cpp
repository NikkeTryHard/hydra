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

[[nodiscard]] constexpr std::size_t perm4_to_index(
    const std::array<std::uint8_t, 4>& perm
) noexcept {
    std::size_t c0 = 0U;
    for (std::size_t j = 1U; j < 4U; ++j) {
        c0 += (perm[j] < perm[0]) ? 1U : 0U;
    }
    std::size_t c1 = 0U;
    for (std::size_t j = 2U; j < 4U; ++j) {
        c1 += (perm[j] < perm[1]) ? 1U : 0U;
    }
    const std::size_t c2 = (perm[3] < perm[2]) ? 1U : 0U;
    return c0 * 6U + c1 * 2U + c2;
}

[[nodiscard]] constexpr bool verify_perms24_indices() noexcept {
    for (std::size_t p = 0U; p < static_cast<std::size_t>(kGrpPermCount); ++p) {
        if (perm4_to_index(kPerms24[p]) != p) {
            return false;
        }
    }
    return true;
}

static_assert(verify_perms24_indices());

[[nodiscard]] std::array<std::uint8_t, 4> validate_or_identity_init_wind(
    const std::array<std::uint8_t, 4>& iw
) noexcept {
    unsigned int mask = 0U;
    for (const std::uint8_t w : iw) {
        if (w >= 4U) {
            return {0U, 1U, 2U, 3U};
        }
        mask |= (1U << w);
    }
    return (mask == 0xFU) ? iw : std::array<std::uint8_t, 4>{0U, 1U, 2U, 3U};
}

[[nodiscard]] double sigmoid_f64(double x) noexcept {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

[[nodiscard]] std::array<double, kGrpInputDim> kyoku_features_iw(
    const V71KyokuState& k,
    const std::array<std::uint8_t, 4>& iw
) noexcept {
    std::array<std::int32_t, 4> iw_scores{};
    for (std::size_t phys = 0U; phys < 4U; ++phys) {
        iw_scores[iw[phys]] = k.scores[phys];
    }
    return {
        static_cast<double>(k.grand_kyoku) / 12.0,
        static_cast<double>(k.honba) / 8.0,
        static_cast<double>(k.kyotaku) / 4.0,
        static_cast<double>(iw_scores[0] - 25000) / 10000.0,
        static_cast<double>(iw_scores[1] - 25000) / 10000.0,
        static_cast<double>(iw_scores[2] - 25000) / 10000.0,
        static_cast<double>(iw_scores[3] - 25000) / 10000.0,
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

template <typename LayerT>
void gru_step(
    const std::vector<LayerT>& layers,
    std::size_t h_dim,
    std::vector<std::vector<double>>& h_states,
    std::vector<double>& gi,
    std::vector<double>& gh,
    std::vector<double>& next_h,
    std::vector<double>& layer_in,
    const std::array<double, kGrpInputDim>& feats
) noexcept {
    const std::size_t gates = 3U * h_dim;
    std::ranges::copy(feats, layer_in.begin());
    for (std::size_t l = 0U; l < layers.size(); ++l) {
        const auto& layer = layers[l];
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

[[nodiscard]] std::array<double, kGrpPermCount> head_softmax_24(
    const std::vector<double>& head_w,
    const std::vector<double>& head_b,
    const double* h_top,
    std::size_t h_dim
) noexcept {
    std::array<double, kGrpPermCount> logits{};
    double max_l = -std::numeric_limits<double>::infinity();
    for (std::size_t p = 0U; p < static_cast<std::size_t>(kGrpPermCount); ++p) {
        const double v = head_b[p] + dot_row(&head_w[p * h_dim], h_top, h_dim);
        logits[p] = v;
        max_l = std::max(max_l, v);
    }

    std::array<double, kGrpPermCount> probs{};
    double sum = 0.0;
    for (std::size_t p = 0U; p < static_cast<std::size_t>(kGrpPermCount); ++p) {
        const double e = std::exp(logits[p] - max_l);
        probs[p] = e;
        sum += e;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : (1.0 / static_cast<double>(kGrpPermCount));
    for (double& pr : probs) {
        pr *= inv_sum;
    }
    return probs;
}

void sinkhorn_project_4x4(std::array<std::array<double, 4>, 4>& m) noexcept {
    // Sinkhorn-Knopp projection onto the 4x4 Birkhoff polytope (sum_r = sum_s = 1).
    for (std::size_t s = 0U; s < 4U; ++s) {
        for (std::size_t r = 0U; r < 4U; ++r) {
            m[s][r] = std::max(m[s][r], 1.0e-9);
        }
    }
    constexpr int kSinkhornIters = 64;
    for (int iter = 0; iter < kSinkhornIters; ++iter) {
        for (std::size_t s = 0U; s < 4U; ++s) {
            const double rs = m[s][0] + m[s][1] + m[s][2] + m[s][3];
            const double inv_r = (rs > 0.0) ? (1.0 / rs) : 0.25;
            for (std::size_t r = 0U; r < 4U; ++r) {
                m[s][r] *= inv_r;
            }
        }
        for (std::size_t r = 0U; r < 4U; ++r) {
            const double cs = m[0][r] + m[1][r] + m[2][r] + m[3][r];
            const double inv_c = (cs > 0.0) ? (1.0 / cs) : 0.25;
            for (std::size_t s = 0U; s < 4U; ++s) {
                m[s][r] *= inv_c;
            }
        }
        double max_err = 0.0;
        for (std::size_t i = 0U; i < 4U; ++i) {
            const double rs = m[i][0] + m[i][1] + m[i][2] + m[i][3];
            const double cs = m[0][i] + m[1][i] + m[2][i] + m[3][i];
            max_err = std::max({max_err, std::abs(rs - 1.0), std::abs(cs - 1.0)});
        }
        if (max_err < 1.0e-7) {
            break;
        }
    }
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

    std::array<std::uint8_t, 4> iw_last{0U, 1U, 2U, 3U};
    for (const V71KyokuState& st : seq) {
        iw_last = validate_or_identity_init_wind(st.init_wind);
        const std::array<double, kGrpInputDim> feats = kyoku_features_iw(st, iw_last);
        gru_step(layers_, h_dim, h_states, gi, gh, next_h, layer_in, feats);
    }

    const std::array<double, kGrpPermCount> probs_iw =
        head_softmax_24(head_w_, head_b_, layer_in.data(), h_dim);
    std::array<std::uint8_t, 4> inv_iw{};
    for (std::size_t phys = 0U; phys < 4U; ++phys) {
        inv_iw[iw_last[phys]] = static_cast<std::uint8_t>(phys);
    }
    for (std::size_t p_iw = 0U; p_iw < static_cast<std::size_t>(kGrpPermCount); ++p_iw) {
        const std::array<std::uint8_t, 4> phys_perm{
            inv_iw[kPerms24[p_iw][0]],
            inv_iw[kPerms24[p_iw][1]],
            inv_iw[kPerms24[p_iw][2]],
            inv_iw[kPerms24[p_iw][3]],
        };
        out[perm4_to_index(phys_perm)] = static_cast<float>(probs_iw[p_iw]);
    }
    return out;
}

std::vector<std::array<std::array<float, 4>, 4>> V71GrpMarkovTable::predict_marginals_seq(
    const std::vector<V71KyokuState>& seq
) const {
    if (seq.empty()) {
        return {};
    }
    constexpr std::array<std::array<float, 4>, 4> kUniform = {{
        {0.25F, 0.25F, 0.25F, 0.25F},
        {0.25F, 0.25F, 0.25F, 0.25F},
        {0.25F, 0.25F, 0.25F, 0.25F},
        {0.25F, 0.25F, 0.25F, 0.25F},
    }};
    if (!has_offline_model()) {
        return std::vector<std::array<std::array<float, 4>, 4>>(seq.size(), kUniform);
    }

    const auto h_dim = static_cast<std::size_t>(hidden_);
    const std::size_t gates = 3U * h_dim;
    std::vector<std::vector<double>> h_states(layers_.size(), std::vector<double>(h_dim, 0.0));
    std::vector<double> gi(gates, 0.0);
    std::vector<double> gh(gates, 0.0);
    std::vector<double> next_h(h_dim, 0.0);
    std::vector<double> layer_in(std::max(h_dim, static_cast<std::size_t>(kGrpInputDim)), 0.0);

    std::vector<std::array<std::array<float, 4>, 4>> out;
    out.reserve(seq.size());
    for (const V71KyokuState& st : seq) {
        const std::array<std::uint8_t, 4> iw = validate_or_identity_init_wind(st.init_wind);
        const std::array<double, kGrpInputDim> feats = kyoku_features_iw(st, iw);
        gru_step(layers_, h_dim, h_states, gi, gh, next_h, layer_in, feats);

        const std::array<double, kGrpPermCount> probs_iw =
            head_softmax_24(head_w_, head_b_, layer_in.data(), h_dim);
        std::array<std::array<double, 4>, 4> marg_iw{};
        for (std::size_t p = 0U; p < static_cast<std::size_t>(kGrpPermCount); ++p) {
            const double pr = probs_iw[p];
            for (std::size_t rank0 = 0U; rank0 < 4U; ++rank0) {
                const auto iw_slot = static_cast<std::size_t>(kPerms24[p][rank0]);
                marg_iw[iw_slot][rank0] += pr;
            }
        }
        std::array<std::array<float, 4>, 4> mat{};
        for (std::size_t phys = 0U; phys < 4U; ++phys) {
            const auto iw_slot = static_cast<std::size_t>(iw[phys]);
            for (std::size_t r = 0U; r < 4U; ++r) {
                mat[phys][r] = static_cast<float>(marg_iw[iw_slot][r]);
            }
        }
        out.push_back(mat);
    }
    return out;
}

std::array<std::array<float, 4>, 4> V71GrpMarkovTable::predict_marginals(
    const V71KyokuState& st
) const {
    return predict_marginals_seq({st})[0];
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

std::vector<std::array<std::array<float, 4>, 4>> V71GrpMarkovTable::predict_blended_marginals_seq(
    const std::vector<V71KyokuState>& seq
) const {
    if (seq.empty()) {
        return {};
    }
    std::vector<std::array<std::array<float, 4>, 4>> out = predict_marginals_seq(seq);
    if (!online_ready_) {
        return out;
    }

    const auto prior = static_cast<double>(online_prior_);
    for (std::size_t t = 0U; t < seq.size(); ++t) {
        const V71KyokuState& st = seq[t];
        const auto& p_off = out[t];
        std::array<std::array<double, 4>, 4> m{};
        bool any_blended = false;
        for (int s = 0; s < 4; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const auto slot = static_cast<std::size_t>(bucket_index(st, s));
            const double cnt = bucket_totals_[slot];
            const double denom = cnt + prior;
            if (cnt > 0.0 && denom > 0.0) {
                any_blended = true;
                for (std::size_t r = 0U; r < 4U; ++r) {
                    m[su][r] = (cnt * static_cast<double>(cached_online_[slot][r]) +
                                prior * static_cast<double>(p_off[su][r])) /
                        denom;
                }
            } else {
                for (std::size_t r = 0U; r < 4U; ++r) {
                    m[su][r] = static_cast<double>(p_off[su][r]);
                }
            }
        }
        if (!any_blended) {
            continue;
        }
        sinkhorn_project_4x4(m);
        for (std::size_t s = 0U; s < 4U; ++s) {
            for (std::size_t r = 0U; r < 4U; ++r) {
                out[t][s][r] = static_cast<float>(m[s][r]);
            }
        }
    }
    return out;
}

std::array<std::array<float, 4>, 4> V71GrpMarkovTable::predict_blended_marginals(
    const V71KyokuState& st
) const {
    return predict_blended_marginals_seq({st})[0];
}

std::array<float, 4> V71GrpMarkovTable::seat_placement_probs(
    const V71KyokuState& st,
    int seat
) const {
    const int s = std::clamp(seat, 0, 3);
    return predict_blended_marginals(st)[static_cast<std::size_t>(s)];
}

float V71GrpMarkovTable::sigma_sp(float ppo_lambda) noexcept {
    const double lam = std::isfinite(ppo_lambda) ? static_cast<double>(ppo_lambda) : 0.0;
    const double var = (lam * lam + 6.0 * lam + 33.0) / 192.0;
    const double sig = std::sqrt(std::max(var, 0.0));
    return std::max(static_cast<float>(sig), 1.0e-6F);
}

std::array<float, 4> V71GrpMarkovTable::w_tilde(float ppo_lambda) noexcept {
    const double lam = std::isfinite(ppo_lambda) ? static_cast<double>(ppo_lambda) : 0.0;
    const double var = (lam * lam + 6.0 * lam + 33.0) / 192.0;
    const double sig = std::max(std::sqrt(std::max(var, 0.0)), 1.0e-6);
    const double inv_sig = 1.0 / sig;
    const double w_bar = (9.0 - lam) / 24.0;
    return {
        static_cast<float>((1.0 - w_bar) * inv_sig),
        static_cast<float>((0.5 - w_bar) * inv_sig),
        static_cast<float>((0.0 - w_bar) * inv_sig),
        static_cast<float>((-lam / 6.0 - w_bar) * inv_sig),
    };
}

float V71GrpMarkovTable::centered_utility(
    const std::array<float, 4>& p4,
    float ppo_lambda
) noexcept {
    const std::array<float, 4> wt = w_tilde(ppo_lambda);
    const double acc = static_cast<double>(p4[0]) * static_cast<double>(wt[0]) +
        static_cast<double>(p4[1]) * static_cast<double>(wt[1]) +
        static_cast<double>(p4[2]) * static_cast<double>(wt[2]) +
        static_cast<double>(p4[3]) * static_cast<double>(wt[3]);
    return static_cast<float>(acc);
}

float V71GrpMarkovTable::placement_utility(
    const std::array<float, 4>& p4,
    float ppo_lambda
) noexcept {
    return 90.0F * p4[0] + 45.0F * p4[1] - 15.0F * ppo_lambda * p4[3];
}

}  // namespace hydra3::v71
