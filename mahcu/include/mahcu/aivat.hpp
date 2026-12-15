// Baked-in zero-bias GPU Tier-0++ AIVAT (Factorization A, unified unseen pool U)
// for mahcu::CudaBatch evaluations (Hydra vs Hydra / Mortal 0308 / Epsilon-Prism).
// Exact MahJax yaku+fu winning-tile scoring, continuous non-riichi Ron risk,
// value/dora/wall-weighted shanten improvement, and exact S_4 deal centering (STACK: 0).
#pragma once

#include <cstdint>

namespace mahcu {

inline constexpr int kAivatChannels = 20;

// Exact zero-mean control-variate channel indices (sign convention: E[V] - V(obs)).
enum AivatChannel : int {
    kAivatUra7d = 0,
    kAivatUraMr = 1,
    kAivatUraPl = 2,
    kAivatOwnTsumo7d = 3,
    kAivatOppTsumo7d = 4,
    kAivatOwnTsumoMr = 5,
    kAivatOppTsumoMr = 6,
    kAivatOwnImp1 = 7,
    kAivatOwnImp2 = 8,
    kAivatOwnImp3 = 9,
    kAivatOppImp1 = 10,
    kAivatOppImp2 = 11,
    kAivatOwnForcedDi = 12,
    kAivatOppForcedToSelf = 13,
    kAivatOppForcedToOther = 14,
    kAivatOwnDrawnDanger = 15,
    kAivatOppDrawnChance = 16,
    kAivatKanDora = 17,
    kAivatDealShanten = 18,
    kAivatDealDora = 19,
};

struct alignas(16) AivatLaneState {
    float accum[kAivatChannels];
    std::uint32_t last_deal_key;
    std::uint32_t last_draw_key;
    std::uint32_t last_ura_deal_key;
    std::uint8_t last_n_kan_doras;
    std::uint8_t hero_seat;
    std::uint8_t pad0;
    std::uint8_t pad1;
};

}  // namespace mahcu
