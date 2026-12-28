// CUDA backend for briscola-vec: device-resident batched Briscola engine.
//
// Design
// ------
// * One `GpuEnvState` per env slot lives in device memory (fixed-size, no
//   heap). Slots are fully independent and each has its own SplitMix64 stream
//   seeded exactly like the Rust core: game_seed(slot_seed, env_index, counter).
// * `step` is one kernel launch over slots (one thread per slot) + one
//   warp-per-slot observation/mask encode kernel. Every output tensor lives on
//   the device and is written in place; nothing is copied to the host in the
//   fast path.
// * `reset` deals fresh games with one kernel (one thread per slot) + encode.
// * The game rules, RNG, observation layout and reward formulas mirror
//   crates/briscola-core bit-for-bit; tests/test_cuda.py cross-checks full
//   trajectories against the CPU Rust engine through tests/reference.py.
// * Validation: the kernel always checks action legality for memory safety
//   (illegal slots are left unmodified and recorded in err_code/err_action).
//   With debug=true the host runs a validate kernel first, syncs the error
//   buffers and raises the same ValueError as the CPU engine *before* any
//   state mutation. With debug=false (training) there is no sync.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int NUM_CARDS = 40;
constexpr int NUM_SUITS = 4;
constexpr int NUM_RANKS = 10;
constexpr int OBS_DIM = 171;
constexpr int STOCK_SIZE = 34;
constexpr uint8_t NONE_CARD = 40;
constexpr uint8_t NO_SEAT = 2;
constexpr uint8_t NUM_TRICKS = 20;
constexpr uint8_t RESULT_UNDECIDED = 255;

constexpr int REWARD_WIN = 0;
constexpr int REWARD_MARGIN = 1;
constexpr int REWARD_TRICK_POINTS = 2;
constexpr int REWARD_TRICK_MARGIN = 3;

// Offsets in the policy observation (keep in sync with obs.py / vec.rs).
constexpr int OFF_HAND = 0;
constexpr int OFF_TABLE = 40;
constexpr int OFF_SEEN = 80;
constexpr int OFF_BRISCOLA_SUIT = 120;
constexpr int OFF_BRISCOLA_CARD = 124;
constexpr int OFF_OWN_POINTS = 164;
constexpr int OFF_OPP_POINTS = 165;
constexpr int OFF_STOCK_FRAC = 166;
constexpr int OFF_TRICK_FRAC = 167;
constexpr int OFF_IS_LEADER = 168;
constexpr int OFF_OWN_HAND_SIZE = 169;
constexpr int OFF_OPP_HAND_SIZE = 170;

struct __align__(8) GpuEnvState {
    uint64_t hands[2];
    uint64_t seen;
    uint64_t stock_mask;
    uint64_t game_counter;
    uint64_t rng_state;
    uint8_t stock[STOCK_SIZE];
    uint8_t stock_len;
    uint8_t briscola_card;
    uint8_t briscola_suit;
    uint8_t table_card;
    uint8_t leader;
    uint8_t next_seat;
    uint8_t tricks_done;
    uint8_t last_trick_winner;
    uint8_t done;
    uint8_t result;
    uint16_t points[2];
};

// ---------------------------------------------------------------------------
// Device helpers (ports of cards.rs / rng.rs / env.rs)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint8_t card_points(uint8_t c) {
    uint8_t s = (uint8_t)(c % NUM_RANKS);
    if (s == 0) return 11;
    if (s == 1) return 10;
    if (s == 2) return 4;
    if (s == 3) return 3;
    if (s == 4) return 2;
    return 0;
}

__device__ __forceinline__ bool card_is_trump(uint8_t c, uint8_t briscola_suit) {
    return (uint8_t)(c / NUM_RANKS) == briscola_suit;
}

__device__ __forceinline__ bool trick_follower_wins(
    uint8_t briscola_suit, uint8_t led, uint8_t follow) {
    bool led_trump = card_is_trump(led, briscola_suit);
    bool follow_trump = card_is_trump(follow, briscola_suit);
    if (led_trump || follow_trump) {
        if (led_trump && follow_trump) {
            return (follow % NUM_RANKS) < (led % NUM_RANKS);
        }
        return follow_trump;
    }
    bool same_suit = (follow / NUM_RANKS) == (led / NUM_RANKS);
    return same_suit && ((follow % NUM_RANKS) < (led % NUM_RANKS));
}

__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t game_seed(
    uint64_t base, uint64_t env_index, uint64_t game_counter) {
    uint64_t h = mix64(base + 0x9E3779B97F4A7C15ULL);
    h = mix64(h ^ (env_index * 0xD1B54A32D192ED03ULL));
    h = mix64(h ^ (game_counter * 0x94D049BB133111EBULL));
    return h;
}

__device__ __forceinline__ uint64_t rng_next(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    return mix64(state);
}

__device__ __forceinline__ uint32_t rng_bounded(uint64_t& state, uint32_t bound) {
    uint32_t x = (uint32_t)rng_next(state);
    uint64_t m = (uint64_t)x * (uint64_t)bound;
    uint32_t low = (uint32_t)m;
    if (low < bound) {
        uint32_t threshold = (uint32_t)(0u - bound) % bound;
        while (low < threshold) {
            x = (uint32_t)rng_next(state);
            m = (uint64_t)x * (uint64_t)bound;
            low = (uint32_t)m;
        }
    }
    return (uint32_t)(m >> 32);
}

__device__ __forceinline__ void new_game(
    GpuEnvState* s, uint64_t base_seed, uint64_t env_index, uint64_t game_counter) {
    uint64_t rng_state = game_seed(base_seed, env_index, game_counter);

    uint8_t deck[NUM_CARDS];
#pragma unroll
    for (int i = 0; i < NUM_CARDS; i++) deck[i] = (uint8_t)i;
    for (int i = NUM_CARDS - 1; i >= 1; i--) {
        uint32_t j = rng_bounded(rng_state, (uint32_t)(i + 1));
        uint8_t tmp = deck[i];
        deck[i] = deck[j];
        deck[j] = tmp;
    }

    uint64_t h0 = 0;
    for (int k = 0; k < 3; k++) h0 |= 1ULL << deck[k];
    uint64_t h1 = 0;
    for (int k = 3; k < 6; k++) h1 |= 1ULL << deck[k];

    uint8_t briscola_card = deck[6];
    s->stock[0] = briscola_card;
    for (int k = 0; k < STOCK_SIZE - 1; k++) s->stock[k + 1] = deck[7 + k];

    uint64_t stock_mask = 0;
    for (int k = 0; k < STOCK_SIZE; k++) stock_mask |= 1ULL << s->stock[k];

    uint8_t leader = (uint8_t)rng_bounded(rng_state, 2);

    s->hands[0] = h0;
    s->hands[1] = h1;
    s->seen = 1ULL << briscola_card;
    s->stock_mask = stock_mask;
    s->stock_len = (uint8_t)STOCK_SIZE;
    s->briscola_card = briscola_card;
    s->briscola_suit = (uint8_t)(briscola_card / NUM_RANKS);
    s->table_card = NONE_CARD;
    s->leader = leader;
    s->next_seat = leader;
    s->points[0] = 0;
    s->points[1] = 0;
    s->tricks_done = 0;
    s->last_trick_winner = NO_SEAT;
    s->done = 0;
    s->result = RESULT_UNDECIDED;
    s->game_counter = game_counter;
    s->rng_state = rng_state;
}

__device__ __forceinline__ void terminal_rewards(
    int mode, uint16_t p0, uint16_t p1, float& r0, float& r1) {
    if (mode == REWARD_WIN) {
        if (p0 > p1) {
            r0 = 1.0f;
            r1 = -1.0f;
        } else if (p1 > p0) {
            r0 = -1.0f;
            r1 = 1.0f;
        } else {
            r0 = 0.0f;
            r1 = 0.0f;
        }
    } else {
        float d = (float)((int)p0 - (int)p1) / 120.0f;
        r0 = d;
        r1 = -d;
    }
}

__device__ __forceinline__ void trick_rewards(
    int mode, uint16_t trick_points, uint8_t winner, float& r0, float& r1) {
    if (winner >= 2) {
        r0 = 0.0f;
        r1 = 0.0f;
        return;
    }
    float v = (float)trick_points / 120.0f;
    if (mode == REWARD_TRICK_POINTS) {
        if (winner == 0) {
            r0 = v;
            r1 = 0.0f;
        } else {
            r0 = 0.0f;
            r1 = v;
        }
    } else if (mode == REWARD_TRICK_MARGIN) {
        if (winner == 0) {
            r0 = v;
            r1 = -v;
        } else {
            r0 = -v;
            r1 = v;
        }
    } else {
        r0 = 0.0f;
        r1 = 0.0f;
    }
}

// Port of greedy_card (env.rs). Returns 255 if the hand is empty.
__device__ __forceinline__ uint8_t greedy_card(
    uint64_t hand, uint8_t table, uint8_t briscola_suit) {
    if (hand == 0) return 255;
    if (table == NONE_CARD) {
        uint64_t m = hand;
        bool found = false;
        uint8_t best = 0;
        uint8_t b0 = 0, b1 = 0, b2 = 0;
        while (m != 0) {
            uint8_t c = (uint8_t)(__ffsll((long long)m) - 1);
            m &= m - 1;
            if (card_is_trump(c, briscola_suit)) continue;
            uint8_t k0 = card_points(c);
            uint8_t k1 = (uint8_t)(9 - (c % NUM_RANKS));
            uint8_t k2 = (uint8_t)(39 - c);
            bool better =
                !found ||
                (k0 > b0) ||
                (k0 == b0 && (k1 > b1 || (k1 == b1 && k2 > b2)));
            if (better) {
                found = true;
                b0 = k0;
                b1 = k1;
                b2 = k2;
                best = c;
            }
        }
        if (found) return best;
        m = hand;
        best = 0;
        b0 = 255;
        b1 = 255;
        b2 = 255;
        while (m != 0) {
            uint8_t c = (uint8_t)(__ffsll((long long)m) - 1);
            m &= m - 1;
            uint8_t k0 = card_points(c);
            uint8_t k1 = (uint8_t)(9 - (c % NUM_RANKS));
            uint8_t k2 = c;
            bool better =
                (k0 < b0) ||
                (k0 == b0 && (k1 < b1 || (k1 == b1 && k2 < b2)));
            if (better) {
                b0 = k0;
                b1 = k1;
                b2 = k2;
                best = c;
            }
        }
        return best;
    }

    uint64_t m = hand;
    bool have_winner = false;
    uint8_t best_w = 0, bw0 = 255, bw1 = 255, bw2 = 255;
    uint8_t best_l = 0, bl0 = 255, bl1 = 255, bl2 = 255;
    while (m != 0) {
        uint8_t c = (uint8_t)(__ffsll((long long)m) - 1);
        m &= m - 1;
        uint8_t k0 = card_points(c);
        uint8_t k1 = (uint8_t)(9 - (c % NUM_RANKS));
        uint8_t k2 = c;
        bool lt_l =
            (k0 < bl0) ||
            (k0 == bl0 && (k1 < bl1 || (k1 == bl1 && k2 < bl2)));
        if (lt_l) {
            bl0 = k0;
            bl1 = k1;
            bl2 = k2;
            best_l = c;
        }
        if (trick_follower_wins(briscola_suit, table, c)) {
            bool lt_w =
                !have_winner ||
                (k0 < bw0) ||
                (k0 == bw0 && (k1 < bw1 || (k1 == bw1 && k2 < bw2)));
            if (lt_w) {
                have_winner = true;
                bw0 = k0;
                bw1 = k1;
                bw2 = k2;
                best_w = c;
            }
        }
    }
    return have_winner ? best_w : best_l;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Validate only: write 0 (ok), 1 (out of range), 2 (game over), 3 (not in hand)
// plus the offending action for each slot.
__global__ void validate_kernel(
    const GpuEnvState* __restrict__ states,
    const int64_t* __restrict__ actions,
    int n,
    uint8_t* __restrict__ err_code,
    int64_t* __restrict__ err_action) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        const GpuEnvState* s = states + i;
        int64_t a = actions[i];
        uint8_t code = 0;
        if (a < 0 || a >= NUM_CARDS) {
            code = 1;
        } else if (s->done) {
            code = 2;
        } else if (((s->hands[s->next_seat] >> (uint8_t)a) & 1ULL) == 0) {
            code = 3;
        }
        err_code[i] = code;
        err_action[i] = a;
    }
}

__global__ void reset_kernel(
    GpuEnvState* __restrict__ states,
    const uint64_t* __restrict__ slot_seeds,
    int n,
    uint8_t* __restrict__ done_out,
    float* __restrict__ rewards_out,
    int16_t* __restrict__ points_out,
    uint8_t* __restrict__ trick_winner_out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        new_game(states + i, slot_seeds[i], (uint64_t)i, 0);
        done_out[i] = 0;
        rewards_out[2 * i] = 0.0f;
        rewards_out[2 * i + 1] = 0.0f;
        points_out[2 * i] = 0;
        points_out[2 * i + 1] = 0;
        trick_winner_out[i] = NO_SEAT;
    }
}

__global__ void step_kernel(
    GpuEnvState* __restrict__ states,
    const uint64_t* __restrict__ slot_seeds,
    const int64_t* __restrict__ actions,
    int n,
    int reward_mode,
    bool auto_reset,
    uint8_t* __restrict__ done_out,
    float* __restrict__ rewards_out,
    int16_t* __restrict__ points_out,
    uint8_t* __restrict__ trick_winner_out,
    uint8_t* __restrict__ err_code,
    int64_t* __restrict__ err_action) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        GpuEnvState* s = states + i;
        int64_t a = actions[i];
        uint8_t code = 0;
        if (a < 0 || a >= NUM_CARDS) {
            code = 1;
        } else if (s->done) {
            code = 2;
        } else if (((s->hands[s->next_seat] >> (uint8_t)a) & 1ULL) == 0) {
            code = 3;
        }
        if (code != 0) {
            err_code[i] = code;
            err_action[i] = a;
            done_out[i] = s->done ? 1 : 0;
            rewards_out[2 * i] = 0.0f;
            rewards_out[2 * i + 1] = 0.0f;
            points_out[2 * i] = (int16_t)s->points[0];
            points_out[2 * i + 1] = (int16_t)s->points[1];
            trick_winner_out[i] = NO_SEAT;
            continue;
        }
        err_code[i] = 0;
        err_action[i] = a;

        uint8_t card = (uint8_t)a;
        uint8_t actor = s->next_seat;
        uint64_t bit = 1ULL << card;
        s->hands[actor] ^= bit;
        s->seen |= bit;

        uint8_t trick_winner = NO_SEAT;
        uint16_t trick_pts = 0;

        if (s->table_card == NONE_CARD) {
            s->table_card = card;
            s->next_seat = (uint8_t)(1 - actor);
        } else {
            uint8_t led = s->table_card;
            uint8_t leader = s->leader;
            bool follower_wins = trick_follower_wins(s->briscola_suit, led, card);
            uint8_t winner = follower_wins ? (uint8_t)(1 - leader) : leader;
            uint8_t loser = (uint8_t)(1 - winner);
            trick_pts = (uint16_t)(card_points(led) + card_points(card));
            s->points[winner] = (uint16_t)(s->points[winner] + trick_pts);

            if (s->stock_len > 0) {
                uint8_t pos = (uint8_t)(s->stock_len - 1);
                uint8_t c = s->stock[pos];
                s->stock_len = pos;
                s->stock_mask &= ~(1ULL << c);
                s->hands[winner] |= 1ULL << c;
            }
            if (s->stock_len > 0) {
                uint8_t pos = (uint8_t)(s->stock_len - 1);
                uint8_t c = s->stock[pos];
                s->stock_len = pos;
                s->stock_mask &= ~(1ULL << c);
                s->hands[loser] |= 1ULL << c;
            }

            s->tricks_done = (uint8_t)(s->tricks_done + 1);
            s->table_card = NONE_CARD;
            s->last_trick_winner = winner;
            if (s->tricks_done == NUM_TRICKS) {
                s->done = 1;
                s->next_seat = NO_SEAT;
                if (s->points[0] > s->points[1]) {
                    s->result = 0;
                } else if (s->points[1] > s->points[0]) {
                    s->result = 1;
                } else {
                    s->result = 2;
                }
            } else {
                s->leader = winner;
                s->next_seat = winner;
            }
            trick_winner = winner;
        }

        float r0 = 0.0f;
        float r1 = 0.0f;
        if (reward_mode >= REWARD_TRICK_POINTS) {
            trick_rewards(reward_mode, trick_pts, trick_winner, r0, r1);
        } else if (s->done) {
            terminal_rewards(reward_mode, s->points[0], s->points[1], r0, r1);
        }

        trick_winner_out[i] = trick_winner;
        points_out[2 * i] = (int16_t)s->points[0];
        points_out[2 * i + 1] = (int16_t)s->points[1];
        rewards_out[2 * i] = r0;
        rewards_out[2 * i + 1] = r1;
        done_out[i] = s->done ? 1 : 0;

        if (s->done && auto_reset) {
            new_game(s, slot_seeds[i], (uint64_t)i, s->game_counter + 1);
        }
    }
}

// Encode obs [n, 171] and mask [n, 40] (plus next_seat [n]) from the state.
// One warp per slot; lanes write consecutive columns -> coalesced stores.
__global__ void encode_kernel(
    const GpuEnvState* __restrict__ states,
    float* __restrict__ obs,
    uint8_t* __restrict__ mask,
    uint8_t* __restrict__ next_seat_out,
    int n) {
    int lane = threadIdx.x & 31;
    int warp_in_block = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    int slot = blockIdx.x * warps_per_block + warp_in_block;
    int stride = gridDim.x * warps_per_block;

    for (; slot < n; slot += stride) {
        const GpuEnvState* s = states + slot;
        uint8_t next_seat = s->next_seat;
        if (lane == 0) next_seat_out[slot] = next_seat;
        float* o = obs + (size_t)slot * OBS_DIM;
        uint8_t* m = mask + (size_t)slot * NUM_CARDS;

        if (next_seat >= 2) {
            for (int c = lane; c < OBS_DIM; c += 32) o[c] = 0.0f;
            for (int c = lane; c < NUM_CARDS; c += 32) m[c] = 0;
            continue;
        }

        int me = next_seat;
        int opp = 1 - me;
        uint64_t my_hand = s->hands[me];
        uint64_t opp_hand = s->hands[opp];
        uint8_t table = s->table_card;
        uint64_t seen = s->seen;
        uint8_t bris_suit = s->briscola_suit;
        uint8_t bris_card = s->briscola_card;
        uint8_t stock_len = s->stock_len;
        float my_pts = (float)s->points[me] / 120.0f;
        float opp_pts = (float)s->points[opp] / 120.0f;
        float stock_frac = (float)stock_len / 34.0f;
        float trick_frac = ((float)s->tricks_done + 1.0f) / 20.0f;
        float my_cnt = (float)__popcll(my_hand) / 3.0f;
        float opp_cnt = (float)__popcll(opp_hand) / 3.0f;

        for (int c = lane; c < OBS_DIM; c += 32) {
            float v;
            if (c < OFF_TABLE) {
                v = (float)((my_hand >> c) & 1ULL);
            } else if (c < OFF_SEEN) {
                v = (c - OFF_TABLE == table) ? 1.0f : 0.0f;
            } else if (c < OFF_BRISCOLA_SUIT) {
                v = (float)((seen >> (c - OFF_SEEN)) & 1ULL);
            } else if (c < OFF_BRISCOLA_CARD) {
                v = (c - OFF_BRISCOLA_SUIT == bris_suit) ? 1.0f : 0.0f;
            } else if (c < OFF_OWN_POINTS) {
                v = (stock_len > 0 && c - OFF_BRISCOLA_CARD == bris_card) ? 1.0f : 0.0f;
            } else if (c == OFF_OWN_POINTS) {
                v = my_pts;
            } else if (c == OFF_OPP_POINTS) {
                v = opp_pts;
            } else if (c == OFF_STOCK_FRAC) {
                v = stock_frac;
            } else if (c == OFF_TRICK_FRAC) {
                v = trick_frac;
            } else if (c == OFF_IS_LEADER) {
                v = (table == NONE_CARD) ? 1.0f : 0.0f;
            } else if (c == OFF_OWN_HAND_SIZE) {
                v = my_cnt;
            } else {
                v = opp_cnt;
            }
            o[c] = v;
        }
        for (int c = lane; c < NUM_CARDS; c += 32) {
            m[c] = (uint8_t)((my_hand >> c) & 1ULL);
        }
    }
}

__global__ void greedy_kernel(
    const GpuEnvState* __restrict__ states,
    int n,
    int64_t* __restrict__ out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        const GpuEnvState* s = states + i;
        if (s->next_seat >= 2) {
            out[i] = 255;
        } else {
            out[i] = (int64_t)greedy_card(
                s->hands[s->next_seat], s->table_card, s->briscola_suit);
        }
    }
}

__global__ void privileged_kernel(
    const GpuEnvState* __restrict__ states,
    int n,
    uint8_t* __restrict__ opp_hand,
    uint8_t* __restrict__ stock_order,
    uint8_t* __restrict__ stock_len_out,
    uint8_t* __restrict__ next_seat_out) {
    int lane = threadIdx.x & 31;
    int warp_in_block = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    int slot = blockIdx.x * warps_per_block + warp_in_block;
    int stride = gridDim.x * warps_per_block;
    for (; slot < n; slot += stride) {
        const GpuEnvState* s = states + slot;
        if (lane == 0) {
            stock_len_out[slot] = s->stock_len;
            next_seat_out[slot] = s->next_seat;
        }
        uint64_t opp_mask = 0;
        if (s->next_seat < 2) {
            opp_mask = s->hands[1 - s->next_seat];
        }
        uint8_t* oh = opp_hand + (size_t)slot * NUM_CARDS;
        for (int c = lane; c < NUM_CARDS; c += 32) {
            oh[c] = (uint8_t)((opp_mask >> c) & 1ULL);
        }
        uint8_t* so = stock_order + (size_t)slot * STOCK_SIZE;
        uint8_t len = s->stock_len;
        for (int k = lane; k < STOCK_SIZE; k += 32) {
            so[k] = (k < len) ? s->stock[len - 1 - k] : 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

constexpr int BLOCK_STEP = 128;
constexpr int BLOCK_ENCODE = 256;  // 8 warps (8 slots) per block

inline int64_t u64_to_i64(uint64_t v) {
    int64_t r;
    std::memcpy(&r, &v, sizeof(r));
    return r;
}

inline cudaStream_t current_stream() {
    return at::cuda::getCurrentCUDAStream().stream();
}

struct OutBuf {
    torch::Tensor obs;
    torch::Tensor mask;
    torch::Tensor next_seat;
    torch::Tensor done;
    torch::Tensor rewards;
    torch::Tensor points;
    torch::Tensor trick_winner;
};

struct BriscolaCuda {
    int n;
    uint64_t base_seed;
    int reward_mode;
    bool auto_reset;
    bool debug;
    torch::Device device;

    torch::Tensor states;      // uint8 [n * sizeof(GpuEnvState)]
    torch::Tensor slot_seeds;  // int64 [n] (bit pattern of uint64 seeds)
    torch::Tensor err_code;    // uint8 [n]
    torch::Tensor err_action;  // int64 [n]
    OutBuf out[2];
    int cur = 0;

    BriscolaCuda(int num_envs, uint64_t seed, int reward, bool auto_reset_, bool debug_,
                 std::string device_str)
        : n(num_envs),
          base_seed(seed),
          reward_mode(reward),
          auto_reset(auto_reset_),
          debug(debug_),
          device(torch::Device(device_str)) {
        if (n < 1) {
            throw std::invalid_argument("num_envs must be >= 1");
        }
        if (!device.is_cuda()) {
            throw std::invalid_argument("TorchBriscola requires a CUDA device");
        }
        c10::cuda::CUDAGuard guard(device);
        auto opts = torch::TensorOptions().device(device);
        states = torch::empty(
            {(int64_t)n * (int64_t)sizeof(GpuEnvState)}, opts.dtype(torch::kUInt8));
        slot_seeds = torch::full({n}, u64_to_i64(base_seed), opts.dtype(torch::kInt64));
        err_code = torch::zeros({n}, opts.dtype(torch::kUInt8));
        err_action = torch::zeros({n}, opts.dtype(torch::kInt64));

        for (int b = 0; b < 2; b++) {
            out[b].obs = torch::empty({n, OBS_DIM}, opts.dtype(torch::kFloat32));
            out[b].mask = torch::empty({n, NUM_CARDS}, opts.dtype(torch::kBool));
            out[b].next_seat = torch::empty({n}, opts.dtype(torch::kUInt8));
            out[b].done = torch::empty({n}, opts.dtype(torch::kBool));
            out[b].rewards = torch::empty({n, 2}, opts.dtype(torch::kFloat32));
            out[b].points = torch::empty({n, 2}, opts.dtype(torch::kInt16));
            out[b].trick_winner = torch::empty({n}, opts.dtype(torch::kUInt8));
        }
        // Note: the constructor leaves game 0 dealt in every slot (like the
        // Rust core), but outputs are only materialised by reset()/observe().
        launch_reset_core();
    }

    GpuEnvState* d_states() {
        return reinterpret_cast<GpuEnvState*>(states.data_ptr<uint8_t>());
    }
    const GpuEnvState* d_states_const() const {
        return reinterpret_cast<const GpuEnvState*>(states.data_ptr<uint8_t>());
    }
    const uint64_t* d_seeds() const {
        return reinterpret_cast<const uint64_t*>(slot_seeds.data_ptr<int64_t>());
    }

    void launch_reset_core() {
        OutBuf& b = out[cur];
        reset_kernel<<<(n + BLOCK_STEP - 1) / BLOCK_STEP, BLOCK_STEP, 0,
                       at::cuda::getCurrentCUDAStream(device.index())>>>(
            d_states(), d_seeds(), n,
            reinterpret_cast<uint8_t*>(b.done.data_ptr<bool>()), b.rewards.data_ptr<float>(),
            b.points.data_ptr<int16_t>(), b.trick_winner.data_ptr<uint8_t>());
    }

    void launch_encode(OutBuf& b) {
        int warps_per_block = BLOCK_ENCODE / 32;
        int blocks = (n + warps_per_block - 1) / warps_per_block;
        encode_kernel<<<blocks, BLOCK_ENCODE, 0, current_stream()>>>(
            d_states_const(), b.obs.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(b.mask.data_ptr<bool>()), b.next_seat.data_ptr<uint8_t>(), n);
    }

    void launch_step(OutBuf& b, const torch::Tensor& actions) {
        int blocks = (n + BLOCK_STEP - 1) / BLOCK_STEP;
        step_kernel<<<blocks, BLOCK_STEP, 0, current_stream()>>>(
            d_states(), d_seeds(), actions.data_ptr<int64_t>(), n, reward_mode,
            auto_reset, reinterpret_cast<uint8_t*>(b.done.data_ptr<bool>()), b.rewards.data_ptr<float>(),
            b.points.data_ptr<int16_t>(), b.trick_winner.data_ptr<uint8_t>(),
            err_code.data_ptr<uint8_t>(), err_action.data_ptr<int64_t>());
    }

    void launch_validate(const torch::Tensor& actions) {
        int blocks = (n + BLOCK_STEP - 1) / BLOCK_STEP;
        validate_kernel<<<blocks, BLOCK_STEP, 0, current_stream()>>>(
            d_states_const(), actions.data_ptr<int64_t>(), n,
            err_code.data_ptr<uint8_t>(), err_action.data_ptr<int64_t>());
    }

    void check_errors() {
        auto code_cpu = err_code.to(torch::kCPU);
        auto act_cpu = err_action.to(torch::kCPU);
        const uint8_t* code = code_cpu.data_ptr<uint8_t>();
        const int64_t* act = act_cpu.data_ptr<int64_t>();
        for (int i = 0; i < n; i++) {
            uint8_t c = code[i];
            if (c == 0) continue;
            std::string msg;
            if (c == 1) {
                msg = "env " + std::to_string(i) + ": invalid action " +
                      std::to_string(act[i]) + ": card ids must be in 0..39";
            } else if (c == 2) {
                msg = "env " + std::to_string(i) +
                      ": game is over and auto_reset=False; call reset() before "
                      "stepping again";
            } else {
                msg = "env " + std::to_string(i) + ": invalid action " +
                      std::to_string(act[i]) +
                      ": card is not in the acting seat's hand";
            }
            throw std::invalid_argument(msg);
        }
    }

    using StepTuple = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
                                 torch::Tensor, torch::Tensor, torch::Tensor,
                                 torch::Tensor>;

    // Returns tuple of tensors for the buffer that was just written.
    StepTuple reset(const c10::optional<torch::Tensor>& seeds) {
        c10::cuda::CUDAGuard guard(device);
        if (seeds.has_value()) {
            auto s = seeds.value();
            if (s.dim() != 1 || s.size(0) != n) {
                throw std::invalid_argument(
                    "seeds must have length " + std::to_string(n));
            }
            if (s.scalar_type() != torch::kInt64) {
                s = s.to(torch::kInt64);
            }
            slot_seeds.copy_(s.to(device));
        } else {
            slot_seeds.fill_(u64_to_i64(base_seed));
        }
        cur ^= 1;
        launch_reset_core();
        launch_encode(out[cur]);
        return StepTuple(out[cur].obs, out[cur].mask, out[cur].next_seat,
                         out[cur].done, out[cur].rewards, out[cur].points,
                         out[cur].trick_winner);
    }

    StepTuple step(torch::Tensor actions) {
        c10::cuda::CUDAGuard guard(device);
        if (!actions.is_cuda() || actions.device() != device) {
            throw std::invalid_argument("actions must be a CUDA tensor on the env device");
        }
        if (actions.dim() != 1 || actions.size(0) != n) {
            throw std::invalid_argument(
                "actions must have shape (" + std::to_string(n) + ",)");
        }
        if (actions.scalar_type() != torch::kInt64) {
            actions = actions.to(torch::kInt64);
        }
        if (!actions.is_contiguous()) {
            actions = actions.contiguous();
        }
        if (debug) {
            launch_validate(actions);
            check_errors();
        }
        cur ^= 1;
        OutBuf& b = out[cur];
        launch_step(b, actions);
        launch_encode(b);
        return StepTuple(b.obs, b.mask, b.next_seat, b.done, b.rewards, b.points,
                         b.trick_winner);
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> observe() {
        c10::cuda::CUDAGuard guard(device);
        cur ^= 1;
        OutBuf& b = out[cur];
        launch_encode(b);
        return std::make_tuple(b.obs, b.mask, b.next_seat);
    }

    torch::Tensor greedy_actions() {
        c10::cuda::CUDAGuard guard(device);
        auto out = torch::empty({n}, torch::TensorOptions().device(device).dtype(torch::kInt64));
        int blocks = (n + BLOCK_STEP - 1) / BLOCK_STEP;
        greedy_kernel<<<blocks, BLOCK_STEP, 0, current_stream()>>>(
            d_states_const(), n, out.data_ptr<int64_t>());
        return out;
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> privileged() {
        c10::cuda::CUDAGuard guard(device);
        auto opts = torch::TensorOptions().device(device);
        auto opp_hand = torch::empty({n, NUM_CARDS}, opts.dtype(torch::kBool));
        auto stock_order = torch::empty({n, STOCK_SIZE}, opts.dtype(torch::kUInt8));
        auto stock_len = torch::empty({n}, opts.dtype(torch::kUInt8));
        auto next_seat = torch::empty({n}, opts.dtype(torch::kUInt8));
        int warps_per_block = BLOCK_ENCODE / 32;
        int blocks = (n + warps_per_block - 1) / warps_per_block;
        privileged_kernel<<<blocks, BLOCK_ENCODE, 0, current_stream()>>>(
            d_states_const(), n, (uint8_t*)opp_hand.data_ptr<bool>(),
            stock_order.data_ptr<uint8_t>(), stock_len.data_ptr<uint8_t>(),
            next_seat.data_ptr<uint8_t>());
        return std::make_tuple(opp_hand, stock_order, stock_len, next_seat);
    }

    // Debug / parity helper: unpack every slot's full state into CPU tensors.
    // Key names match the CPU binding; Python wrapper converts dtypes.
    pybind11::dict full_state() {
        c10::cuda::CUDAGuard guard(device);
        auto cpu = states.to(torch::kCPU);
        const GpuEnvState* s = reinterpret_cast<const GpuEnvState*>(cpu.data_ptr<uint8_t>());
        auto U8 = torch::TensorOptions().dtype(torch::kUInt8);
        auto I16 = torch::TensorOptions().dtype(torch::kInt16);
        auto I64 = torch::TensorOptions().dtype(torch::kInt64);
        auto BOOL = torch::TensorOptions().dtype(torch::kBool);

        auto hands = torch::zeros({n, 2, NUM_CARDS}, BOOL);
        auto stock_order = torch::zeros({n, STOCK_SIZE}, U8);
        auto stock_len = torch::empty({n}, U8);
        auto briscola_card = torch::empty({n}, U8);
        auto briscola_suit = torch::empty({n}, U8);
        auto table_card = torch::empty({n}, U8);
        auto leader = torch::empty({n}, U8);
        auto next_seat = torch::empty({n}, U8);
        auto points = torch::empty({n, 2}, I16);
        auto tricks_done = torch::empty({n}, U8);
        auto last_trick_winner = torch::empty({n}, U8);
        auto done = torch::empty({n}, BOOL);
        auto result = torch::empty({n}, U8);
        auto seen_mask = torch::empty({n}, I64);
        auto stock_mask = torch::empty({n}, I64);
        auto game_counter = torch::empty({n}, I64);
        auto rng_state = torch::empty({n}, I64);

        auto* ph = hands.data_ptr<bool>();
        auto* pso = stock_order.data_ptr<uint8_t>();
        auto* psl = stock_len.data_ptr<uint8_t>();
        auto* pbc = briscola_card.data_ptr<uint8_t>();
        auto* pbs = briscola_suit.data_ptr<uint8_t>();
        auto* ptc = table_card.data_ptr<uint8_t>();
        auto* pld = leader.data_ptr<uint8_t>();
        auto* pns = next_seat.data_ptr<uint8_t>();
        auto* ppt = points.data_ptr<int16_t>();
        auto* ptd = tricks_done.data_ptr<uint8_t>();
        auto* plw = last_trick_winner.data_ptr<uint8_t>();
        auto* pdn = done.data_ptr<bool>();
        auto* prs = result.data_ptr<uint8_t>();
        auto* psm = seen_mask.data_ptr<int64_t>();
        auto* pkm = stock_mask.data_ptr<int64_t>();
        auto* pgc = game_counter.data_ptr<int64_t>();
        auto* prg = rng_state.data_ptr<int64_t>();

        for (int i = 0; i < n; i++) {
            const GpuEnvState& e = s[i];
            for (int seat = 0; seat < 2; seat++) {
                uint64_t m = e.hands[seat];
                while (m) {
                    int c = __builtin_ctzll(m);
                    ph[(i * 2 + seat) * NUM_CARDS + c] = true;
                    m &= m - 1;
                }
            }
            for (int k = 0; k < e.stock_len; k++) {
                pso[i * STOCK_SIZE + k] = e.stock[e.stock_len - 1 - k];
            }
            psl[i] = e.stock_len;
            pbc[i] = e.briscola_card;
            pbs[i] = e.briscola_suit;
            ptc[i] = e.table_card;
            pld[i] = e.leader;
            pns[i] = e.next_seat;
            ppt[2 * i] = (int16_t)e.points[0];
            ppt[2 * i + 1] = (int16_t)e.points[1];
            ptd[i] = e.tricks_done;
            plw[i] = e.last_trick_winner;
            pdn[i] = e.done != 0;
            prs[i] = e.result;
            psm[i] = (int64_t)e.seen;
            pkm[i] = (int64_t)e.stock_mask;
            pgc[i] = (int64_t)e.game_counter;
            prg[i] = (int64_t)e.rng_state;
        }

        pybind11::dict d;
        d["hands"] = hands;
        d["stock_order"] = stock_order;
        d["stock_len"] = stock_len;
        d["briscola_card"] = briscola_card;
        d["briscola_suit"] = briscola_suit;
        d["table_card"] = table_card;
        d["leader"] = leader;
        d["next_seat"] = next_seat;
        d["points"] = points;
        d["tricks_done"] = tricks_done;
        d["last_trick_winner"] = last_trick_winner;
        d["done"] = done;
        d["result"] = result;
        d["seen_mask"] = seen_mask;
        d["stock_mask"] = stock_mask;
        d["game_counter"] = game_counter;
        d["rng_state"] = rng_state;
        return d;
    }
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<BriscolaCuda>(m, "BriscolaCuda")
        .def(pybind11::init<int, uint64_t, int, bool, bool, std::string>(),
             pybind11::arg("num_envs"), pybind11::arg("seed"),
             pybind11::arg("reward"), pybind11::arg("auto_reset"),
             pybind11::arg("debug"), pybind11::arg("device"))
        .def("reset", &BriscolaCuda::reset, pybind11::arg("seeds") = pybind11::none())
        .def("step", &BriscolaCuda::step)
        .def("observe", &BriscolaCuda::observe)
        .def("greedy_actions", &BriscolaCuda::greedy_actions)
        .def("privileged", &BriscolaCuda::privileged)
        .def("full_state", &BriscolaCuda::full_state);
    m.attr("OBS_DIM") = OBS_DIM;
    m.attr("NUM_CARDS") = NUM_CARDS;
}
