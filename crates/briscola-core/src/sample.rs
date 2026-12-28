//! One-shot full-game sampler used for benchmarking and quick sanity checks.

use crate::env::EnvState;
use crate::vec::VecBriscola;

/// Built-in policies for `sample_games`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Uniform random legal card.
    Random,
    /// Documented 1-ply greedy heuristic (`greedy_action`).
    Greedy,
}

impl Policy {
    pub fn from_name(name: &str) -> Option<Policy> {
        match name {
            "random" => Some(Policy::Random),
            "greedy" => Some(Policy::Greedy),
            _ => None,
        }
    }
}

/// Play `num_games` complete games from scratch without any Python or NumPy
/// involvement. Game `g` is dealt to `game_seed(seed, 0, g)`; the `Random`
/// policy keeps drawing from that same SplitMix64 stream after the deal.
///
/// `points` must have length `2 * num_games`, `results` length `num_games`.
/// `results[g]` is 0 (seat 0 won), 1 (seat 1 won) or 2 (60-60 tie).
pub fn sample_games(
    num_games: usize,
    seed: u64,
    policy: Policy,
    points: &mut [u16],
    results: &mut [u8],
) {
    assert!(points.len() >= 2 * num_games);
    assert!(results.len() >= num_games);
    for g in 0..num_games {
        let mut env = EnvState::from_new_game(seed, 0, g as u64);
        while !env.done {
            let card = match policy {
                Policy::Random => {
                    let hand = env.hands[env.next_seat as usize];
                    let mut k = env.rng.bounded(hand.count_ones());
                    let mut m = hand;
                    while k > 0 {
                        m &= m - 1;
                        k -= 1;
                    }
                    m.trailing_zeros() as u8
                }
                Policy::Greedy => env.greedy_action(),
            };
            env.play(card);
        }
        points[2 * g] = env.points[0];
        points[2 * g + 1] = env.points[1];
        results[g] = env.result;
    }
}

/// Engine-only benchmark helper: drive an already constructed batch for
/// `steps` steps with uniformly random legal actions, writing outcomes into
/// the provided info buffers (no observation encoding). `vec.auto_reset` must
/// be enabled so that no slot is ever left in the done state.
///
/// This mirrors the Python `step_engine` path without any binding overhead.
pub fn bench_engine_steps(
    vec: &mut VecBriscola,
    steps: usize,
    rng: &mut crate::rng::Rng,
    actions: &mut [i64],
    out: &mut crate::vec::StepBuffers,
) {
    let n = vec.envs.len();
    for _ in 0..steps {
        for i in 0..n {
            let env = &vec.envs[i];
            let hand = env.hands[env.next_seat as usize];
            let mut k = rng.bounded(hand.count_ones());
            let mut m = hand;
            while k > 0 {
                m &= m - 1;
                k -= 1;
            }
            actions[i] = m.trailing_zeros() as i64;
        }
        vec.step(
            actions,
            crate::vec::StepBuffers {
                obs: out.obs.as_deref_mut(),
                mask: out.mask.as_deref_mut(),
                next_seat: &mut *out.next_seat,
                done: &mut *out.done,
                rewards: &mut *out.rewards,
                points: &mut *out.points,
                trick_winner: &mut *out.trick_winner,
            },
        )
        .expect("bench actions are always legal");
    }
}
