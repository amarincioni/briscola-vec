//! Batched engine: structure-of-arrays over `EnvState`, observation/mask
//! encoding and the one-shot `step` that owns auto-reset.

use crate::cards::*;
use crate::env::*;

// ---------------------------------------------------------------------------
// Observation layout (version 1). Keep in sync with docs/obs.md and
// python/briscola_vec/obs.py.
// ---------------------------------------------------------------------------

pub const OBS_VERSION: u32 = 1;
pub const OBS_DIM: usize = 171;

pub const OFF_HAND: usize = 0; // 40: own hand one-hot
pub const OFF_TABLE: usize = 40; // 40: leader's table card one-hot (zeros if leading)
pub const OFF_SEEN: usize = 80; // 40: public seen cards one-hot
pub const OFF_BRISCOLA_SUIT: usize = 120; // 4: briscola suit one-hot
pub const OFF_BRISCOLA_CARD: usize = 124; // 40: exposed briscola one-hot while in stock
pub const OFF_OWN_POINTS: usize = 164; // 1: own points / 120
pub const OFF_OPP_POINTS: usize = 165; // 1: opponent points / 120
pub const OFF_STOCK_FRAC: usize = 166; // 1: stock cards remaining / 34
pub const OFF_TRICK_FRAC: usize = 167; // 1: current trick number (1..20) / 20
pub const OFF_IS_LEADER: usize = 168; // 1: acting seat leads this trick
pub const OFF_OWN_HAND_SIZE: usize = 169; // 1: own hand size / 3
pub const OFF_OPP_HAND_SIZE: usize = 170; // 1: opponent hand size / 3

const _: () = assert!(OFF_OPP_HAND_SIZE + 1 == OBS_DIM);

/// Encode the observation of `env` from the point of view of `env.next_seat`
/// into `out` (length `OBS_DIM`). If no seat is to act (finished game without
/// auto-reset), `out` is all zeros.
#[inline]
pub fn encode_obs(env: &EnvState, out: &mut [f32]) {
    debug_assert_eq!(out.len(), OBS_DIM);
    let p = out.as_mut_ptr();
    // SAFETY: `out` has OBS_DIM elements; all offsets below stay in bounds
    // (one-hot indices are card ids < 40, suit < 4, scalars are fixed).
    unsafe {
        std::ptr::write_bytes(p, 0, OBS_DIM);
        if env.next_seat >= 2 {
            return;
        }
        let me = env.next_seat as usize;
        let opp = 1 - me;

        let mut m = env.hands[me];
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            *p.add(OFF_HAND + c) = 1.0;
            m &= m - 1;
        }

        if env.table_card != NONE_CARD {
            *p.add(OFF_TABLE + env.table_card as usize) = 1.0;
        }

        let mut m = env.seen;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            *p.add(OFF_SEEN + c) = 1.0;
            m &= m - 1;
        }

        *p.add(OFF_BRISCOLA_SUIT + env.briscola_suit as usize) = 1.0;

        // The exposed briscola is face-up only while it is still in the stock;
        // it is the last card drawn (stock_len reaches 0 when it is taken).
        if env.stock_len > 0 {
            *p.add(OFF_BRISCOLA_CARD + env.briscola_card as usize) = 1.0;
        }

        *p.add(OFF_OWN_POINTS) = env.points[me] as f32 / 120.0;
        *p.add(OFF_OPP_POINTS) = env.points[opp] as f32 / 120.0;
        *p.add(OFF_STOCK_FRAC) = env.stock_len as f32 / 34.0;
        *p.add(OFF_TRICK_FRAC) = (env.tricks_done as f32 + 1.0) / 20.0;
        *p.add(OFF_IS_LEADER) = if env.table_card == NONE_CARD { 1.0 } else { 0.0 };
        *p.add(OFF_OWN_HAND_SIZE) = env.hands[me].count_ones() as f32 / 3.0;
        *p.add(OFF_OPP_HAND_SIZE) = env.hands[opp].count_ones() as f32 / 3.0;
    }
}

/// Legal-action mask (1 = card is in the acting seat's hand), length 40.
#[inline]
pub fn encode_mask(env: &EnvState, out: &mut [u8]) {
    debug_assert_eq!(out.len(), NUM_CARDS);
    out.fill(0);
    if env.next_seat >= 2 {
        return;
    }
    let mut m = env.hands[env.next_seat as usize];
    while m != 0 {
        let c = m.trailing_zeros() as usize;
        out[c] = 1;
        m &= m - 1;
    }
}

// ---------------------------------------------------------------------------
// Batched stepping
// ---------------------------------------------------------------------------

/// Output slices for one batched step / reset. All slices are caller-owned
/// (preallocated NumPy arrays in the Python binding) and must have the stated
/// lengths for `n` environments:
///
/// * `obs`: `n * OBS_DIM` (optional: `None` runs engine-only)
/// * `mask`: `n * 40` (optional: `None` runs engine-only)
/// * `next_seat`: `n`
/// * `done`: `n` (0/1)
/// * `rewards`: `n * 2`
/// * `points`: `n * 2`
/// * `trick_winner`: `n`
pub struct StepBuffers<'a> {
    pub obs: Option<&'a mut [f32]>,
    pub mask: Option<&'a mut [u8]>,
    pub next_seat: &'a mut [u8],
    pub done: &'a mut [u8],
    pub rewards: &'a mut [f32],
    pub points: &'a mut [u16],
    pub trick_winner: &'a mut [u8],
}

impl<'a> StepBuffers<'a> {
    pub fn assert_len(&self, n: usize) {
        assert!(self.next_seat.len() == n);
        assert!(self.done.len() == n);
        assert!(self.rewards.len() == 2 * n);
        assert!(self.points.len() == 2 * n);
        assert!(self.trick_winner.len() == n);
        assert!(self.obs.as_ref().map_or(true, |o| o.len() == n * OBS_DIM));
        assert!(self.mask.as_ref().map_or(true, |m| m.len() == n * NUM_CARDS));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetError {
    SeedLengthMismatch { expected: usize, got: usize },
}

/// A batch of independent 2-player Briscola games.
///
/// The batch never reallocates after construction and every slot is driven by
/// its own RNG stream (`game_seed(slot_seed, env_index, game_counter)`), so a
/// slot's trajectory does not depend on the other slots or the batch size.
pub struct VecBriscola {
    pub envs: Vec<EnvState>,
    /// Per-slot base seed for the current stream of games.
    pub slot_seeds: Vec<u64>,
    /// Seed passed to the constructor (used by `reset(None)`).
    pub base_seed: u64,
    pub reward: RewardMode,
    pub auto_reset: bool,
}

impl VecBriscola {
    /// Create `num_envs` slots and immediately deal game 0 into every slot.
    pub fn new(num_envs: usize, seed: u64, reward: RewardMode, auto_reset: bool) -> Self {
        let mut envs = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            envs.push(EnvState::from_new_game(seed, i as u64, 0));
        }
        Self {
            envs,
            slot_seeds: vec![seed; num_envs],
            base_seed: seed,
            reward,
            auto_reset,
        }
    }

    #[inline]
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Re-deal every slot at `game_counter = 0`. With `seeds = None` each slot
    /// uses the constructor seed; with `Some(seeds)` slot `i` uses `seeds[i]`
    /// as its base seed (also for its later auto-reset games).
    pub fn reset(&mut self, seeds: Option<&[u64]>) -> Result<(), ResetError> {
        let n = self.envs.len();
        match seeds {
            Some(s) => {
                if s.len() != n {
                    return Err(ResetError::SeedLengthMismatch {
                        expected: n,
                        got: s.len(),
                    });
                }
                self.slot_seeds.copy_from_slice(s);
            }
            None => self.slot_seeds.fill(self.base_seed),
        }
        for (i, env) in self.envs.iter_mut().enumerate() {
            env.new_game(self.slot_seeds[i], i as u64, 0);
        }
        Ok(())
    }

    /// Fill reset outputs: fresh obs/mask/next_seat; done=false, rewards=0,
    /// points=0, trick_winner=NO_SEAT (trick open).
    pub fn encode_reset(&self, mut out: StepBuffers) {
        self.step_assert_buffers(&out);
        let n = self.envs.len();
        {
            let mut obs = out.obs.as_deref_mut();
            let mut mask = out.mask.as_deref_mut();
            for i in 0..n {
                let env = &self.envs[i];
                if let Some(o) = obs.as_deref_mut() {
                    encode_obs(env, &mut o[i * OBS_DIM..(i + 1) * OBS_DIM]);
                }
                if let Some(m) = mask.as_deref_mut() {
                    encode_mask(env, &mut m[i * NUM_CARDS..(i + 1) * NUM_CARDS]);
                }
                out.next_seat[i] = env.next_seat;
                out.done[i] = 0;
                out.rewards[2 * i] = 0.0;
                out.rewards[2 * i + 1] = 0.0;
                out.points[2 * i] = 0;
                out.points[2 * i + 1] = 0;
                out.trick_winner[i] = NO_SEAT;
            }
        }
    }

    /// Encode `obs`, `mask` and `next_seat` for the *current* state of every
    /// slot without changing any state (and without touching `done`,
    /// `rewards`, `points` or `trick_winner`).
    pub fn encode_observe(&self, mut out: StepBuffers) {
        self.step_assert_buffers(&out);
        let n = self.envs.len();
        let mut obs = out.obs.as_deref_mut();
        let mut mask = out.mask.as_deref_mut();
        for i in 0..n {
            let env = &self.envs[i];
            if let Some(o) = obs.as_deref_mut() {
                encode_obs(env, &mut o[i * OBS_DIM..(i + 1) * OBS_DIM]);
            }
            if let Some(m) = mask.as_deref_mut() {
                encode_mask(env, &mut m[i * NUM_CARDS..(i + 1) * NUM_CARDS]);
            }
            out.next_seat[i] = env.next_seat;
        }
    }

    /// Validate every action before mutating anything. Returns the first
    /// offending slot. On `Err`, no slot has been stepped.
    pub fn validate(&self, actions: &[i64]) -> Result<(), StepError> {
        let n = self.envs.len();
        if actions.len() != n {
            return Err(StepError {
                env: n,
                action: actions.len() as i64,
                reason: StepErrorReason::BadBatchSize,
            });
        }
        for (i, env) in self.envs.iter().enumerate() {
            let a = actions[i];
            if !(0..NUM_CARDS as i64).contains(&a) {
                return Err(StepError {
                    env: i,
                    action: a,
                    reason: StepErrorReason::CardOutOfRange,
                });
            }
            if env.done {
                return Err(StepError {
                    env: i,
                    action: a,
                    reason: StepErrorReason::GameOver,
                });
            }
            let hand = env.hands[env.next_seat as usize];
            if (hand >> a) & 1 == 0 {
                return Err(StepError {
                    env: i,
                    action: a,
                    reason: StepErrorReason::CardNotInHand,
                });
            }
        }
        Ok(())
    }

    /// Step all slots by one decision each. `actions[i]` is the card id the
    /// acting seat of slot `i` plays. Validates all actions first: on `Err`
    /// the batch is unchanged.
    ///
    /// For each slot: the action is played, the trick is resolved if it became
    /// complete, points update, cards are drawn, and the next seat to act is
    /// the trick winner (or the other seat while the trick is still open).
    ///
    /// Rewards depend on the reward mode:
    /// * `Win` / `Margin` (terminal): zero on every non-terminal step; on the
    ///   step that ends the game they hold the terminal reward for both seats.
    /// * `TrickPoints` / `TrickMargin` (dense, per trick): on every step that
    ///   completes a trick the winner gets `trick_points / 120` (loser `0`) or
    ///   `+trick_points / 120` / `-trick_points / 120` respectively; steps
    ///   where the leader just plays return `[0.0, 0.0]`.
    ///
    /// Auto-reset (`self.auto_reset`): when a slot's game ends, `done`,
    /// `rewards`, `points` and `trick_winner` report the finished game, while
    /// `obs`, `mask` and `next_seat` already describe the freshly dealt next
    /// game. Without auto-reset the finished slot keeps `done = 1` forever
    /// (until `reset`) and returns zero obs/mask with `next_seat = NO_SEAT`.
    pub fn step(&mut self, actions: &[i64], mut out: StepBuffers) -> Result<(), StepError> {
        self.step_assert_buffers(&out);
        self.validate(actions)?;
        let n = self.envs.len();
        let auto_reset = self.auto_reset;
        let reward_mode = self.reward;

        let mut obs = out.obs.as_deref_mut();
        let mut mask = out.mask.as_deref_mut();

        for i in 0..n {
            let env = &mut self.envs[i];
            let card = actions[i] as u8;
            let points_before = env.points;
            let trick_winner = env.play(card);

            out.trick_winner[i] = trick_winner;
            let rewards_idx = 2 * i;
            out.points[rewards_idx] = env.points[0];
            out.points[rewards_idx + 1] = env.points[1];

            // Rewards: terminal modes pay only on `done`; dense modes pay the
            // trick's points on every step that completes a trick (the step's
            // trick points are exactly what the winner's total just gained).
            let r = if reward_mode.is_dense() {
                let trick_points = if trick_winner < 2 {
                    env.points[trick_winner as usize] - points_before[trick_winner as usize]
                } else {
                    0
                };
                trick_rewards(reward_mode, trick_points, trick_winner)
            } else if env.done {
                terminal_rewards(reward_mode, env.points)
            } else {
                [0.0, 0.0]
            };
            out.rewards[rewards_idx] = r[0];
            out.rewards[rewards_idx + 1] = r[1];

            if env.done {
                out.done[i] = 1;
                if auto_reset {
                    let next_counter = env.game_counter + 1;
                    env.new_game(self.slot_seeds[i], i as u64, next_counter);
                    if let Some(o) = obs.as_deref_mut() {
                        encode_obs(env, &mut o[i * OBS_DIM..(i + 1) * OBS_DIM]);
                    }
                    if let Some(m) = mask.as_deref_mut() {
                        encode_mask(env, &mut m[i * NUM_CARDS..(i + 1) * NUM_CARDS]);
                    }
                    out.next_seat[i] = env.next_seat;
                } else {
                    if let Some(o) = obs.as_deref_mut() {
                        o[i * OBS_DIM..(i + 1) * OBS_DIM].fill(0.0);
                    }
                    if let Some(m) = mask.as_deref_mut() {
                        m[i * NUM_CARDS..(i + 1) * NUM_CARDS].fill(0);
                    }
                    out.next_seat[i] = NO_SEAT;
                }
            } else {
                out.done[i] = 0;
                if let Some(o) = obs.as_deref_mut() {
                    encode_obs(env, &mut o[i * OBS_DIM..(i + 1) * OBS_DIM]);
                }
                if let Some(m) = mask.as_deref_mut() {
                    encode_mask(env, &mut m[i * NUM_CARDS..(i + 1) * NUM_CARDS]);
                }
                out.next_seat[i] = env.next_seat;
            }
        }
        Ok(())
    }

    #[inline]
    fn step_assert_buffers(&self, out: &StepBuffers) {
        debug_assert!(out.next_seat.len() == self.envs.len());
        debug_assert!(out.done.len() == self.envs.len());
        debug_assert!(out.rewards.len() == 2 * self.envs.len());
        debug_assert!(out.points.len() == 2 * self.envs.len());
        debug_assert!(out.trick_winner.len() == self.envs.len());
        debug_assert!(out
            .obs
            .as_ref()
            .map_or(true, |o| o.len() == self.envs.len() * OBS_DIM));
        debug_assert!(out
            .mask
            .as_ref()
            .map_or(true, |m| m.len() == self.envs.len() * NUM_CARDS));
        let _ = out;
    }
}
