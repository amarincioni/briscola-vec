//! Fixed-size, `Copy` state of one Briscola game plus the pure state machine.

use crate::cards::*;
use crate::rng::{game_seed, Rng};

pub const NO_SEAT: u8 = 2;
pub const NUM_TRICKS: u8 = 20;
pub const STOCK_SIZE: usize = 34;
pub const HAND_START: u8 = 3;
pub const RESULT_UNDECIDED: u8 = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewardMode {
    /// Terminal only: +1 winner, -1 loser, 0 tie (per seat).
    Win,
    /// Terminal only: (own points - opponent points) / 120 per seat.
    Margin,
    /// Dense per trick: the trick winner receives `trick_points / 120` on the
    /// step that completes the trick, the loser receives 0. Not zero-sum.
    /// A seat's return over a game equals its final points / 120.
    TrickPoints,
    /// Dense per trick: the trick winner receives `+trick_points / 120` and
    /// the loser `-trick_points / 120` on the step that completes the trick.
    /// Zero-sum on every step; the return over a game equals `Margin`.
    TrickMargin,
}

impl RewardMode {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "win" => Some(RewardMode::Win),
            "margin" => Some(RewardMode::Margin),
            "trick_points" => Some(RewardMode::TrickPoints),
            "trick_margin" => Some(RewardMode::TrickMargin),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            RewardMode::Win => "win",
            RewardMode::Margin => "margin",
            RewardMode::TrickPoints => "trick_points",
            RewardMode::TrickMargin => "trick_margin",
        }
    }

    /// Dense modes emit a reward on every step that completes a trick.
    #[inline]
    pub fn is_dense(self) -> bool {
        matches!(self, RewardMode::TrickPoints | RewardMode::TrickMargin)
    }

    /// Whether the two seats' rewards sum to zero on every step. Only
    /// `TrickPoints` is not zero-sum (its two-seat sum is the trick's points).
    #[inline]
    pub fn is_zero_sum(self) -> bool {
        !matches!(self, RewardMode::TrickPoints)
    }
}

/// Why a step request was rejected. Validation runs before any state is
/// mutated, so after an `Err` every slot is left untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepErrorReason {
    /// Card id outside 0..40.
    CardOutOfRange,
    /// Card id is valid but not in the acting seat's hand.
    CardNotInHand,
    /// Slot's game is over and `auto_reset` is false.
    GameOver,
    /// `actions.len()` differs from the number of environments.
    BadBatchSize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepError {
    pub env: usize,
    pub action: i64,
    pub reason: StepErrorReason,
}

/// Complete state of one game. Around 112 bytes, no heap allocations.
#[derive(Clone, Copy)]
pub struct EnvState {
    /// Bitmask of cards held by each seat (`hand[seat]`, bit `card`).
    pub hands: [u64; 2],
    /// Publicly known cards: exposed briscola + every card played to the table.
    pub seen: u64,
    /// Bitmask of cards currently in the stock (includes the briscola).
    pub stock_mask: u64,
    /// Stock stack: `stock[0]` is the briscola (drawn last), `stock[stock_len - 1]`
    /// is drawn next.
    pub stock: [u8; STOCK_SIZE],
    pub stock_len: u8,
    pub briscola_card: u8,
    pub briscola_suit: u8,
    /// Leader's card on the table, or `NONE_CARD` while a new trick is led.
    pub table_card: u8,
    /// Leader of the current (or most recent) trick.
    pub leader: u8,
    /// Seat to act next; `NO_SEAT` only when the game is over and the slot was
    /// not auto-reset.
    pub next_seat: u8,
    pub points: [u16; 2],
    /// Completed tricks, 0..=20.
    pub tricks_done: u8,
    /// Winner of the most recently completed trick (`NO_SEAT` before trick 1).
    pub last_trick_winner: u8,
    pub done: bool,
    /// 0 / 1 / 2 (tie) once done, `RESULT_UNDECIDED` otherwise.
    pub result: u8,
    /// Number of games this slot has already finished (0 for the first game).
    pub game_counter: u64,
    /// SplitMix64 stream for the current game (only consumed while dealing).
    pub rng: Rng,
}

impl EnvState {
    /// Deal a fresh game into this state. `game_counter` is the number of
    /// games already finished by the slot (0 for the first game).
    pub fn new_game(&mut self, base_seed: u64, env_index: u64, game_counter: u64) {
        let mut rng = Rng::new(game_seed(base_seed, env_index, game_counter));

        let mut deck = [0u8; NUM_CARDS];
        let mut i = 0;
        while i < NUM_CARDS {
            deck[i] = i as u8;
            i += 1;
        }
        rng.shuffle_40(&mut deck);

        let mut h0 = 0u64;
        let mut k = 0;
        while k < 3 {
            h0 |= 1u64 << deck[k];
            k += 1;
        }
        let mut h1 = 0u64;
        while k < 6 {
            h1 |= 1u64 << deck[k];
            k += 1;
        }

        let briscola_card = deck[6];
        let mut stock = [0u8; STOCK_SIZE];
        stock[0] = briscola_card; // bottom of the stock, drawn last
        let mut s = 0;
        while s < STOCK_SIZE - 1 {
            stock[s + 1] = deck[7 + s];
            s += 1;
        }
        let mut stock_mask = 0u64;
        let mut s = 0;
        while s < STOCK_SIZE {
            stock_mask |= 1u64 << stock[s];
            s += 1;
        }

        let leader = rng.bounded(2) as u8;

        self.hands = [h0, h1];
        self.seen = 1u64 << briscola_card; // the exposed briscola is public from the start
        self.stock_mask = stock_mask;
        self.stock = stock;
        self.stock_len = STOCK_SIZE as u8;
        self.briscola_card = briscola_card;
        self.briscola_suit = briscola_card / NUM_RANKS as u8;
        self.table_card = NONE_CARD;
        self.leader = leader;
        self.next_seat = leader;
        self.points = [0, 0];
        self.tricks_done = 0;
        self.last_trick_winner = NO_SEAT;
        self.done = false;
        self.result = RESULT_UNDECIDED;
        self.game_counter = game_counter;
        self.rng = rng;
    }

    /// Create a fresh state for a new game.
    pub fn from_new_game(base_seed: u64, env_index: u64, game_counter: u64) -> Self {
        // Placeholder values; `new_game` overwrites every field.
        let mut st = EnvState {
            hands: [0; 2],
            seen: 0,
            stock_mask: 0,
            stock: [0; STOCK_SIZE],
            stock_len: 0,
            briscola_card: 0,
            briscola_suit: 0,
            table_card: NONE_CARD,
            leader: 0,
            next_seat: NO_SEAT,
            points: [0; 2],
            tricks_done: 0,
            last_trick_winner: NO_SEAT,
            done: true,
            result: RESULT_UNDECIDED,
            game_counter: 0,
            rng: Rng::new(0),
        };
        st.new_game(base_seed, env_index, game_counter);
        st
    }

    /// Build a state from explicit parts (debug / testing helper). The stock
    /// is given in stack layout: `stock_stack[0]` is the briscola at the
    /// bottom (drawn last), `stock_stack[len - 1]` is drawn next.
    /// `seen` is initialised to the exposed briscola only.
    pub fn from_parts(
        hand0: u64,
        hand1: u64,
        stock_stack: &[u8],
        briscola_card: u8,
        table_card: u8,
        leader: u8,
        points: [u16; 2],
        tricks_done: u8,
    ) -> EnvState {
        assert!(stock_stack.len() <= STOCK_SIZE);
        assert!((briscola_card as usize) < NUM_CARDS);
        assert!(briscola_card / NUM_RANKS as u8 <= 3);
        assert!(leader < 2);
        assert!(table_card <= NONE_CARD);
        assert!(tricks_done <= NUM_TRICKS);
        let mut st = EnvState::from_new_game(0, 0, 0);
        st.hands = [hand0, hand1];
        for (k, &c) in stock_stack.iter().enumerate() {
            assert!((c as usize) < NUM_CARDS);
            st.stock[k] = c;
        }
        st.stock[stock_stack.len()..].fill(0);
        st.stock_len = stock_stack.len() as u8;
        st.stock_mask = stock_stack.iter().fold(0u64, |m, &c| m | (1u64 << c));
        st.briscola_card = briscola_card;
        st.briscola_suit = briscola_card / NUM_RANKS as u8;
        st.seen = 1u64 << briscola_card;
        st.table_card = table_card;
        st.leader = leader;
        st.next_seat = if table_card == NONE_CARD { leader } else { 1 - leader };
        st.points = points;
        st.tricks_done = tricks_done;
        st.last_trick_winner = NO_SEAT;
        st.done = false;
        st.result = RESULT_UNDECIDED;
        if tricks_done == NUM_TRICKS {
            st.done = true;
            st.next_seat = NO_SEAT;
            st.result = if points[0] > points[1] {
                0
            } else if points[1] > points[0] {
                1
            } else {
                2
            };
        }
        st
    }

    /// Pop the top of the stock (the briscola is the last card popped).
    #[inline(always)]
    fn draw(&mut self) -> u8 {
        let pos = (self.stock_len - 1) as usize;
        let card = self.stock[pos];
        self.stock_len -= 1;
        self.stock_mask &= !(1u64 << card);
        card
    }

    /// Play `card` for `next_seat`. The caller guarantees that the game is not
    /// over and that `card` is in the acting seat's hand.
    ///
    /// Returns the winner of the trick just completed, or `NO_SEAT` when the
    /// trick is still open (the leader just played).
    #[inline]
    pub fn play(&mut self, card: u8) -> u8 {
        debug_assert!(!self.done);
        debug_assert!(self.next_seat < 2);
        debug_assert!((self.hands[self.next_seat as usize] >> card) & 1 == 1);

        let actor = self.next_seat as usize;
        let bit = 1u64 << card;
        self.hands[actor] ^= bit;
        self.seen |= bit;

        // Leading a new trick.
        if self.table_card == NONE_CARD {
            self.table_card = card;
            self.next_seat = (1 - actor) as u8;
            return NO_SEAT;
        }

        // Follower's play: resolve the trick.
        let led = self.table_card;
        let leader = self.leader as usize;
        let follower_wins = trick_follower_wins(self.briscola_suit, led, card);
        let winner = if follower_wins { 1 - leader } else { leader };
        let loser = 1 - winner;
        self.points[winner] +=
            (CARD_POINTS[led as usize] as u16) + (CARD_POINTS[card as usize] as u16);

        // Draw phase: winner first, then loser, only while the stock is non-empty.
        if self.stock_len > 0 {
            let c = self.draw();
            self.hands[winner] |= 1u64 << c;
        }
        if self.stock_len > 0 {
            let c = self.draw();
            self.hands[loser] |= 1u64 << c;
        }

        self.tricks_done += 1;
        self.table_card = NONE_CARD;
        self.last_trick_winner = winner as u8;

        if self.tricks_done == NUM_TRICKS {
            self.done = true;
            self.next_seat = NO_SEAT;
            self.result = if self.points[0] > self.points[1] {
                0
            } else if self.points[1] > self.points[0] {
                1
            } else {
                2
            };
        } else {
            self.leader = winner as u8;
            self.next_seat = winner as u8;
        }
        winner as u8
    }

    /// Documented 1-ply greedy policy (see docs/rules.md). Returns 255 if no
    /// seat is to act.
    #[inline]
    pub fn greedy_action(&self) -> u8 {
        if self.next_seat >= 2 {
            return 255;
        }
        greedy_card(
            self.hands[self.next_seat as usize],
            self.table_card,
            self.briscola_suit,
        )
    }
}

/// Terminal reward for both seats (used by the terminal-only modes `Win` and
/// `Margin`). For the dense modes this returns the terminal values as well
/// (tie / margin) so it stays useful for analysis, but `step` uses
/// [`trick_rewards`] for them instead.
#[inline]
pub fn terminal_rewards(mode: RewardMode, points: [u16; 2]) -> [f32; 2] {
    match mode {
        RewardMode::Win => {
            if points[0] > points[1] {
                [1.0, -1.0]
            } else if points[1] > points[0] {
                [-1.0, 1.0]
            } else {
                [0.0, 0.0]
            }
        }
        RewardMode::Margin | RewardMode::TrickMargin | RewardMode::TrickPoints => {
            let d = (points[0] as i32 - points[1] as i32) as f32 / 120.0;
            [d, -d]
        }
    }
}

/// Per-step rewards for the two seats on a step that completed a trick worth
/// `trick_points` points won by seat `winner` (0 or 1).
///
/// Returns `[0.0, 0.0]` for the terminal-only modes (`Win`, `Margin`), for
/// `winner == NO_SEAT` (trick still open) and for a trick worth 0 points.
#[inline]
pub fn trick_rewards(mode: RewardMode, trick_points: u16, winner: u8) -> [f32; 2] {
    if winner >= 2 {
        return [0.0, 0.0];
    }
    let v = trick_points as f32 / 120.0;
    match mode {
        RewardMode::TrickPoints => {
            if winner == 0 {
                [v, 0.0]
            } else {
                [0.0, v]
            }
        }
        RewardMode::TrickMargin => {
            if winner == 0 {
                [v, -v]
            } else {
                [-v, v]
            }
        }
        RewardMode::Win | RewardMode::Margin => [0.0, 0.0],
    }
}

/// Greedy card choice given the acting hand bitmask, the table card
/// (`NONE_CARD` when leading) and the briscola suit.
///
/// Following: play the lowest-point winning card if one exists, else the
/// lowest-point card. Ties: lower points, then weaker card (larger s), then
/// smaller card id.
/// Leading: play the highest-point non-trump if any (ties: stronger card,
/// then smaller id); if only trumps are held, play the lowest-point trump
/// (ties: weaker card, then smaller id).
#[inline]
pub fn greedy_card(hand: u64, table: u8, briscola_suit: u8) -> u8 {
    if hand == 0 {
        return 255;
    }
    if table == NONE_CARD {
        // Leading: lexicographic MAX of (points, 9 - s, 39 - id) over non-trumps.
        let mut m = hand;
        let mut found = false;
        let mut best = 0u8;
        let mut best_key = (0u8, 0u8, 0u8);
        while m != 0 {
            let c = m.trailing_zeros() as u8;
            m &= m - 1;
            if card_is_trump(c, briscola_suit) {
                continue;
            }
            let key = (
                CARD_POINTS[c as usize],
                9 - CARD_STRENGTH[c as usize],
                39 - c,
            );
            if !found || key > best_key {
                found = true;
                best_key = key;
                best = c;
            }
        }
        if found {
            return best;
        }
        // Only trumps: lexicographic MIN of (points, 9 - s, id).
        let mut m = hand;
        let mut best = 0u8;
        let mut best_key = (u8::MAX, u8::MAX, u8::MAX);
        while m != 0 {
            let c = m.trailing_zeros() as u8;
            m &= m - 1;
            let key = (
                CARD_POINTS[c as usize],
                9 - CARD_STRENGTH[c as usize],
                c,
            );
            if key < best_key {
                best_key = key;
                best = c;
            }
        }
        return best;
    }

    // Following: key order = lowest points, weakest card, smallest id.
    let mut m = hand;
    let mut have_winner = false;
    let mut best_winner = 0u8;
    let mut best_winner_key = (u8::MAX, u8::MAX, u8::MAX);
    let mut best_loser = 0u8;
    let mut best_loser_key = (u8::MAX, u8::MAX, u8::MAX);
    while m != 0 {
        let c = m.trailing_zeros() as u8;
        m &= m - 1;
        let key = (
            CARD_POINTS[c as usize],
            9 - CARD_STRENGTH[c as usize],
            c,
        );
        if key < best_loser_key {
            best_loser_key = key;
            best_loser = c;
        }
        if trick_follower_wins(briscola_suit, table, c) && key < best_winner_key {
            best_winner_key = key;
            best_winner = c;
            have_winner = true;
        }
    }
    if have_winner {
        best_winner
    } else {
        best_loser
    }
}

impl core::fmt::Debug for EnvState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EnvState")
            .field("hands", &self.hands)
            .field("seen", &self.seen)
            .field("stock_len", &self.stock_len)
            .field("briscola_card", &self.briscola_card)
            .field("table_card", &self.table_card)
            .field("leader", &self.leader)
            .field("next_seat", &self.next_seat)
            .field("points", &self.points)
            .field("tricks_done", &self.tricks_done)
            .field("done", &self.done)
            .field("result", &self.result)
            .field("game_counter", &self.game_counter)
            .finish()
    }
}
