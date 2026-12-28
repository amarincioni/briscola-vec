//! Card constants and compile-time lookup tables.
//!
//! Card id = `suit * 10 + s`; `s` is the strength index (0 = strongest:
//! A, 3, K, Q, J, 7, 6, 5, 4, 2).

pub const NUM_CARDS: usize = 40;
pub const NUM_SUITS: usize = 4;
pub const NUM_RANKS: usize = 10;
/// Sentinel for "no card" (table empty while leading).
pub const NONE_CARD: u8 = 40;
/// Total points in the deck.
pub const DECK_POINTS: u16 = 120;

pub const POINTS_BY_S: [u8; NUM_RANKS] = [11, 10, 4, 3, 2, 0, 0, 0, 0, 0];

const fn build_points() -> [u8; NUM_CARDS] {
    let mut t = [0u8; NUM_CARDS];
    let mut c = 0;
    while c < NUM_CARDS {
        t[c] = POINTS_BY_S[c % NUM_RANKS];
        c += 1;
    }
    t
}

const fn build_suits() -> [u8; NUM_CARDS] {
    let mut t = [0u8; NUM_CARDS];
    let mut c = 0;
    while c < NUM_CARDS {
        t[c] = (c / NUM_RANKS) as u8;
        c += 1;
    }
    t
}

const fn build_strengths() -> [u8; NUM_CARDS] {
    let mut t = [0u8; NUM_CARDS];
    let mut c = 0;
    while c < NUM_CARDS {
        t[c] = (c % NUM_RANKS) as u8;
        c += 1;
    }
    t
}

/// Points of each card id.
pub const CARD_POINTS: [u8; NUM_CARDS] = build_points();
/// Suit of each card id (`card / 10`).
pub const CARD_SUIT: [u8; NUM_CARDS] = build_suits();
/// Strength index of each card id (`card % 10`, 0 = strongest).
pub const CARD_STRENGTH: [u8; NUM_CARDS] = build_strengths();

const fn non_trump_follower_wins(led: u8, follow: u8) -> bool {
    // Neither card is trump: follower wins only by matching the led suit with
    // a strictly stronger card (smaller s).
    let same_suit = (follow / 10) == (led / 10);
    same_suit && (follow % 10) < (led % 10)
}

const fn build_trick_table() -> [[u8; NUM_CARDS * NUM_CARDS]; NUM_SUITS] {
    let mut table = [[0u8; NUM_CARDS * NUM_CARDS]; NUM_SUITS];
    let mut trump = 0usize;
    while trump < NUM_SUITS {
        let mut led = 0u8;
        while (led as usize) < NUM_CARDS {
            let led_trump = (led as usize) / NUM_RANKS == trump;
            let mut follow = 0u8;
            while (follow as usize) < NUM_CARDS {
                let follow_trump = (follow as usize) / NUM_RANKS == trump;
                let follower_wins = if led_trump || follow_trump {
                    if led_trump && follow_trump {
                        // Higher-strength trump (smaller s) wins.
                        (follow % 10) < (led % 10)
                    } else {
                        // The only trump beats a non-trump.
                        follow_trump
                    }
                } else {
                    non_trump_follower_wins(led, follow)
                };
                table[trump][led as usize * NUM_CARDS + follow as usize] = follower_wins as u8;
                follow += 1;
            }
            led += 1;
        }
        trump += 1;
    }
    table
}

/// `TRICK_TABLE[briscola_suit][led * 40 + follow]` is 1 iff the follower wins
/// the trick, 0 iff the leader wins.
pub static TRICK_TABLE: [[u8; NUM_CARDS * NUM_CARDS]; NUM_SUITS] = build_trick_table();

/// Whether the follower wins the trick.
#[inline(always)]
pub fn trick_follower_wins(briscola_suit: u8, led: u8, follow: u8) -> bool {
    debug_assert!((led as usize) < NUM_CARDS && (follow as usize) < NUM_CARDS);
    // SAFETY: `briscola_suit` is always in 0..4 and led/follow in 0..40.
    unsafe {
        *TRICK_TABLE
            .get_unchecked(briscola_suit as usize)
            .get_unchecked(led as usize * NUM_CARDS + follow as usize)
            != 0
    }
}

#[inline(always)]
pub fn card_is_trump(card: u8, briscola_suit: u8) -> bool {
    card / NUM_RANKS as u8 == briscola_suit
}
