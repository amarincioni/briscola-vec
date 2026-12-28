//! Plain-text debug renderer for a single `EnvState` (no graphics, no UI).

use crate::cards::*;
use crate::env::*;
use std::fmt::Write;

pub const SUIT_NAMES: [&str; 4] = ["Denari", "Coppe", "Spade", "Bastoni"];
pub const RANK_NAMES: [&str; 10] = ["A", "3", "K", "Q", "J", "7", "6", "5", "4", "2"];

/// Short display name of a card, e.g. `"A of Spade"`.
pub fn card_name(card: u8) -> String {
    if (card as usize) >= NUM_CARDS {
        return format!("<invalid card {card}>");
    }
    format!(
        "{} of {}",
        RANK_NAMES[(card % NUM_RANKS as u8) as usize],
        SUIT_NAMES[(card / NUM_RANKS as u8) as usize]
    )
}

fn fmt_cards(mask: u64) -> String {
    let mut m = mask;
    let mut first = true;
    let mut out = String::new();
    while m != 0 {
        let c = m.trailing_zeros() as u8;
        m &= m - 1;
        if !first {
            out.push_str(", ");
        }
        first = false;
        out.push_str(&card_name(c));
    }
    if first {
        out.push_str("(empty)");
    }
    out
}

/// Multi-line, human-readable dump of the complete state (including hidden
/// information). Debugging aid; the format is not a stable API.
pub fn render_env(env: &EnvState) -> String {
    let mut s = String::new();
    let briscola_name = card_name(env.briscola_card);
    let _ = writeln!(
        s,
        "Briscola: {} (trumps: {}) | Trick {}/{} | Stock: {} card(s)",
        briscola_name,
        SUIT_NAMES[env.briscola_suit as usize],
        env.tricks_done.min(NUM_TRICKS) as u32 + if env.done { 0 } else { 1 },
        NUM_TRICKS,
        env.stock_len
    );
    let _ = writeln!(
        s,
        "Scores: seat 0 = {}, seat 1 = {}",
        env.points[0], env.points[1]
    );
    match env.table_card {
        NONE_CARD => {
            let _ = writeln!(s, "Table: (empty)");
        }
        c => {
            let _ = writeln!(s, "Table: {}", card_name(c));
        }
    }
    let status = if env.done {
        match env.result {
            0 => "finished: seat 0 wins".to_string(),
            1 => "finished: seat 1 wins".to_string(),
            _ => "finished: tie 60-60".to_string(),
        }
    } else if env.table_card == NONE_CARD {
        format!("seat {} to lead", env.leader)
    } else {
        format!("seat {} to follow", env.next_seat)
    };
    let _ = writeln!(s, "Status: {status}");
    for seat in 0..2 {
        let tag = if env.next_seat as usize == seat {
            "to act"
        } else {
            "waiting"
        };
        let _ = writeln!(
            s,
            "  seat {} ({}, {} card(s)): {}",
            seat,
            tag,
            env.hands[seat].count_ones(),
            fmt_cards(env.hands[seat])
        );
    }
    let last = match env.last_trick_winner {
        0 => "seat 0".to_string(),
        1 => "seat 1".to_string(),
        _ => "none".to_string(),
    };
    let _ = writeln!(s, "Last trick winner: {last}");
    let mut order = String::new();
    let mut k = 0usize;
    while k < env.stock_len as usize {
        if k > 0 {
            order.push_str(", ");
        }
        let c = env.stock[env.stock_len as usize - 1 - k];
        order.push_str(&card_name(c));
        k += 1;
    }
    if order.is_empty() {
        order.push_str("(empty)");
    }
    let _ = writeln!(s, "Stock (next drawn first): {order}");
    s
}
