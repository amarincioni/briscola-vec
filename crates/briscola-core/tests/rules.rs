//! Rule-level unit tests for the Rust core, driven by `EnvState::from_parts`
//! so every branch of the trick rules and the draw phase is exercised on real
//! engine state.

use briscola_core::cards::*;
use briscola_core::env::*;
use briscola_core::rng::Rng;
use briscola_core::sample::{sample_games, Policy};
use briscola_core::vec::*;

fn mask(cards: &[u8]) -> u64 {
    cards.iter().fold(0u64, |m, &c| m | (1u64 << c))
}

fn hand_cards(mask: u64) -> Vec<u8> {
    let mut out = Vec::new();
    let mut m = mask;
    while m != 0 {
        out.push(m.trailing_zeros() as u8);
        m &= m - 1;
    }
    out
}

fn play_out(env: &mut EnvState, actions: &[u8]) -> Vec<u8> {
    let mut winners = Vec::new();
    for &a in actions {
        winners.push(env.play(a));
    }
    winners
}

/// Briscola suit 0 (Denari) unless said otherwise.
const BRISCOLA_DENARI: u8 = 0; // card 0 = A of Denari

#[test]
fn trick_branch_both_trumps_follower_higher_wins() {
    // led: K of Denari (s=2), follow: A of Denari (s=0), both trump -> follower wins
    let mut e = EnvState::from_parts(
        mask(&[2, 30, 31]),
        mask(&[0, 32, 33]),
        &[],
        BRISCOLA_DENARI,
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    play_out(&mut e, &[2, 0]);
    assert_eq!(e.last_trick_winner, 1);
    assert_eq!(e.points, [0, 11 + 4]);
}

#[test]
fn trick_branch_both_trumps_leader_higher_wins() {
    // led: A of Denari (s=0), follow: 3 of Denari (s=1) -> leader wins
    let mut e = EnvState::from_parts(
        mask(&[0, 30, 31]),
        mask(&[1, 32, 33]),
        &[],
        BRISCOLA_DENARI,
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    play_out(&mut e, &[0, 1]);
    assert_eq!(e.last_trick_winner, 0);
    assert_eq!(e.points, [11 + 10, 0]);
}

#[test]
fn trick_branch_leader_trump_beats_non_trump() {
    // led: 3 of Denari (trump, s=1), follow: A of Coppe (non-trump, s=0)
    let mut e = EnvState::from_parts(
        mask(&[1, 30, 31]),
        mask(&[10, 32, 33]),
        &[],
        BRISCOLA_DENARI,
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    play_out(&mut e, &[1, 10]);
    assert_eq!(e.last_trick_winner, 0);
    assert_eq!(e.points, [10 + 11, 0]);
}

#[test]
fn trick_branch_follower_trump_beats_non_trump() {
    // led: A of Coppe (non-trump), follow: 2 of Denari (trump, s=9) -> follower wins
    let mut e = EnvState::from_parts(
        mask(&[10, 30, 31]),
        mask(&[9, 32, 33]),
        &[],
        BRISCOLA_DENARI,
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    play_out(&mut e, &[10, 9]);
    assert_eq!(e.last_trick_winner, 1);
    assert_eq!(e.points, [0, 11 + 0]);
}

#[test]
fn trick_branch_follower_trump_beats_led_suit_higher_rank() {
    // led: A of Coppe (s=0, non-trump), follow: 2 of Spade (trump, s=9)
    // trump suit is Spade (2), briscola card = 29
    let mut e = EnvState::from_parts(
        mask(&[10, 30, 31]),
        mask(&[29, 32, 33]),
        &[],
        29,
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    play_out(&mut e, &[10, 29]);
    assert_eq!(e.last_trick_winner, 1);
}

#[test]
fn trick_branch_follow_suit_stronger_follower_wins() {
    // neither trump (trump = Bastoni, 3): led K of Coppe (s=2), follow A of Coppe (s=0)
    let mut e = EnvState::from_parts(
        mask(&[12, 30, 31]),
        mask(&[10, 32, 33]),
        &[],
        30,
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    play_out(&mut e, &[12, 10]);
    assert_eq!(e.last_trick_winner, 1);
    assert_eq!(e.points, [0, 11 + 4]);
}

#[test]
fn trick_branch_follow_suit_weaker_follower_loses() {
    let mut e = EnvState::from_parts(
        mask(&[10, 30, 31]),
        mask(&[12, 32, 33]),
        &[],
        30,
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    play_out(&mut e, &[10, 12]);
    assert_eq!(e.last_trick_winner, 0);
    assert_eq!(e.points, [11 + 4, 0]);
}

#[test]
fn trick_branch_off_suit_non_trump_loses_to_lead() {
    // led: K of Coppe (s=2), follow: A of Spade (s=0, off-suit, non-trump)
    let mut e = EnvState::from_parts(
        mask(&[12, 30, 31]),
        mask(&[20, 32, 33]),
        &[],
        30, // trumps are Bastoni
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    play_out(&mut e, &[12, 20]);
    assert_eq!(e.last_trick_winner, 0);
    assert_eq!(e.points, [4 + 11, 0]);
}

#[test]
fn trick_branch_off_suit_same_strength_loses_to_lead() {
    // led: 7 of Spade (s=5), follow: 7 of Coppe (s=5, off-suit) -> leader wins
    let mut e = EnvState::from_parts(
        mask(&[25, 30, 31]),
        mask(&[15, 32, 33]),
        &[],
        30, // trumps are Bastoni
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    play_out(&mut e, &[25, 15]);
    assert_eq!(e.last_trick_winner, 0);
}

#[test]
fn trick_branch_follower_off_suit_but_follower_is_leader_seat_one() {
    // Same as above with seat 1 leading, to prove the winner is the *seat*,
    // not a hard-coded 0.
    let mut e = EnvState::from_parts(
        mask(&[20, 32, 33]),
        mask(&[12, 30, 31]),
        &[],
        30,
        NONE_CARD,
        1,
        [0, 0],
        19,
    );
    play_out(&mut e, &[12, 20]);
    assert_eq!(e.last_trick_winner, 1);
    assert_eq!(e.points, [0, 4 + 11]);
}

#[test]
fn no_obligation_to_follow_suit_or_trump() {
    // Follower holds the led suit and a trump but may discard anything.
    let mut e = EnvState::from_parts(
        mask(&[10, 30, 31]),  // leads A of Coppe
        mask(&[11, 0, 32]),   // holds 3 of Coppe and A of Denari (trump)
        &[],
        0,
        NONE_CARD,
        0,
        [0, 0],
        19,
    );
    assert_eq!(e.next_seat, 0); // seat 0 leads
    // Discard the off-suit non-trump 32 (4 of Bastoni) even though it cannot win.
    play_out(&mut e, &[10, 32]);
    assert_eq!(e.last_trick_winner, 0);
    assert_eq!(e.hands[1], mask(&[11, 0]));
}

#[test]
fn trick_winner_leads_next_and_draw_order_is_winner_first_then_loser() {
    // Cards: seat0 leads 11 (3 Coppe, 10 pts, non-trump), seat1 follows 29
    // (2 Spade, 0 pts, trump because briscola card is A of Spade) and wins.
    // Stack: [briscola=20, 1, 2] -> winner draws 2 first, loser draws 1.
    let briscola = 20u8;
    let mut e = EnvState::from_parts(
        mask(&[11, 33, 36]),
        mask(&[29, 34, 35]),
        &[20, 1, 2], // top = 2 drawn first by winner, then 1 by loser; 20 = briscola last
        briscola,
        NONE_CARD,
        0,
        [0, 0],
        3,
    );
    assert_eq!(e.stock_len, 3);
    // Seat 0 leads 11 (3 of Coppe, 10 pts, non-trump). Seat 1 follows 29 (2 of
    // Spade, 0 pts, trump) and wins.
    play_out(&mut e, &[11, 29]);
    assert_eq!(e.last_trick_winner, 1);
    assert_eq!(e.points, [0, 10]);
    // Winner (seat 1) drew first (card 2), loser (seat 0) drew 1.
    assert_eq!(e.hands[1], mask(&[34, 35, 2]));
    assert_eq!(e.hands[0], mask(&[33, 36, 1]));
    assert_eq!(e.stock_len, 1);
    assert_eq!(e.stock_mask, 1u64 << 20);
    // Winner leads the next trick.
    assert_eq!(e.leader, 1);
    assert_eq!(e.next_seat, 1);
    assert_eq!(e.table_card, NONE_CARD);
    // `seen` contains the briscola and both played cards.
    assert_eq!(e.seen, mask(&[20, 11, 29]));
}

#[test]
fn exposed_briscola_is_drawn_last_after_trick_17() {
    let briscola = 20u8; // A of Spade, trumps = Spade
    // trick 17 about to be played (16 completed), stock has exactly 2 cards:
    // [briscola at bottom, 39 on top]
    let mut e = EnvState::from_parts(
        mask(&[29, 34, 35]), // seat 0: 2 Spade, 5 Bastoni, 6 Bastoni
        mask(&[11, 33, 36]), // seat 1: 3 Coppe, 6 Bastoni, 5 Bastoni
        &[20, 39],           // top = 39 (2 Bastoni non-trump)
        briscola,
        NONE_CARD,
        0,
        [0, 0],
        16,
    );
    // Seat 0 leads 29 (trump), seat 1 follows 11 -> seat 0 wins.
    play_out(&mut e, &[29, 11]);
    assert_eq!(e.tricks_done, 17);
    assert_eq!(e.last_trick_winner, 0);
    assert_eq!(e.stock_len, 0);
    assert_eq!(e.stock_mask, 0);
    // Winner (seat 0) drew the top 39 first; loser (seat 1) drew the briscola 20 last.
    assert_eq!(e.hands[0], mask(&[34, 35, 39]));
    assert_eq!(e.hands[1], mask(&[33, 36, 20]));
    assert!(!e.done);
    // Now the briscola is in seat 1's hand; it is a normal trump (A of Spade).
    // Trick 18: seat 0 leads 39 (2 Bastoni), seat 1 beats it with the briscola 20.
    play_out(&mut e, &[39, 20]);
    assert_eq!(e.tricks_done, 18);
    assert_eq!(e.last_trick_winner, 1);
    assert_eq!(e.hands[0].count_ones(), 2);
    assert_eq!(e.hands[1].count_ones(), 2);
    // Trick 17: seat 0 won 11 (3 Coppe) + 29 (2 Spade, 0 pts) = 11 points.
    // Trick 18: seat 1 won 39 (0 pts) + 20 (A Spade, 11 pts) = 11 points.
    assert_eq!(e.points, [10, 11]);
    assert!(!e.done);
}

#[test]
fn no_draws_in_tricks_18_19_20_and_game_ends_after_twentieth() {
    // 17 tricks done, stock empty, 3 cards each, no points yet.
    let hands0 = [0, 1, 2];
    let hands1 = [10, 11, 12];
    let mut e = EnvState::from_parts(
        mask(&hands0),
        mask(&hands1),
        &[],
        30, // trumps = Bastoni, none in the hands above
        NONE_CARD,
        0,
        [0, 0],
        17,
    );
    // Trick 18: seat 0 leads 0 (A Denari), seat 1 follows 10 (A Coppe, off-suit) -> seat 0 wins.
    play_out(&mut e, &[0, 10]);
    assert_eq!(e.tricks_done, 18);
    assert!(!e.done);
    assert_eq!(e.stock_len, 0);
    assert_eq!(e.hands[0].count_ones(), 2);
    assert_eq!(e.hands[1].count_ones(), 2);
    assert_eq!(e.last_trick_winner, 0);
    assert_eq!(e.next_seat, 0);
    // Trick 19: seat 0 leads 1 (3 Denari), seat 1 follows 11 (3 Coppe) -> seat 0 wins.
    play_out(&mut e, &[1, 11]);
    assert_eq!(e.tricks_done, 19);
    assert!(!e.done);
    assert_eq!(e.hands[0].count_ones(), 1);
    assert_eq!(e.hands[1].count_ones(), 1);
    // Trick 20: seat 0 leads 2, seat 1 follows 12 -> seat 0 wins, game ends.
    let w = e.play(2);
    assert_eq!(w, NO_SEAT); // trick still open after the leader plays
    assert!(!e.done);
    let w = e.play(12);
    assert_eq!(w, 0);
    assert!(e.done);
    assert_eq!(e.tricks_done, 20);
    assert_eq!(e.next_seat, NO_SEAT);
    assert_eq!(e.points, [22 + 20 + 8, 0]);
    assert_eq!(e.result, 0);
}

#[test]
fn sixty_sixty_tie_is_reported_as_draw() {
    // Trick 20, 60-50: leader plays 2 of Spade (0 pts, off-suit), follower
    // plays 3 of Coppe (10 pts, trump because briscola card is 3 Coppe) -> 60-60.
    let mut e = EnvState::from_parts(
        mask(&[29]),
        mask(&[11]),
        &[],
        11, // briscola_card = 3 of Coppe -> trumps are Coppe
        NONE_CARD,
        0,
        [60, 50],
        19,
    );
    play_out(&mut e, &[29, 11]);
    assert!(e.done);
    assert_eq!(e.points, [60, 60]);
    assert_eq!(e.result, 2);
    assert_eq!(e.last_trick_winner, 1);
    assert_eq!(terminal_rewards(RewardMode::Win, e.points), [0.0, 0.0]);
    assert_eq!(terminal_rewards(RewardMode::Margin, e.points), [0.0, 0.0]);
}

#[test]
fn real_games_can_end_in_a_tie() {
    let n = 2000;
    let mut points = vec![0u16; 2 * n];
    let mut results = vec![0u8; n];
    sample_games(n, 123_456, Policy::Random, &mut points, &mut results);
    let ties = results.iter().filter(|&&r| r == 2).count();
    assert!(ties > 0, "expected at least one 60-60 tie in {n} random games");
    for g in 0..n {
        assert_eq!(points[2 * g] + points[2 * g + 1], 120);
        if results[g] == 2 {
            assert_eq!(points[2 * g], 60);
            assert_eq!(points[2 * g + 1], 60);
        }
    }
}

#[test]
fn full_games_use_every_card_once_and_sum_to_120_points() {
    for seed in 0..200u64 {
        let mut e = EnvState::from_new_game(seed, 0, 0);
        let mut used = 0u64;
        let briscola = e.briscola_card;
        // Deal invariants.
        assert_eq!(e.stock_len, 34);
        assert_eq!(e.hands[0].count_ones(), 3);
        assert_eq!(e.hands[1].count_ones(), 3);
        assert_eq!(e.hands[0] & e.hands[1], 0);
        assert_eq!(e.stock_mask, !(e.hands[0] | e.hands[1]) & ((1u64 << 40) - 1));
        assert_eq!(e.stock_mask & (1 << briscola), 1 << briscola);
        assert_eq!(e.stock[0], briscola);
        assert_eq!(e.stock_mask.count_ones(), 34);
        used |= e.hands[0] | e.hands[1];
        let mut plays = 0;
        let mut rng = Rng::new(seed ^ 0xABCD);
        while !e.done {
            let hand = e.hands[e.next_seat as usize];
            // Random legal card.
            let k = rng.bounded(hand.count_ones());
            let mut m = hand;
            for _ in 0..k {
                m &= m - 1;
            }
            let card = m.trailing_zeros() as u8;
            used |= 1u64 << card;
            let before = [e.hands[0].count_ones(), e.hands[1].count_ones()];
            let actor = e.next_seat as usize;
            let w = e.play(card);
            plays += 1;
            // Stock rule: 34 cards at start, 2 drawn after each of tricks 1..17.
            let td = e.tricks_done as usize;
            if e.table_card == NONE_CARD {
                // A trick completed on this play.
                let expected_stock = if td <= 17 { 34 - 2 * td } else { 0 };
                assert_eq!(e.stock_len as usize, expected_stock, "stock after trick {td}");
                let expected_hand = 3 - (td.saturating_sub(17)) as u32;
                // winner leads next: both hands have expected_hand cards
                assert_eq!(e.hands[0].count_ones(), expected_hand);
                assert_eq!(e.hands[1].count_ones(), expected_hand);
                assert!(w < 2 || e.done);
            } else {
                // Trick still open: follower has one card fewer than leader.
                assert_eq!(w, NO_SEAT);
                assert_ne!(e.table_card, NONE_CARD);
                let after = [e.hands[0].count_ones(), e.hands[1].count_ones()];
                assert_eq!(after[actor], before[actor] - 1);
                assert_eq!(after[1 - actor], before[1 - actor]);
            }
            assert!(e.points[0] + e.points[1] <= 120);
        }
        assert_eq!(plays, 40);
        assert_eq!(e.tricks_done, 20);
        assert_eq!(e.points[0] + e.points[1], 120);
        assert_eq!(used.count_ones(), 40);
        assert_eq!(e.seen.count_ones(), 40); // briscola + 39 played cards
        assert!(e.result <= 2);
        // Winner consistency.
        match e.result {
            0 => assert!(e.points[0] > e.points[1]),
            1 => assert!(e.points[1] > e.points[0]),
            _ => assert_eq!(e.points, [60, 60]),
        }
    }
}

#[test]
fn briscola_starts_exposed_and_seen_grows_only_by_plays() {
    let mut e = EnvState::from_new_game(7, 0, 0);
    let briscola_bit = 1u64 << e.briscola_card;
    assert_eq!(e.seen, briscola_bit);
    let seen_at_reset = e.seen;
    // First play: leader's card becomes public, nothing else.
    let c0 = hand_cards(e.hands[e.next_seat as usize])[0];
    e.play(c0);
    assert_eq!(e.seen, seen_at_reset | (1u64 << c0));
    // Second play completes the trick and draws two cards privately: seen only grows by the played card.
    let c1 = hand_cards(e.hands[e.next_seat as usize])[0];
    e.play(c1);
    assert_eq!(e.seen, seen_at_reset | (1u64 << c0) | (1u64 << c1));
    // Drawn cards are in hands but not in seen.
    let drawn_in_hands = (e.hands[0] | e.hands[1]) & !(1u64 << c0) & !(1u64 << c1);
    assert_eq!(drawn_in_hands & e.seen & !briscola_bit, 0);
}

#[test]
fn greedy_policy_branches() {
    // Leading: prefers highest-point non-trump; ties -> stronger, then smaller id.
    let h = mask(&[6, 7, 8]); // 6, 5, 4 of Denari: all 0 points; strongest is id 6 (s=6)
    assert_eq!(greedy_card(h, NONE_CARD, 3), 6);
    let h = mask(&[20, 21, 22]); // A Coppe 11, 3 Coppe 10, K Coppe 4
    assert_eq!(greedy_card(h, NONE_CARD, 3), 20);
    // Leading with only trumps: lowest points, then weaker, then smaller id.
    let h = mask(&[30, 31, 35]); // trumps: A(11), 3(10), 7(0) -> 35
    assert_eq!(greedy_card(h, NONE_CARD, 3), 35);
    let h = mask(&[35, 36, 38]); // 7, 6, 4 of Bastoni: all 0 pts, weakest = 4 (id 38, s=8)
    assert_eq!(greedy_card(h, NONE_CARD, 3), 38);
    // Following, can win: lowest-point winning card.
    // Table: K of Coppe (12, non-trump, briscola 3 = Bastoni). Hand: 3 Coppe
    // (11, 10 pts, wins), 4 Bastoni (38, trump, 0 pts, wins), 2 Denari (9, loses).
    let h = mask(&[11, 38, 9]);
    assert_eq!(greedy_card(h, 12, 3), 38);
    // Following, cannot win: lowest-point card (tie -> weaker, then smaller id).
    let h = mask(&[22, 9, 8, 7]); // A Spade (11 pts, off-suit), 2/4/5 Denari (0 pts)
    // All lose: keys (points, 9 - s, id): 9 -> (0,0,9), 8 -> (0,1,8), 7 -> (0,2,7) -> 9 wins the min.
    assert_eq!(greedy_card(h, 12, 3), 9);
    // Tie-break across suits with equal points and equal strength: smaller id.
    let h = mask(&[25, 15]); // 7 Spade (0 pts, s=5, off-suit) and 7 Coppe (0 pts, s=5, loses to K)
    assert_eq!(greedy_card(h, 12, 3), 15);
}

#[test]
fn obs_layout_and_no_hidden_information_leakage() {
    // Two states with identical public information but different opponent hand
    // and stock order must produce byte-identical observations (and masks).
    let briscola = 20u8;
    let hand0 = mask(&[29, 34, 35]); // acting seat (leader) hand, same in both
    // Public: briscola 20, seen = {20}, table empty, points [30, 40], tricks_done 5,
    // stock_len 24, leader/next 0.
    // We need equal stock_len but different stock order and opponent hand.
    // Build stock stacks of length 24 from disjoint cards.
    let taken_a = mask(&[29, 34, 35, 20, 10, 11, 12]);
    let taken_b = mask(&[29, 34, 35, 20, 22, 23, 24]);
    let stock_a: Vec<u8> = (0u8..40)
        .filter(|&c| (taken_a >> c) & 1 == 0)
        .take(24)
        .collect();
    let stock_b: Vec<u8> = (0u8..40)
        .rev()
        .filter(|&c| (taken_b >> c) & 1 == 0)
        .take(24)
        .collect();
    let opp_a = mask(&[10, 11, 12]);
    let opp_b = mask(&[22, 23, 24]);
    let a = EnvState::from_parts(hand0, opp_a, &stock_a, briscola, NONE_CARD, 0, [30, 40], 5);
    let b = EnvState::from_parts(hand0, opp_b, &stock_b, briscola, NONE_CARD, 0, [30, 40], 5);
    assert_ne!(a.hands[1], b.hands[1]);
    assert_ne!(&a.stock[..24], &b.stock[..24]);
    let mut oa = [0f32; OBS_DIM];
    let mut ob = [0f32; OBS_DIM];
    encode_obs(&a, &mut oa);
    encode_obs(&b, &mut ob);
    assert_eq!(
        oa.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
        ob.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
    );
    let mut ma = [0u8; 40];
    let mut mb = [0u8; 40];
    encode_mask(&a, &mut ma);
    encode_mask(&b, &mut mb);
    assert_eq!(ma, mb);

    // Absolute checks of every feature at reset on a real deal.
    let e = EnvState::from_new_game(99, 3, 0);
    let me = e.next_seat as usize;
    let opp = 1 - me;
    let mut o = [0f32; OBS_DIM];
    encode_obs(&e, &mut o);
    for c in 0..40usize {
        let want = ((e.hands[me] >> c) & 1) as f32;
        assert_eq!(o[OFF_HAND + c], want);
        assert_eq!(o[OFF_TABLE + c], 0.0);
        let want_seen = if e.briscola_card as usize == c { 1.0 } else { 0.0 };
        assert_eq!(o[OFF_SEEN + c], want_seen);
        let want_br = if e.briscola_card as usize == c { 1.0 } else { 0.0 };
        assert_eq!(o[OFF_BRISCOLA_CARD + c], want_br);
    }
    for s in 0..4usize {
        assert_eq!(o[OFF_BRISCOLA_SUIT + s], if e.briscola_suit as usize == s { 1.0 } else { 0.0 });
    }
    assert_eq!(o[OFF_OWN_POINTS], 0.0);
    assert_eq!(o[OFF_OPP_POINTS], 0.0);
    assert_eq!(o[OFF_STOCK_FRAC], 1.0);
    assert_eq!(o[OFF_TRICK_FRAC], 1.0 / 20.0);
    assert_eq!(o[OFF_IS_LEADER], 1.0);
    assert_eq!(o[OFF_OWN_HAND_SIZE], 1.0);
    assert_eq!(o[OFF_OPP_HAND_SIZE], 1.0);
    let _ = opp;
}

fn make_vec(n: usize, seed: u64, auto_reset: bool) -> VecBriscola {
    VecBriscola::new(n, seed, RewardMode::Win, auto_reset)
}

struct Bufs {
    obs: Vec<f32>,
    mask: Vec<u8>,
    next_seat: Vec<u8>,
    done: Vec<u8>,
    rewards: Vec<f32>,
    points: Vec<u16>,
    trick_winner: Vec<u8>,
}

impl Bufs {
    fn new(n: usize) -> Self {
        Bufs {
            obs: vec![0.0; n * OBS_DIM],
            mask: vec![0; n * 40],
            next_seat: vec![0; n],
            done: vec![0; n],
            rewards: vec![0.0; 2 * n],
            points: vec![0; 2 * n],
            trick_winner: vec![0; n],
        }
    }
    fn buffers(&mut self) -> StepBuffers<'_> {
        StepBuffers {
            obs: Some(&mut self.obs),
            mask: Some(&mut self.mask),
            next_seat: &mut self.next_seat,
            done: &mut self.done,
            rewards: &mut self.rewards,
            points: &mut self.points,
            trick_winner: &mut self.trick_winner,
        }
    }
}

fn random_legal(env: &EnvState, rng: &mut Rng) -> i64 {
    let hand = env.hands[env.next_seat as usize];
    let k = rng.bounded(hand.count_ones());
    let mut m = hand;
    for _ in 0..k {
        m &= m - 1;
    }
    m.trailing_zeros() as i64
}

#[test]
fn errors_are_reported_and_leave_batch_unchanged() {
    let mut vec = make_vec(4, 11, false);
    let mut bufs = Bufs::new(4);
    let actions = [random_legal(&vec.envs[0], &mut Rng::new(1)),
                   random_legal(&vec.envs[1], &mut Rng::new(2)),
                   random_legal(&vec.envs[2], &mut Rng::new(3)),
                   random_legal(&vec.envs[3], &mut Rng::new(4))];
    vec.step(&actions, bufs.buffers()).unwrap();
    let snapshot: Vec<EnvState> = vec.envs.clone();
    // Fresh legal actions for the current (snapshot) state.
    let actions = [
        vec.envs[0].greedy_action() as i64,
        vec.envs[1].greedy_action() as i64,
        vec.envs[2].greedy_action() as i64,
        vec.envs[3].greedy_action() as i64,
    ];

    // Card not in hand: pick a card id that is not held by slot 2.
    let hand2 = vec.envs[2].hands[vec.envs[2].next_seat as usize];
    let missing = (0..40u8).find(|&c| (hand2 >> c) & 1 == 0).unwrap();
    let mut bad = actions;
    bad[2] = missing as i64;
    let err = vec.step(&bad, bufs.buffers()).unwrap_err();
    assert_eq!(err, StepError { env: 2, action: missing as i64, reason: StepErrorReason::CardNotInHand });

    // Out of range.
    let mut bad = actions;
    bad[1] = 40;
    let err = vec.step(&bad, bufs.buffers()).unwrap_err();
    assert_eq!(err, StepError { env: 1, action: 40, reason: StepErrorReason::CardOutOfRange });
    let mut bad = actions;
    bad[0] = -1;
    let err = vec.step(&bad, bufs.buffers()).unwrap_err();
    assert_eq!(err, StepError { env: 0, action: -1, reason: StepErrorReason::CardOutOfRange });

    // Wrong batch length.
    let err = vec.step(&actions[..3], bufs.buffers()).unwrap_err();
    assert_eq!(err.reason, StepErrorReason::BadBatchSize);

    // Nothing was mutated by any failed call.
    for i in 0..4 {
        assert_eq!(vec.envs[i].hands, snapshot[i].hands);
        assert_eq!(vec.envs[i].points, snapshot[i].points);
        assert_eq!(vec.envs[i].tricks_done, snapshot[i].tricks_done);
        assert_eq!(vec.envs[i].next_seat, snapshot[i].next_seat);
    }

    // Finish slot 0 (no auto-reset) with greedy play, then GameOver is reported.
    loop {
        let mut acts = [0i64; 4];
        for i in 0..4 {
            acts[i] = if i == 0 {
                vec.envs[0].greedy_action() as i64
            } else {
                random_legal(&vec.envs[i], &mut Rng::new(100 + i as u64))
            };
        }
        vec.step(&acts, bufs.buffers()).unwrap();
        if bufs.done[0] == 1 {
            break;
        }
    }
    // Terminal outputs for slot 0.
    assert_eq!(bufs.next_seat[0], NO_SEAT);
    assert_eq!(bufs.trick_winner[0] < 2, true);
    assert_eq!(bufs.points[0] + bufs.points[1], 120);
    assert_eq!(bufs.mask[0..40].iter().sum::<u8>(), 0);
    assert!(bufs.obs[0..OBS_DIM].iter().all(|&x| x == 0.0));
    assert!(bufs.rewards[0] == 1.0 || bufs.rewards[0] == -1.0 || bufs.rewards[0] == 0.0);
    assert_eq!(bufs.rewards[0] + bufs.rewards[1], 0.0);
    let err = vec.step(&[0, 0, 0, 0], bufs.buffers()).unwrap_err();
    assert_eq!(err.env, 0);
    assert_eq!(err.reason, StepErrorReason::GameOver);
}

#[test]
fn reset_reproducibility_and_slot_independence() {
    // Same seed -> same batch after reset.
    let mut a = make_vec(5, 77, true);
    let mut b = make_vec(5, 77, true);
    let mut ba = Bufs::new(5);
    let mut bb = Bufs::new(5);
    a.reset(None).unwrap();
    b.reset(None).unwrap();
    a.encode_reset(ba.buffers());
    b.encode_reset(bb.buffers());
    assert_eq!(ba.obs, bb.obs);
    assert_eq!(ba.mask, bb.mask);
    assert_eq!(ba.next_seat, bb.next_seat);

    // Slot 2 in a batch of 5 must behave exactly like slot 2 in a batch of 2
    // whose slots use the same base seed (explicit reset seeds = [77, 77]).
    let mut small = make_vec(2, 77, true);
    small.reset(Some(&[77, 77])).unwrap();
    let mut bs = Bufs::new(2);
    let mut rng_a = Rng::new(1);
    for _step in 0..200 {
        // Different actions in slots 0,1 of the big batch vs small batch:
        // slot 2's trajectory must match slot 2? Small batch has no slot 2;
        // compare big slot 1 with small slot 1 instead (same env_index 1).
        let mut acts_a = [0i64; 5];
        for i in 0..5 {
            if i == 1 {
                // use the same RNG stream for the shared slot
                acts_a[i] = random_legal(&a.envs[i], &mut rng_a);
            } else {
                // vary actions in other slots by using greedy sometimes
                acts_a[i] = if i % 2 == 0 {
                    a.envs[i].greedy_action() as i64
                } else {
                    random_legal(&a.envs[i], &mut Rng::new(_step as u64 * 31 + i as u64))
                };
            }
        }
        let acts_s = [small.envs[0].greedy_action() as i64, acts_a[1]];
        a.step(&acts_a, ba.buffers()).unwrap();
        small.step(&acts_s, bs.buffers()).unwrap();
        // Compare slot 1's outputs.
        assert_eq!(ba.next_seat[1], bs.next_seat[1]);
        assert_eq!(ba.done[1], bs.done[1]);
        assert_eq!(ba.points[2..4], bs.points[2..4]);
        assert_eq!(ba.rewards[2..4], bs.rewards[2..4]);
        assert_eq!(ba.trick_winner[1], bs.trick_winner[1]);
        assert_eq!(
            ba.obs[OBS_DIM..2 * OBS_DIM],
            bs.obs[OBS_DIM..2 * OBS_DIM]
        );
        assert_eq!(ba.mask[40..80], bs.mask[40..80]);
    }
}

#[test]
fn rewards_are_zero_sum_and_only_on_done_auto_reset() {
    for &auto_reset in &[true, false] {
        for &mode in &[RewardMode::Win, RewardMode::Margin] {
            let n = 8;
            let mut vec = VecBriscola::new(n, 5, mode, auto_reset);
            let mut bufs = Bufs::new(n);
            let mut rng = Rng::new(3);
            let mut terminal_steps = 0usize;
            for _ in 0..300 {
                let mut acts = [0i64; 8];
                for i in 0..n {
                    if vec.envs[i].done {
                        acts[i] = 0; // only reached in the no-auto-reset loop; break before stepping
                        continue;
                    }
                    acts[i] = random_legal(&vec.envs[i], &mut rng);
                }
                if vec.envs.iter().any(|e| e.done) {
                    break;
                }
                vec.step(&acts, bufs.buffers()).unwrap();
                for i in 0..n {
                    assert_eq!(bufs.rewards[2 * i] + bufs.rewards[2 * i + 1], 0.0);
                    if bufs.done[i] == 1 {
                        terminal_steps += 1;
                        assert!(bufs.rewards[2 * i] != 0.0 || bufs.points[2 * i] == 60);
                        // After auto-reset the next observation is a fresh game:
                        if auto_reset {
                            assert_eq!(bufs.mask[i * 40..(i + 1) * 40].iter().sum::<u8>(), 3);
                            assert_eq!(bufs.obs[i * OBS_DIM + OFF_STOCK_FRAC], 1.0);
                            assert_eq!(bufs.obs[i * OBS_DIM + OFF_TRICK_FRAC], 1.0 / 20.0);
                            assert_eq!(bufs.obs[i * OBS_DIM + OFF_OWN_POINTS], 0.0);
                        } else {
                            assert_eq!(bufs.next_seat[i], NO_SEAT);
                        }
                    } else {
                        assert_eq!(bufs.rewards[2 * i], 0.0);
                        assert_eq!(bufs.rewards[2 * i + 1], 0.0);
                    }
                }
            }
            if auto_reset {
                assert!(terminal_steps > 0);
            }
        }
    }
}

#[test]
fn engine_only_matches_full_step() {
    let n = 64;
    let mut full = make_vec(n, 2024, true);
    let mut engine = make_vec(n, 2024, true);
    let mut bf = Bufs::new(n);
    let mut be = Bufs::new(n);
    let mut rng = Rng::new(9);
    for _ in 0..400 {
        let mut acts = vec![0i64; n];
        for i in 0..n {
            acts[i] = random_legal(&full.envs[i], &mut rng);
        }
        full.step(&acts, bf.buffers()).unwrap();
        let engine_bufs = StepBuffers {
            obs: None,
            mask: None,
            next_seat: &mut be.next_seat,
            done: &mut be.done,
            rewards: &mut be.rewards,
            points: &mut be.points,
            trick_winner: &mut be.trick_winner,
        };
        engine.step(&acts, engine_bufs).unwrap();
        assert_eq!(bf.next_seat, be.next_seat);
        assert_eq!(bf.done, be.done);
        assert_eq!(bf.rewards, be.rewards);
        assert_eq!(bf.points, be.points);
        assert_eq!(bf.trick_winner, be.trick_winner);
    }
}

#[test]
fn dense_trick_reward_modes_follow_trick_points() {
    // Dense modes pay exactly the trick's points on the step that completes
    // the trick, split according to the mode; game returns equal final
    // points / 120 ("trick_points") or the final margin ("trick_margin").
    for &mode in &[RewardMode::TrickPoints, RewardMode::TrickMargin] {
        let n = 8usize;
        for &auto_reset in &[true, false] {
            let mut vec = VecBriscola::new(n, 99, mode, auto_reset);
            let mut bufs = Bufs::new(n);
            let steps = if auto_reset { 120 } else { 40 };
            let mut game_totals = vec![[0f32; 2]; n];
            let mut games_finished = vec![0usize; n];
            for _ in 0..steps {
                let mut acts = [0i64; 8];
                let mut prev = vec![[0u16; 2]; n];
                for i in 0..n {
                    acts[i] = vec.envs[i].greedy_action() as i64;
                    prev[i] = vec.envs[i].points;
                }
                vec.step(&acts, bufs.buffers()).unwrap();
                for i in 0..n {
                    let tw = bufs.trick_winner[i];
                    let r = [bufs.rewards[2 * i], bufs.rewards[2 * i + 1]];
                    let after = [bufs.points[2 * i], bufs.points[2 * i + 1]];
                    let delta = [
                        after[0] as i32 - prev[i][0] as i32,
                        after[1] as i32 - prev[i][1] as i32,
                    ];
                    if tw >= 2 {
                        assert_eq!(r, [0.0, 0.0], "open trick must pay nothing");
                        assert_eq!(delta, [0, 0]);
                    } else {
                        let w = tw as usize;
                        let v = delta[w] as f32 / 120.0;
                        assert_eq!(delta[1 - w], 0, "only the trick winner gains points");
                        let expected = match mode {
                            RewardMode::TrickPoints => {
                                if w == 0 {
                                    [v, 0.0]
                                } else {
                                    [0.0, v]
                                }
                            }
                            RewardMode::TrickMargin => {
                                if w == 0 {
                                    [v, -v]
                                } else {
                                    [-v, v]
                                }
                            }
                            _ => unreachable!(),
                        };
                        assert_eq!(r, expected, "dense reward must equal trick points / 120");
                        if mode == RewardMode::TrickMargin {
                            assert_eq!(r[0] + r[1], 0.0, "trick_margin is zero-sum per step");
                        }
                    }
                    game_totals[i][0] += r[0];
                    game_totals[i][1] += r[1];
                    if bufs.done[i] == 1 {
                        games_finished[i] += 1;
                        let p0 = after[0] as f32;
                        let p1 = after[1] as f32;
                        let expected_total = match mode {
                            RewardMode::TrickPoints => [p0 / 120.0, p1 / 120.0],
                            RewardMode::TrickMargin => {
                                let d = (p0 - p1) / 120.0;
                                [d, -d]
                            }
                            _ => unreachable!(),
                        };
                        for s in 0..2 {
                            assert!(
                                (game_totals[i][s] - expected_total[s]).abs() < 1e-5,
                                "game return mismatch: {} vs {}",
                                game_totals[i][s],
                                expected_total[s]
                            );
                        }
                        game_totals[i] = [0.0, 0.0];
                    }
                }
            }
            if auto_reset {
                assert!(games_finished.iter().all(|&g| g == 3));
            } else {
                assert!(games_finished.iter().all(|&g| g == 1));
                assert!(vec.envs.iter().all(|e| e.done));
            }
        }
    }
}
