//! Pure-Rust throughput benchmark for `briscola-core` (no Python involved).
//!
//! For each batch size it measures a tight loop that picks a uniformly random
//! legal card for every env, steps the batch and writes the step info arrays:
//!
//! * `engine-only`: `obs = None, mask = None` (state machine + info arrays)
//! * `full`: `obs` and `mask` encoded as well (same work as Python `step()`)
//!
//! Usage: `cargo run --release -p briscola-core --example bench_core [-- seconds] [-- sizes 1,16,...]`

use std::hint::black_box;
use std::time::Instant;

use briscola_core::cards::NUM_CARDS;
use briscola_core::env::RewardMode;
use briscola_core::rng::Rng;
use briscola_core::vec::{StepBuffers, VecBriscola, OBS_DIM};

fn run(n: usize, seconds: f64, with_obs: bool) -> (f64, f64, f64) {
    let mut vec = VecBriscola::new(n, 0xC0FFEE, RewardMode::Win, true);
    let mut obs = if with_obs {
        vec![0f32; n * OBS_DIM]
    } else {
        Vec::new()
    };
    let mut mask = if with_obs {
        vec![0u8; n * NUM_CARDS]
    } else {
        Vec::new()
    };
    let mut next_seat = vec![0u8; n];
    let mut done = vec![0u8; n];
    let mut rewards = vec![0f32; 2 * n];
    let mut points = vec![0u16; 2 * n];
    let mut trick_winner = vec![0u8; n];
    let mut actions = vec![0i64; n];
    let mut policy_rng = Rng::new(0x1234_5678);

    let mut steps: u64 = 0;
    let mut dones: u64 = 0;
    let start = Instant::now();
    loop {
        // Uniform random legal card per env (part of the engine loop here).
        for i in 0..n {
            let env = &vec.envs[i];
            let hand = env.hands[env.next_seat as usize];
            let mut k = policy_rng.bounded(hand.count_ones());
            let mut m = hand;
            while k > 0 {
                m &= m - 1;
                k -= 1;
            }
            actions[i] = m.trailing_zeros() as i64;
        }
        let buffers = StepBuffers {
            obs: if with_obs { Some(&mut obs) } else { None },
            mask: if with_obs { Some(&mut mask) } else { None },
            next_seat: &mut next_seat,
            done: &mut done,
            rewards: &mut rewards,
            points: &mut points,
            trick_winner: &mut trick_winner,
        };
        vec.step(&actions, buffers).expect("random legal actions");
        steps += 1;
        for &d in done.iter() {
            dones += d as u64;
        }
        if steps % 64 == 0 {
            let elapsed = start.elapsed().as_secs_f64();
            if elapsed >= seconds {
                let decisions = steps as f64 * n as f64;
                black_box((&obs, &mask, &done, &points));
                return (
                    decisions / elapsed,
                    elapsed * 1e9 / decisions,
                    dones as f64 / elapsed,
                );
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut seconds = 0.5f64;
    let mut sizes: Vec<usize> = vec![1, 16, 64, 256, 1024, 4096];
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" => {
                seconds = args[i + 1].parse().expect("seconds");
                i += 2;
            }
            "--sizes" => {
                sizes = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().parse().expect("size"))
                    .collect();
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }

    println!("briscola-core pure-Rust benchmark (single thread, random-legal policy)");
    println!("  measured: state machine + info arrays; 'full' also encodes obs + mask");
    println!("  each loop iteration includes choosing uniform random legal cards for all envs");
    println!();
    println!("| batch | engine-only dec/s | engine-only games/s | engine-only ns/dec | full dec/s | full games/s | full ns/dec |");
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for &n in &sizes {
        let (edec, ens, egames) = run(n, seconds, false);
        let (fdec, fns, fgames) = run(n, seconds, true);
        println!(
            "| {} | {:.0} | {:.0} | {:.1} | {:.0} | {:.0} | {:.1} |",
            n, edec, egames, ens, fdec, fgames, fns
        );
    }
}
