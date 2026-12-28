//! Pure-Rust, fixed-size, batched 2-player Briscola engine for reinforcement
//! learning.
//!
//! * No heap allocation, hashing or dynamic growth while stepping.
//! * Deterministic per-slot SplitMix64 streams; see `docs/rules.md`.
//! * Observation layout is versioned and documented in `docs/obs.md`.

pub mod cards;
pub mod env;
pub mod render;
pub mod rng;
pub mod sample;
pub mod vec;

pub use cards::*;
pub use env::*;
pub use rng::*;
pub use sample::*;
pub use vec::*;
