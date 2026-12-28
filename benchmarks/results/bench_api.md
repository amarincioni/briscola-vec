briscola_vec benchmark
==============================================================================
timestamp      : 2026-12-28 13:36:36 UTC  (commit b67b300)
cpu            : 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz (16 logical CPUs)
platform       : Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.31
memory         : 7.61 GiB
python         : CPython 3.12.16, numpy 2.5.5
briscola_vec   : 0.2.0
rustc          : rustc 1.101.0 (4fe83d837 2026-12-22)
method         : single thread, >= 1s timed per measurement, perf_counter_ns per call

Table 1 - Python step() API (decisions/s and ns/decision; games/s = decisions/s / 40)
| batch | step (full) dec/s | step (full) games/s | step (full) ns/dec | engine-only dec/s | engine-only games/s | engine-only ns/dec | step+greedy dec/s | greedy_actions ns/call |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 343,789 | 8,595 | 2908.8 | 415,856 | 10,396 | 2404.7 | 276,002 | 879 |
| 16 | 4,454,542 | 111,360 | 224.5 | 6,200,663 | 155,024 | 161.3 | 3,013,967 | 980 |
| 64 | 9,082,517 | 227,071 | 110.1 | 18,894,114 | 472,319 | 52.9 | 5,670,813 | 1451 |
| 256 | 15,377,582 | 384,254 | 65.0 | 42,823,322 | 1,070,589 | 23.4 | 9,180,883 | 2825 |
| 1024 | 13,047,526 | 325,625 | 76.6 | 64,199,209 | 1,604,596 | 15.6 | 8,764,024 | 10193 |
| 4096 | 11,438,618 | 286,682 | 87.4 | 68,874,069 | 1,720,316 | 14.5 | 9,024,870 | 80908 |

Table 2 - Rust sample_games() fast path (one call plays complete games, no Python loop)
| policy | games/s | decisions/s | ns/decision |
|---|---:|---:|---:|
| random | 1,372,436 | 54,897,445 | 18.2 |
| greedy | 808,712 | 32,348,495 | 30.9 |

Checks against targets (largest batch measured):
  step() full outputs >= 2,000,000 decisions/s : 11,438,618 -> PASS
  engine-only via Python >= 2,000,000 decisions/s (sanity) : 68,874,069 -> PASS
