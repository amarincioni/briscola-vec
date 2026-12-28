briscola_vec benchmark
==============================================================================
timestamp      : 2026-12-28 12:59:57 UTC  (commit n/a)
cpu            : 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz (16 logical CPUs)
platform       : Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.31
memory         : 7.61 GiB
python         : CPython 3.12.16, numpy 2.5.5
briscola_vec   : 0.1.0
rustc          : rustc 1.101.0 (4fe83d837 2026-12-22)
method         : single thread, >= 1s timed per measurement, perf_counter_ns per call

Table 1 - Python step() API (decisions/s and ns/decision; games/s = decisions/s / 40)
| batch | step (full) dec/s | step (full) games/s | step (full) ns/dec | engine-only dec/s | engine-only games/s | engine-only ns/dec | step+greedy dec/s | greedy_actions ns/call |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 273,722 | 6,843 | 3653.3 | 318,848 | 7,971 | 3136.3 | 226,508 | 1042 |
| 16 | 3,345,626 | 83,632 | 298.9 | 5,472,123 | 136,800 | 182.7 | 2,792,522 | 1232 |
| 64 | 7,986,014 | 199,615 | 125.2 | 16,101,432 | 402,539 | 62.1 | 5,612,776 | 1620 |
| 256 | 12,235,442 | 305,918 | 81.7 | 33,771,468 | 844,287 | 29.6 | 7,057,035 | 3503 |
| 1024 | 8,451,484 | 210,929 | 118.3 | 50,424,303 | 1,260,531 | 19.8 | 7,218,724 | 11438 |
| 4096 | 8,930,413 | 221,111 | 112.0 | 62,096,882 | 1,552,320 | 16.1 | 6,842,076 | 75123 |

Table 2 - Rust sample_games() fast path (one call plays complete games, no Python loop)
| policy | games/s | decisions/s | ns/decision |
|---|---:|---:|---:|
| random | 1,036,285 | 41,451,400 | 24.1 |
| greedy | 659,459 | 26,378,350 | 37.9 |

Checks against targets (largest batch measured):
  step() full outputs >= 2,000,000 decisions/s : 8,930,413 -> PASS
  engine-only via Python >= 2,000,000 decisions/s (sanity) : 62,096,882 -> PASS
