briscola-core pure-Rust benchmark (single thread, random-legal policy)
  measured: state machine + info arrays; 'full' also encodes obs + mask
  each loop iteration includes choosing uniform random legal cards for all envs

| batch | engine-only dec/s | engine-only games/s | engine-only ns/dec | full dec/s | full games/s | full ns/dec |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32259272 | 806481 | 31.0 | 17084883 | 427122 | 58.5 |
| 16 | 36563981 | 914087 | 27.3 | 18212130 | 455294 | 54.9 |
| 64 | 37338846 | 933433 | 26.8 | 15595291 | 389831 | 64.1 |
| 256 | 43581604 | 1089387 | 22.9 | 17068050 | 426497 | 58.6 |
| 1024 | 36632106 | 915803 | 27.3 | 17904084 | 447194 | 55.9 |
| 4096 | 40518354 | 1012959 | 24.7 | 14016919 | 348801 | 71.3 |
