briscola-core pure-Rust benchmark (single thread, random-legal policy)
  measured: state machine + info arrays; 'full' also encodes obs + mask
  each loop iteration includes choosing uniform random legal cards for all envs

| batch | engine-only dec/s | engine-only games/s | engine-only ns/dec | full dec/s | full games/s | full ns/dec |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 35966793 | 899170 | 27.8 | 16114126 | 402853 | 62.1 |
| 16 | 29658053 | 741439 | 33.7 | 15201191 | 380030 | 65.8 |
| 64 | 29384171 | 734579 | 34.0 | 14597166 | 364904 | 68.5 |
| 256 | 39049280 | 976130 | 25.6 | 11762835 | 293866 | 85.0 |
| 1024 | 38044721 | 950914 | 26.3 | 11826577 | 295052 | 84.6 |
| 4096 | 35019778 | 873861 | 28.6 | 15718265 | 392957 | 63.6 |
