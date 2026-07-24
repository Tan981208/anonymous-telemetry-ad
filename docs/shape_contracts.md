# Shape Contracts

- [PAPER] Raw sequence: `X [T, N]`.
- [PAPER] Sliding window: `X_t [L, N]`.
- [ENGINEERING] Internal batch-first window: `q [B, N, L]`.
- [PAPER] GCAE latent: `Z_t [B, N, d_g]`.
- [PAPER] Flattened graph representation: `o_t [B, M]`, where `M = N * d_g`.
- [PAPER] Temporal sequence: `O [B, T_prime, M]`.
- [PAPER] w/o GCAE raw representation dimension: `M_raw = N * L`.
- [ENGINEERING] rFFT spectrum: `rfft(O, dim=time) [B, F, M]`, `F=floor(T_prime/2)+1`.
