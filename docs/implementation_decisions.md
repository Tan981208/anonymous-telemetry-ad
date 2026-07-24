# Implementation Decisions

- [PAPER] The model combines semantic GCAE, Transformer-HVAE, spectral modeling, adaptive fusion, and protocol-aware diagnosis.
- [ENGINEERING DEFAULT -- PAPER UNSPECIFIED] Relation adjacency weights are implemented as `softmax(rho)` to guarantee non-negative weights summing to one.
- [ENGINEERING DEFAULT -- PAPER UNSPECIFIED] GCAE graph convolution uses dense incoming-row-normalized adjacency multiplication, `LayerNorm`, `GELU`, dropout, and residual connections.
- [ENGINEERING DEFAULT -- PAPER UNSPECIFIED] Frequency code uses `torch.fft.rfft/irfft`, equivalent to real-valued DFT handling with conjugate symmetry.
- [PAPER] Test labels are never used for training, calibration, threshold selection, spectral regime discovery, or fusion parameter selection.
- [PAPER] WCD video playback stalling is an evaluation annotation only and must not enter features or graph metadata.
