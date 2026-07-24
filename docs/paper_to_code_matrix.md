# Paper-to-Code Matrix

| Formula / Component | File | Class / Function | Input Shape | Output Shape | Unit Test |
|---|---|---|---|---|---|
| `A^r[j,i]=1 iff (v_i,r,v_j)` | `src/ps_gtf_ad/graph/normalization.py` | `build_typed_adjacency` | `GraphMetadata` | `[R,N,N]` | `tests/test_graph_direction.py` |
| `A_sem=sum_r alpha_r A_tilde^r` | `src/ps_gtf_ad/graph/normalization.py` | `weighted_semantic_adjacency` | `[R,N,N]`, `[R]` | `[N,N]`, `[R]` | `tests/test_graph_direction.py` |
| `Z_t` | `src/ps_gtf_ad/models/semantic_gcae.py` | `SemanticGCAE.encode` | `[B,N,L]` | `[B,N,d_g]` | `tests/test_shapes.py` |
| causal Transformer | `src/ps_gtf_ad/models/temporal_transformer.py` | `TemporalTransformer.encode` | `[B,T_prime,M]` | `[B,T_prime,d_model]` | `tests/test_temporal_causality.py` |
| HVAE KL | `src/ps_gtf_ad/models/hvae.py` | `gaussian_kl` | Gaussian params | `[B]` | `tests/test_hvae_kl.py` |
| Frequency score | `src/ps_gtf_ad/models/spectral_branch.py` | `SpectralBranch.score_all_regimes` | `[B,T_prime,M]` | `[B]` | `tests/test_spectral_shapes.py` |
| Fusion | `src/ps_gtf_ad/models/fusion.py` | `FusionCalibrator.score` | `[B]`, `[B]` | `[B]` | `tests/test_fusion.py` |
| Diagnosis | `src/ps_gtf_ad/diagnosis/*` | `generate_diagnosis` | windows, scores | CSV/JSON/PNG | `tests/test_diagnosis.py` |
