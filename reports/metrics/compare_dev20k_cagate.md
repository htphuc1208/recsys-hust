Reference: `content_pop_exp05b` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | content_pop_exp05b (ref) | 0.39350 | — | — | — | — |
| overall | 20,000 | hybrid_gate_exp10t | 0.37505 | -0.01845 | [-0.02185, -0.01519] | 0.0000 | ✓ |
| overall | 20,000 | ca_gate_exp14t | 0.38986 | -0.00364 | [-0.00603, -0.00120] | 0.0040 | ✓ |
| cold_user | 5,048 | content_pop_exp05b (ref) | 0.38789 | — | — | — | — |
| cold_user | 5,048 | hybrid_gate_exp10t | 0.38062 | -0.00727 | [-0.01427, +0.00004] | 0.0540 | ✗ |
| cold_user | 5,048 | ca_gate_exp14t | 0.39004 | +0.00215 | [-0.00318, +0.00802] | 0.4640 | ✗ |
| warm_user | 14,952 | content_pop_exp05b (ref) | 0.39539 | — | — | — | — |
| warm_user | 14,952 | hybrid_gate_exp10t | 0.37316 | -0.02223 | [-0.02601, -0.01823] | 0.0000 | ✓ |
| warm_user | 14,952 | ca_gate_exp14t | 0.38980 | -0.00560 | [-0.00832, -0.00255] | 0.0000 | ✓ |
| empty_history | 547 | content_pop_exp05b (ref) | 0.31732 | — | — | — | — |
| empty_history | 547 | hybrid_gate_exp10t | 0.29004 | -0.02728 | [-0.04816, -0.00875] | 0.0100 | ✓ |
| empty_history | 547 | ca_gate_exp14t | 0.29990 | -0.01742 | [-0.03920, +0.00266] | 0.0980 | ✗ |
| impression_with_cold_item | 12,187 | content_pop_exp05b (ref) | 0.35583 | — | — | — | — |
| impression_with_cold_item | 12,187 | hybrid_gate_exp10t | 0.33236 | -0.02347 | [-0.02763, -0.01955] | 0.0000 | ✓ |
| impression_with_cold_item | 12,187 | ca_gate_exp14t | 0.34834 | -0.00749 | [-0.01058, -0.00452] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | content_pop_exp05b (ref) | 0.49583 | — | — | — | — |
| catalog_cold_item | 2,454 | hybrid_gate_exp10t | 0.56082 | +0.06499 | [+0.05831, +0.07182] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | ca_gate_exp14t | 0.55510 | +0.05927 | [+0.05276, +0.06595] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | content_pop_exp05b (ref) | 0.37113 | — | — | — | — |
| catalog_warm_item | 18,542 | hybrid_gate_exp10t | 0.34437 | -0.02676 | [-0.03041, -0.02305] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | ca_gate_exp14t | 0.36105 | -0.01009 | [-0.01267, -0.00756] | 0.0000 | ✓ |