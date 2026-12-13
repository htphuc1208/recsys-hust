Reference: `content_pop_exp05b` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | content_pop_exp05b (ref) | 0.39350 | — | — | — | — |
| overall | 20,000 | ca_gate_full_exp14 | 0.39238 | -0.00112 | [-0.00400, +0.00176] | 0.4140 | ✗ |
| cold_user | 5,048 | content_pop_exp05b (ref) | 0.38789 | — | — | — | — |
| cold_user | 5,048 | ca_gate_full_exp14 | 0.39704 | +0.00915 | [+0.00288, +0.01600] | 0.0080 | ✓ |
| warm_user | 14,952 | content_pop_exp05b (ref) | 0.39539 | — | — | — | — |
| warm_user | 14,952 | ca_gate_full_exp14 | 0.39080 | -0.00459 | [-0.00809, -0.00117] | 0.0120 | ✓ |
| empty_history | 547 | content_pop_exp05b (ref) | 0.31732 | — | — | — | — |
| empty_history | 547 | ca_gate_full_exp14 | 0.32589 | +0.00857 | [-0.01095, +0.02679] | 0.3860 | ✗ |
| impression_with_cold_item | 12,187 | content_pop_exp05b (ref) | 0.35583 | — | — | — | — |
| impression_with_cold_item | 12,187 | ca_gate_full_exp14 | 0.34808 | -0.00774 | [-0.01133, -0.00430] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | content_pop_exp05b (ref) | 0.49583 | — | — | — | — |
| catalog_cold_item | 2,454 | ca_gate_full_exp14 | 0.57877 | +0.08294 | [+0.07622, +0.08952] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | content_pop_exp05b (ref) | 0.37113 | — | — | — | — |
| catalog_warm_item | 18,542 | ca_gate_full_exp14 | 0.36061 | -0.01053 | [-0.01350, -0.00734] | 0.0000 | ✓ |