Reference: `content_exp05` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | content_exp05 (ref) | 0.39279 | — | — | — | — |
| overall | 20,000 | content_pop_exp05b | 0.39350 | +0.00071 | [+0.00005, +0.00141] | 0.0340 | ✓ |
| overall | 20,000 | hybrid_static_masked | 0.36410 | -0.02868 | [-0.03247, -0.02523] | 0.0000 | ✓ |
| overall | 20,000 | hybrid_gate_exp10t | 0.37505 | -0.01774 | [-0.02110, -0.01456] | 0.0000 | ✓ |
| cold_user | 5,048 | content_exp05 (ref) | 0.38507 | — | — | — | — |
| cold_user | 5,048 | content_pop_exp05b | 0.38789 | +0.00282 | [+0.00002, +0.00543] | 0.0500 | ✓ |
| cold_user | 5,048 | hybrid_static_masked | 0.37348 | -0.01159 | [-0.01858, -0.00393] | 0.0060 | ✓ |
| cold_user | 5,048 | hybrid_gate_exp10t | 0.38062 | -0.00445 | [-0.01113, +0.00281] | 0.2220 | ✗ |
| warm_user | 14,952 | content_exp05 (ref) | 0.39539 | — | — | — | — |
| warm_user | 14,952 | content_pop_exp05b | 0.39539 | +0.00000 | [+0.00000, +0.00000] | 1.0000 | ✗ |
| warm_user | 14,952 | hybrid_static_masked | 0.36094 | -0.03445 | [-0.03886, -0.02991] | 0.0000 | ✓ |
| warm_user | 14,952 | hybrid_gate_exp10t | 0.37316 | -0.02223 | [-0.02601, -0.01823] | 0.0000 | ✓ |
| empty_history | 547 | content_exp05 (ref) | 0.29132 | — | — | — | — |
| empty_history | 547 | content_pop_exp05b | 0.31732 | +0.02600 | [+0.00163, +0.05010] | 0.0380 | ✓ |
| empty_history | 547 | hybrid_static_masked | 0.29038 | -0.00094 | [-0.01836, +0.01565] | 0.8440 | ✗ |
| empty_history | 547 | hybrid_gate_exp10t | 0.29004 | -0.00128 | [-0.01827, +0.01526] | 0.8040 | ✗ |
| impression_with_cold_item | 12,187 | content_exp05 (ref) | 0.35502 | — | — | — | — |
| impression_with_cold_item | 12,187 | content_pop_exp05b | 0.35583 | +0.00080 | [-0.00006, +0.00167] | 0.0660 | ✗ |
| impression_with_cold_item | 12,187 | hybrid_static_masked | 0.32167 | -0.03335 | [-0.03787, -0.02932] | 0.0000 | ✓ |
| impression_with_cold_item | 12,187 | hybrid_gate_exp10t | 0.33236 | -0.02267 | [-0.02681, -0.01856] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | content_exp05 (ref) | 0.49709 | — | — | — | — |
| catalog_cold_item | 2,454 | content_pop_exp05b | 0.49583 | -0.00126 | [-0.00210, -0.00058] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | hybrid_static_masked | 0.55778 | +0.06069 | [+0.05423, +0.06713] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | hybrid_gate_exp10t | 0.56082 | +0.06373 | [+0.05742, +0.07055] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | content_exp05 (ref) | 0.37024 | — | — | — | — |
| catalog_warm_item | 18,542 | content_pop_exp05b | 0.37113 | +0.00090 | [+0.00011, +0.00161] | 0.0160 | ✓ |
| catalog_warm_item | 18,542 | hybrid_static_masked | 0.33257 | -0.03766 | [-0.04181, -0.03388] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | hybrid_gate_exp10t | 0.34437 | -0.02586 | [-0.02964, -0.02223] | 0.0000 | ✓ |