Reference: `cagate_cognews_exp14t3` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | cagate_cognews_exp14t3 (ref) | 0.41013 | — | — | — | — |
| overall | 20,000 | cagate_cognews_full_exp14c | 0.40860 | -0.00153 | [-0.00354, +0.00074] | 0.1560 | ✗ |
| cold_user | 5,048 | cagate_cognews_exp14t3 (ref) | 0.39961 | — | — | — | — |
| cold_user | 5,048 | cagate_cognews_full_exp14c | 0.40224 | +0.00263 | [-0.00221, +0.00757] | 0.2660 | ✗ |
| warm_user | 14,952 | cagate_cognews_exp14t3 (ref) | 0.41368 | — | — | — | — |
| warm_user | 14,952 | cagate_cognews_full_exp14c | 0.41074 | -0.00293 | [-0.00533, -0.00047] | 0.0200 | ✓ |
| empty_history | 547 | cagate_cognews_exp14t3 (ref) | 0.29545 | — | — | — | — |
| empty_history | 547 | cagate_cognews_full_exp14c | 0.31468 | +0.01922 | [-0.00326, +0.04084] | 0.1000 | ✗ |
| impression_with_cold_item | 12,187 | cagate_cognews_exp14t3 (ref) | 0.37092 | — | — | — | — |
| impression_with_cold_item | 12,187 | cagate_cognews_full_exp14c | 0.37009 | -0.00082 | [-0.00327, +0.00153] | 0.5260 | ✗ |
| catalog_cold_item | 2,454 | cagate_cognews_exp14t3 (ref) | 0.55288 | — | — | — | — |
| catalog_cold_item | 2,454 | cagate_cognews_full_exp14c | 0.54132 | -0.01157 | [-0.01597, -0.00722] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | cagate_cognews_exp14t3 (ref) | 0.38367 | — | — | — | — |
| catalog_warm_item | 18,542 | cagate_cognews_full_exp14c | 0.38307 | -0.00061 | [-0.00293, +0.00158] | 0.5500 | ✗ |