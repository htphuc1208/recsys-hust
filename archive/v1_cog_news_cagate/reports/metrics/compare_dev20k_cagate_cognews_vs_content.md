Reference: `content_pop_exp05b` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | content_pop_exp05b (ref) | 0.39350 | — | — | — | — |
| overall | 20,000 | cagate_cognews_exp14t3 | 0.41013 | +0.01663 | [+0.01336, +0.01970] | 0.0000 | ✓ |
| cold_user | 5,048 | content_pop_exp05b (ref) | 0.38789 | — | — | — | — |
| cold_user | 5,048 | cagate_cognews_exp14t3 | 0.39961 | +0.01172 | [+0.00458, +0.01829] | 0.0000 | ✓ |
| warm_user | 14,952 | content_pop_exp05b (ref) | 0.39539 | — | — | — | — |
| warm_user | 14,952 | cagate_cognews_exp14t3 | 0.41368 | +0.01829 | [+0.01456, +0.02181] | 0.0000 | ✓ |
| empty_history | 547 | content_pop_exp05b (ref) | 0.31732 | — | — | — | — |
| empty_history | 547 | cagate_cognews_exp14t3 | 0.29545 | -0.02186 | [-0.05050, +0.00614] | 0.1280 | ✗ |
| impression_with_cold_item | 12,187 | content_pop_exp05b (ref) | 0.35583 | — | — | — | — |
| impression_with_cold_item | 12,187 | cagate_cognews_exp14t3 | 0.37092 | +0.01509 | [+0.01089, +0.01898] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | content_pop_exp05b (ref) | 0.49583 | — | — | — | — |
| catalog_cold_item | 2,454 | cagate_cognews_exp14t3 | 0.55288 | +0.05706 | [+0.04769, +0.06609] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | content_pop_exp05b (ref) | 0.37113 | — | — | — | — |
| catalog_warm_item | 18,542 | cagate_cognews_exp14t3 | 0.38367 | +0.01254 | [+0.00941, +0.01569] | 0.0000 | ✓ |