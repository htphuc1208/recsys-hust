Reference: `cagate_exp14t` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | cagate_exp14t (ref) | 0.38986 | — | — | — | — |
| overall | 20,000 | cagate_cognews_exp14t3 | 0.41013 | +0.02027 | [+0.01766, +0.02308] | 0.0000 | ✓ |
| cold_user | 5,048 | cagate_exp14t (ref) | 0.39004 | — | — | — | — |
| cold_user | 5,048 | cagate_cognews_exp14t3 | 0.39961 | +0.00957 | [+0.00339, +0.01499] | 0.0000 | ✓ |
| warm_user | 14,952 | cagate_exp14t (ref) | 0.38980 | — | — | — | — |
| warm_user | 14,952 | cagate_cognews_exp14t3 | 0.41368 | +0.02388 | [+0.02085, +0.02707] | 0.0000 | ✓ |
| empty_history | 547 | cagate_exp14t (ref) | 0.29990 | — | — | — | — |
| empty_history | 547 | cagate_cognews_exp14t3 | 0.29545 | -0.00445 | [-0.02784, +0.02044] | 0.7620 | ✗ |
| impression_with_cold_item | 12,187 | cagate_exp14t (ref) | 0.34834 | — | — | — | — |
| impression_with_cold_item | 12,187 | cagate_cognews_exp14t3 | 0.37092 | +0.02258 | [+0.01886, +0.02583] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | cagate_exp14t (ref) | 0.55510 | — | — | — | — |
| catalog_cold_item | 2,454 | cagate_cognews_exp14t3 | 0.55288 | -0.00222 | [-0.01117, +0.00723] | 0.6440 | ✗ |
| catalog_warm_item | 18,542 | cagate_exp14t (ref) | 0.36105 | — | — | — | — |
| catalog_warm_item | 18,542 | cagate_cognews_exp14t3 | 0.38367 | +0.02263 | [+0.01974, +0.02543] | 0.0000 | ✓ |