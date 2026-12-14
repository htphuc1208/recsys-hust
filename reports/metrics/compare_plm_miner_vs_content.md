Reference: `content_pop_exp05b` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | content_pop_exp05b (ref) | 0.39667 | — | — | — | — |
| overall | 20,000 | plm_miner_exp06 | 0.44285 | +0.04618 | [+0.04226, +0.05019] | 0.0000 | ✓ |
| cold_user | 5,048 | content_pop_exp05b (ref) | 0.39493 | — | — | — | — |
| cold_user | 5,048 | plm_miner_exp06 | 0.44497 | +0.05004 | [+0.04174, +0.05810] | 0.0000 | ✓ |
| warm_user | 14,952 | content_pop_exp05b (ref) | 0.39726 | — | — | — | — |
| warm_user | 14,952 | plm_miner_exp06 | 0.44213 | +0.04487 | [+0.04032, +0.04934] | 0.0000 | ✓ |
| empty_history | 547 | content_pop_exp05b (ref) | 0.31732 | — | — | — | — |
| empty_history | 547 | plm_miner_exp06 | 0.35191 | +0.03459 | [+0.01207, +0.05704] | 0.0040 | ✓ |
| impression_with_cold_item | 12,187 | content_pop_exp05b (ref) | 0.35705 | — | — | — | — |
| impression_with_cold_item | 12,187 | plm_miner_exp06 | 0.40578 | +0.04873 | [+0.04358, +0.05411] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | content_pop_exp05b (ref) | 0.50502 | — | — | — | — |
| catalog_cold_item | 2,454 | plm_miner_exp06 | 0.45585 | -0.04917 | [-0.06008, -0.03683] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | content_pop_exp05b (ref) | 0.37398 | — | — | — | — |
| catalog_warm_item | 18,542 | plm_miner_exp06 | 0.42905 | +0.05507 | [+0.05108, +0.05897] | 0.0000 | ✓ |