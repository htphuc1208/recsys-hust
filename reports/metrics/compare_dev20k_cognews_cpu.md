Reference: `content_pop_exp05b` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | content_pop_exp05b (ref) | 0.39350 | — | — | — | — |
| overall | 20,000 | cog_news_cpu_features_60k | 0.37966 | -0.01384 | [-0.01745, -0.01028] | 0.0000 | ✓ |
| cold_user | 5,048 | content_pop_exp05b (ref) | 0.38789 | — | — | — | — |
| cold_user | 5,048 | cog_news_cpu_features_60k | 0.38428 | -0.00361 | [-0.01012, +0.00297] | 0.2640 | ✗ |
| warm_user | 14,952 | content_pop_exp05b (ref) | 0.39539 | — | — | — | — |
| warm_user | 14,952 | cog_news_cpu_features_60k | 0.37810 | -0.01729 | [-0.02149, -0.01317] | 0.0000 | ✓ |
| empty_history | 547 | content_pop_exp05b (ref) | 0.31732 | — | — | — | — |
| empty_history | 547 | cog_news_cpu_features_60k | 0.28855 | -0.02877 | [-0.05304, -0.00453] | 0.0140 | ✓ |
| impression_with_cold_item | 12,187 | content_pop_exp05b (ref) | 0.35583 | — | — | — | — |
| impression_with_cold_item | 12,187 | cog_news_cpu_features_60k | 0.34905 | -0.00678 | [-0.01134, -0.00232] | 0.0060 | ✓ |
| catalog_cold_item | 2,454 | content_pop_exp05b (ref) | 0.49583 | — | — | — | — |
| catalog_cold_item | 2,454 | cog_news_cpu_features_60k | 0.39728 | -0.09855 | [-0.10866, -0.08815] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | content_pop_exp05b (ref) | 0.37113 | — | — | — | — |
| catalog_warm_item | 18,542 | cog_news_cpu_features_60k | 0.36675 | -0.00438 | [-0.00838, -0.00072] | 0.0240 | ✓ |