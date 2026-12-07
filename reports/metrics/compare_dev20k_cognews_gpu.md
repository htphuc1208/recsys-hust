Reference: `content_pop_exp05b` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | content_pop_exp05b (ref) | 0.39350 | — | — | — | — |
| overall | 20,000 | cagate_exp14 | 0.39238 | -0.00112 | [-0.00400, +0.00176] | 0.4140 | ✗ |
| overall | 20,000 | cognews_cpu_exp13s3 | 0.39062 | -0.00287 | [-0.00618, +0.00077] | 0.1080 | ✗ |
| overall | 20,000 | cognews_gpu_exp13 | 0.39560 | +0.00210 | [-0.00165, +0.00582] | 0.2960 | ✗ |
| cold_user | 5,048 | content_pop_exp05b (ref) | 0.38789 | — | — | — | — |
| cold_user | 5,048 | cagate_exp14 | 0.39704 | +0.00915 | [+0.00288, +0.01600] | 0.0080 | ✓ |
| cold_user | 5,048 | cognews_cpu_exp13s3 | 0.38973 | +0.00184 | [-0.00551, +0.00880] | 0.6640 | ✗ |
| cold_user | 5,048 | cognews_gpu_exp13 | 0.38309 | -0.00480 | [-0.01280, +0.00329] | 0.2100 | ✗ |
| warm_user | 14,952 | content_pop_exp05b (ref) | 0.39539 | — | — | — | — |
| warm_user | 14,952 | cagate_exp14 | 0.39080 | -0.00459 | [-0.00809, -0.00117] | 0.0120 | ✓ |
| warm_user | 14,952 | cognews_cpu_exp13s3 | 0.39093 | -0.00446 | [-0.00870, -0.00043] | 0.0320 | ✓ |
| warm_user | 14,952 | cognews_gpu_exp13 | 0.39982 | +0.00443 | [-0.00027, +0.00867] | 0.0600 | ✗ |
| empty_history | 547 | content_pop_exp05b (ref) | 0.31732 | — | — | — | — |
| empty_history | 547 | cagate_exp14 | 0.32589 | +0.00857 | [-0.01095, +0.02679] | 0.3860 | ✗ |
| empty_history | 547 | cognews_cpu_exp13s3 | 0.32151 | +0.00419 | [-0.02350, +0.03161] | 0.7680 | ✗ |
| empty_history | 547 | cognews_gpu_exp13 | 0.29319 | -0.02413 | [-0.05516, +0.00436] | 0.1100 | ✗ |
| impression_with_cold_item | 12,187 | content_pop_exp05b (ref) | 0.35583 | — | — | — | — |
| impression_with_cold_item | 12,187 | cagate_exp14 | 0.34808 | -0.00774 | [-0.01133, -0.00430] | 0.0000 | ✓ |
| impression_with_cold_item | 12,187 | cognews_cpu_exp13s3 | 0.36074 | +0.00491 | [+0.00001, +0.00957] | 0.0500 | ✓ |
| impression_with_cold_item | 12,187 | cognews_gpu_exp13 | 0.36482 | +0.00899 | [+0.00411, +0.01367] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | content_pop_exp05b (ref) | 0.49583 | — | — | — | — |
| catalog_cold_item | 2,454 | cagate_exp14 | 0.57877 | +0.08294 | [+0.07622, +0.08952] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | cognews_cpu_exp13s3 | 0.36882 | -0.12701 | [-0.13670, -0.11634] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | cognews_gpu_exp13 | 0.47311 | -0.02272 | [-0.03352, -0.01168] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | content_pop_exp05b (ref) | 0.37113 | — | — | — | — |
| catalog_warm_item | 18,542 | cagate_exp14 | 0.36061 | -0.01053 | [-0.01350, -0.00734] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | cognews_cpu_exp13s3 | 0.38222 | +0.01109 | [+0.00747, +0.01464] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | cognews_gpu_exp13 | 0.37643 | +0.00530 | [+0.00145, +0.00901] | 0.0100 | ✓ |