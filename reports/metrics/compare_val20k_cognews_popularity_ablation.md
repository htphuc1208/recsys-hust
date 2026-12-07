Reference: `cognews_A_full` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | cognews_A_full (ref) | 0.36989 | — | — | — | — |
| overall | 20,000 | cognews_C_pop_norecency | 0.36580 | -0.00408 | [-0.00675, -0.00127] | 0.0000 | ✓ |
| overall | 20,000 | cognews_D_nopop | 0.36214 | -0.00775 | [-0.01099, -0.00446] | 0.0000 | ✓ |
| overall | 20,000 | content_subtrain_exp05t | 0.35857 | -0.01132 | [-0.01457, -0.00778] | 0.0000 | ✓ |
| cold_user | 3,349 | cognews_A_full (ref) | 0.34344 | — | — | — | — |
| cold_user | 3,349 | cognews_C_pop_norecency | 0.35000 | +0.00656 | [-0.00082, +0.01391] | 0.0820 | ✗ |
| cold_user | 3,349 | cognews_D_nopop | 0.34915 | +0.00571 | [-0.00289, +0.01431] | 0.1860 | ✗ |
| cold_user | 3,349 | content_subtrain_exp05t | 0.34682 | +0.00338 | [-0.00532, +0.01276] | 0.4480 | ✗ |
| warm_user | 16,651 | cognews_A_full (ref) | 0.37520 | — | — | — | — |
| warm_user | 16,651 | cognews_C_pop_norecency | 0.36898 | -0.00622 | [-0.00907, -0.00352] | 0.0000 | ✓ |
| warm_user | 16,651 | cognews_D_nopop | 0.36475 | -0.01045 | [-0.01401, -0.00705] | 0.0000 | ✓ |
| warm_user | 16,651 | content_subtrain_exp05t | 0.36093 | -0.01427 | [-0.01848, -0.01058] | 0.0000 | ✓ |
| empty_history | 549 | cognews_A_full (ref) | 0.23657 | — | — | — | — |
| empty_history | 549 | cognews_C_pop_norecency | 0.24810 | +0.01154 | [-0.01263, +0.03464] | 0.3600 | ✗ |
| empty_history | 549 | cognews_D_nopop | 0.26010 | +0.02353 | [-0.00212, +0.04772] | 0.0680 | ✗ |
| empty_history | 549 | content_subtrain_exp05t | 0.28066 | +0.04409 | [+0.01846, +0.06981] | 0.0000 | ✓ |
| impression_with_cold_item | 8,851 | cognews_A_full (ref) | 0.30464 | — | — | — | — |
| impression_with_cold_item | 8,851 | cognews_C_pop_norecency | 0.30729 | +0.00265 | [-0.00110, +0.00667] | 0.1740 | ✗ |
| impression_with_cold_item | 8,851 | cognews_D_nopop | 0.30299 | -0.00166 | [-0.00640, +0.00318] | 0.5140 | ✗ |
| impression_with_cold_item | 8,851 | content_subtrain_exp05t | 0.29830 | -0.00635 | [-0.01202, -0.00067] | 0.0320 | ✓ |
| catalog_cold_item | 2,013 | cognews_A_full (ref) | 0.32701 | — | — | — | — |
| catalog_cold_item | 2,013 | cognews_C_pop_norecency | 0.33842 | +0.01141 | [+0.00189, +0.02176] | 0.0180 | ✓ |
| catalog_cold_item | 2,013 | cognews_D_nopop | 0.33503 | +0.00802 | [-0.00281, +0.01891] | 0.1460 | ✗ |
| catalog_cold_item | 2,013 | content_subtrain_exp05t | 0.31585 | -0.01116 | [-0.02348, +0.00109] | 0.0740 | ✗ |
| catalog_warm_item | 18,780 | cognews_A_full (ref) | 0.36488 | — | — | — | — |
| catalog_warm_item | 18,780 | cognews_C_pop_norecency | 0.35993 | -0.00494 | [-0.00772, -0.00203] | 0.0020 | ✓ |
| catalog_warm_item | 18,780 | cognews_D_nopop | 0.35621 | -0.00867 | [-0.01192, -0.00531] | 0.0000 | ✓ |
| catalog_warm_item | 18,780 | content_subtrain_exp05t | 0.35444 | -0.01044 | [-0.01438, -0.00666] | 0.0000 | ✓ |