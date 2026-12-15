Reference: `sasrec_full_exp05c` — 20,000 impressions, user-clustered paired bootstrap (1000 resamples).

| Slice | Count | Model | NDCG@10 | Δ vs ref | 95% CI | p | Sig. |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :---: |
| overall | 20,000 | sasrec_full_exp05c (ref) | 0.39516 | — | — | — | — |
| overall | 20,000 | plm_miner_exp06 | 0.44285 | +0.04769 | [+0.04396, +0.05163] | 0.0000 | ✓ |
| cold_user | 5,048 | sasrec_full_exp05c (ref) | 0.40880 | — | — | — | — |
| cold_user | 5,048 | plm_miner_exp06 | 0.44497 | +0.03617 | [+0.02795, +0.04444] | 0.0000 | ✓ |
| warm_user | 14,952 | sasrec_full_exp05c (ref) | 0.39055 | — | — | — | — |
| warm_user | 14,952 | plm_miner_exp06 | 0.44213 | +0.05158 | [+0.04723, +0.05632] | 0.0000 | ✓ |
| empty_history | 547 | sasrec_full_exp05c (ref) | 0.29132 | — | — | — | — |
| empty_history | 547 | plm_miner_exp06 | 0.35191 | +0.06059 | [+0.03326, +0.08929] | 0.0000 | ✓ |
| impression_with_cold_item | 12,187 | sasrec_full_exp05c (ref) | 0.33552 | — | — | — | — |
| impression_with_cold_item | 12,187 | plm_miner_exp06 | 0.40578 | +0.07026 | [+0.06463, +0.07597] | 0.0000 | ✓ |
| catalog_cold_item | 2,454 | sasrec_full_exp05c (ref) | 0.27581 | — | — | — | — |
| catalog_cold_item | 2,454 | plm_miner_exp06 | 0.45585 | +0.18003 | [+0.16993, +0.19075] | 0.0000 | ✓ |
| catalog_warm_item | 18,542 | sasrec_full_exp05c (ref) | 0.39616 | — | — | — | — |
| catalog_warm_item | 18,542 | plm_miner_exp06 | 0.42905 | +0.03289 | [+0.02863, +0.03718] | 0.0000 | ✓ |