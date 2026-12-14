# MIND raw data audit

Full streaming audit; exact histogram quantiles (population standard deviation).
Unique union catalog: 130,379. No raw data modified.

History is ordered by time according to the official introduction; individual click timestamps are unavailable.
No online history updates or publication timestamps are inferred. Unlabeled test rows are not negatives.

Sources: https://msnews.github.io/ ; https://aclanthology.org/2020.acl-main.331/ ;
https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news ;
https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md

- train: 2,232,748 impressions, 711,222 users, 83,507,374 candidates; 2019-11-09T00:00:00 – 2019-11-14T23:59:59.
- dev: 376,471 impressions, 255,990 users, 14,085,557 candidates; 2019-11-15T00:00:00 – 2019-11-15T23:59:43.
- test: 2,370,727 impressions, 702,005 users, 93,115,001 candidates; 2019-11-16T00:00:05 – 2019-11-22T23:59:58.

See CSV files for every field, missingness, entity coverage and exact distributions.
Relation vectors do not provide KG edges; no relation-aware GNN is enabled.
Processed mapping is checked at ID level; raw content conflicts are checked across raw splits.
Processed category/subcategory/title/abstract equality has also been checked by split; see data_integrity_report.json.
