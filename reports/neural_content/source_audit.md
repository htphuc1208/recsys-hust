# NCB-V2 source audit

Audit date: 2026-12-06. Initial branch `hieu/content-base`; initial commit
`2e761e6708c42ea8c381a848515ec2dc723ef856`; initial working tree clean.

## Existing contracts and implementation decisions

- `BaseRecommender`: `fit(DataFrame, val_df=None)`, `predict(user_ids, item_ids,
  **context)`, `recommend(...)`. Default serialization is pickle; neural training
  needs a separate full state checkpoint, and an inference adapter for this API.
- `registry.py` uses a lowercase dictionary factory. `train.py` supports
  `fit_from_path`; otherwise it loads selected interaction columns into pandas.
  Positive interactions are insufficient for NCB-V2. Its dedicated CLI reads
  impression groups and keeps the old training pipeline unchanged.
- `evaluate_impressions` calls `predict([user_idx], candidate_item_idxs,
  history_item_idxs=history)` with all candidates. Ties use stable descending
  sort. Rows with missing labels or no positives are skipped in project metrics.
  The new official metrics are reported separately; existing metrics are reused.
- Items are contiguous **zero based** original `item_idx`; unknown is **-1**.
  All train/dev/test catalogs are mapped. User vocabulary is train-only, unknown
  users are -1. New stores retain these item indices. Padding is represented by
  a separate mask, never by treating item 0 as padding.
- Old content profiles use `np.unique`, lose history order, mean-pool and L2
  normalize sparse features. Constructor defaults differ from exp05: exp05
  explicitly uses title/category/subcategory weights 0.70/0.15/0.15. Preserve both.
- Project NDCG uses binary relevance and IDCG up to min(K, positive item count).
  Recall divides by positive item count; MRR@K uses the first hit. Official MIND
  MRR averages reciprocal ranks over all positives. Duplicate candidates require
  reporting since set-based project metrics and row-based official metrics differ.
- Existing cold-item impression = any candidate absent from train catalog;
  cold-user = history length <=5 or user_idx=-1. Catalog item slices separate
  relevant candidates by seen_in_train. Popularity head = top 20% clicked items,
  zero-click is separate. Bootstrap aggregates impression sums/counts by user,
  1000 resamples/95% CI. Unknown users must not share one artificial cluster.
- Existing B4 stores include title/abstract sparse TF-IDF, category/subcategory
  one-hot, title entity dense vectors and optional abstract entities. Train-only
  catalog fitting is official-train scope, not the new internal-train scope:
  new lexical/vocabulary artifacts must be fitted separately.
- BPR/MF cache trainable ID factors; SASRec has item embeddings; Hybrid combines
  CF/sequential/content branches. None is a component of NCB-V2.
- Submission uses candidate-aligned scores and stable ranks. Serving/indexing
  currently expect branch factors and bundles: neural candidate scoring is
  supported through the adapter; a new ANN/serving bundle is outside this change.
- ROADMAP CoG-News PLM fine-tuning, heterogeneous co-click graph, CA-Gate and
  UA-P3 are proposals, not existing implementations. Existing baseline, P3,
  feature, bootstrap, submission and serving infrastructure exists. NCB-V2 does
  not implement the collaborative or P3 portions of that roadmap.
- Existing Colab notebooks cover MF, BPR and data minimization, not neural
  content. `uv.lock` exists. Optional transformer/LightGBM dependencies need
  their own extra; no model downloads are needed for CPU verification.

## Data and primary references

Raw layout inspected: `data/raw/mind_large/MINDlarge_{train,dev,test}`; each
contains news.tsv, behaviors.tsv, entity_embedding.vec and relation_embedding.vec.
Interim and processed Parquet datasets and B4 stores are already present.
Raw TSV behaviors total approximately 3.1 GB; stream them, never materialize
candidate-level tables for an audit.

- https://msnews.github.io/
- https://aclanthology.org/2020.acl-main.331/
- https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news
- https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md

Official introduction says history is ordered by time and candidates are shuffled.
It describes training histories from the first four weeks, so do not append
observed clicks online or infer per-click timestamps. The documentation says
seven news columns but enumerates eight: validate the eight actual TSV fields.
No KG triples have been identified; relation vectors alone do not define edges.

## Implementation plan (after source audit)

1. Stream raw schema/entity/behavior/embedding audit; compare original mappings.
2. Inspect actual train dates, hold out last day, fingerprint split manifests.
3. Implement isolated sparse classical matching and grouped LambdaRank.
4. Add immutable, resumable FP16 semantic caches and train-scope metadata stores.
5. Implement impression streaming/collation, masked news fusion, user attention,
   multi-interest matching and candidate chunking without trainable ID vectors.
6. Implement listwise/LambdaRank losses, AMP trainer, exact epoch-boundary resume.
7. Add BaseRecommender adapter and separate project/official evaluation exports.
8. Prepare progressive configs, explicit stages, Colab persistence and notebook.
9. Verify invariants and synthetic CPU pipeline, run baseline regressions, then
   publish truthful verification and handover reports. Do not run GPU or full fit.
