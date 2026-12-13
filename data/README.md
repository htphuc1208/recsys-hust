# Data Storage Conventions

This directory houses datasets across different lifecycle stages. All data files (except `.gitkeep` and documentation) are ignored by git to avoid committing large binary files.

## Restoring MINDlarge from ZIP files

Keep the original archives in `raw/mind_large/archives/` and extract each one
into a directory with the same name (without `.zip`):

```text
raw/mind_large/
├── archives/MINDlarge_train.zip
├── archives/MINDlarge_dev.zip
├── archives/MINDlarge_test.zip
├── MINDlarge_train/{news.tsv,behaviors.tsv,...}
├── MINDlarge_dev/{news.tsv,behaviors.tsv,...}
└── MINDlarge_test/{news.tsv,behaviors.tsv,...}
```

From the repository root, run `python -m src.ingest.mind --split all` to create
the Parquet datasets under `interim/mind_large/`. See Section 5 of the root
[`README.md`](../README.md) for the full data preparation commands.

After ingestion, run:

```bash
python -m src.features.prepare_mind --split all
python -m src.features.temporal_split
python -m src.features.news_content
python -m src.features.news_content \
  --output-dir data/processed/mind_large/features/b4_subtrain \
  --fit-item-mask data/processed/mind_large/temporal/subtrain_item_mask.npy
```

This builds train-fitted user mappings, global catalog item mappings (`130,379` items)
with `seen_in_train` flags, encoded histories/candidates, leakage-free `temporal/subtrain`
and `temporal/val` splits (`2019-11-14 00:00:00` cutoff), and `b4` / `b4_subtrain` TF-IDF
feature stores under `processed/mind_large/`. Token caches for `PLM-MINER` (`BAAI/bge-base-en-v1.5`
and `roberta-base`) are generated automatically on first run under `processed/mind_large/features/plm_miner/`.

## Subdirectories

- **`raw/`**: Unmodified, immutable source data (downloaded zip/tar archives and extracted MIND TSV files). Never edit files in this folder manually.
- **`interim/`**: Chunked zstd-compressed Parquet tables produced by `src.ingest.mind`.
- **`processed/`**: Ready-to-train Parquet datasets (`train/`, `dev/`, `test/`, `mappings/`, `temporal/subtrain/`, `temporal/val/`), sparse TF-IDF feature stores (`features/b4`, `features/b4_subtrain`), PLM token caches (`features/plm_miner`), and serving benchmark payloads (`benchmark/`).
 
## Data Versioning
 
For tracking large datasets in team environments, consider using [DVC (Data Version Control)](https://dvc.org) or S3/GCS bucket syncing:
 
```bash
# Example DVC tracking
dvc add data/raw/mind_large
dvc push
```
