"""Exact streaming raw MIND audit. Candidate occurrences never accumulate in RAM."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds

from src.ingest.mind import NEWS_COLUMNS
from src.models.neural_content.utils import digest, write_json


def distribution(hist):
    """Population moments and NumPy-compatible linearly interpolated quantiles."""
    n = sum(hist.values())
    if not n:
        return dict.fromkeys(
            ["min", "max", "mean", "std", "p25", "p50", "p75", "p90", "p95", "p99"]
        )
    keys = np.array(sorted(hist), dtype=float)
    counts = np.array([hist[x] for x in keys], dtype=np.int64)
    mean = float(keys @ counts / n)
    cumulative = np.cumsum(counts)
    result = {
        "min": float(keys[0]),
        "max": float(keys[-1]),
        "mean": mean,
        "std": float(np.sqrt(((keys - mean) ** 2) @ counts / n)),
    }
    for p in [25, 50, 75, 90, 95, 99]:
        pos = (n - 1) * p / 100
        lo, hi = math.floor(pos), math.ceil(pos)
        a = keys[np.searchsorted(cumulative, lo, side="right")]
        b = keys[np.searchsorted(cumulative, hi, side="right")]
        result[f"p{p}"] = float(a + (b - a) * (pos - lo))
    return result


def save_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def embedding_audit(path):
    ids, dims, norms = set(), Counter(), Counter()
    duplicates = invalid = rows = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            rows += 1
            duplicates += fields[0] in ids
            ids.add(fields[0])
            vector = np.asarray(fields[1:], dtype=np.float32)
            dims[len(vector)] += 1
            if not np.isfinite(vector).all():
                invalid += 1
            else:
                norms[float(np.linalg.norm(vector))] += 1
    return ids, {
        "rows": rows,
        "dimensions": dict(dims),
        "duplicate_ids": duplicates,
        "nonfinite_rows": invalid,
        "norm_distribution": distribution(norms),
        "ids": sorted(ids) if "relation" in path.name else None,
    }


def audit_processed_content(raw_root, processed_root):
    result = {}
    fields = ["category", "subcategory", "title", "abstract"]
    for split in ["train", "dev", "test"]:
        raw = [p for p in Path(raw_root).rglob("news.tsv") if split in p.parent.name.lower()]
        processed = Path(processed_root) / split / "news"
        if not raw or not processed.exists():
            continue
        fingerprints = {}
        with raw[0].open(encoding="utf-8") as stream:
            for line in stream:
                row = line.rstrip("\r\n").split("\t")
                if len(row) == 8:
                    fingerprints[row[0]] = digest(row[1:5])
        seen, mismatch = set(), 0
        for batch in ds.dataset(str(processed), format="parquet").to_batches(
            columns=["news_id", *fields], batch_size=8192
        ):
            for row in batch.to_pylist():
                seen.add(row["news_id"])
                mismatch += fingerprints.get(row["news_id"]) != digest(
                    [row.get(f) or "" for f in fields]
                )
        result[split] = {
            "raw_rows": len(fingerprints),
            "processed_unique_news": len(seen),
            "raw_missing_processed": len(fingerprints.keys() - seen),
            "processed_missing_raw": len(seen - fingerprints.keys()),
            "category_subcategory_title_abstract_mismatches": mismatch,
        }
    return result


def audit(raw_root, processed_root, output):
    raw_root, processed_root, output = map(Path, (raw_root, processed_root, output))
    output.mkdir(parents=True, exist_ok=True)
    directories = {}
    for p in raw_root.rglob("news.tsv"):
        split = next((s for s in ["train", "dev", "test"] if s in p.parent.name.lower()), None)
        if split:
            if split in directories:
                raise ValueError(f"Ambiguous raw split: {split}")
            directories[split] = p.parent
    if "train" not in directories:
        raise FileNotFoundError("No raw train/news.tsv discovered")
    all_catalog, split_ids, news_results, entity_results = {}, {}, [], []
    coverage, missing_rows, category_rows, embeddings = [], [], [], {}
    integrity = {
        "news_schema_errors": 0,
        "behavior_schema_errors": 0,
        "content_conflicts": 0,
        "malformed_entity_json": 0,
        "kg_triples_found": False,
    }
    train_ids = set()
    for split in ["train", "dev", "test"]:
        if split not in directories:
            continue
        directory = directories[split]
        print(f"Auditing {split} news and embeddings", flush=True)
        entity_ids, info = embedding_audit(directory / "entity_embedding.vec")
        _, relations = embedding_audit(directory / "relation_embedding.vec")
        embeddings[split] = {"entity": info, "relation": relations}
        ids, categories, subcategories, missing = set(), Counter(), set(), Counter()
        lengths = {
            k: Counter()
            for k in [
                "title_words",
                "abstract_words",
                "title_chars",
                "abstract_chars",
                "entities_per_news",
                "confidence",
            ]
        }
        title_set, abstract_set, types = set(), set(), set()
        field_missing = Counter()
        groups = {}
        rows = articles_valid = articles_covered = invalid_json = 0
        used_entities = set()
        with (directory / "news.tsv").open(encoding="utf-8") as stream:
            for line in stream:
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) != 8:
                    integrity["news_schema_errors"] += 1
                    continue
                rows += 1
                nid, cat, sub, title, abstract, url, te, ae = fields
                content_hash = hashlib.sha256(line.rstrip("\r\n").encode()).hexdigest()
                if nid in all_catalog and all_catalog[nid]["hash"] != content_hash:
                    integrity["content_conflicts"] += 1
                ids.add(nid)
                categories[cat] += 1
                subcategories.add(sub)
                for name, value in zip(NEWS_COLUMNS[1:], fields[1:], strict=False):
                    missing[name] += not value.strip() or (
                        name.endswith("entities") and value == "[]"
                    )
                lengths["title_words"][len(title.split())] += 1
                lengths["abstract_words"][len(abstract.split())] += 1
                lengths["title_chars"][len(title)] += 1
                lengths["abstract_chars"][len(abstract)] += 1
                article_entities = set()
                count_entities = 0
                for text, target in [(te, title_set), (ae, abstract_set)]:
                    try:
                        entities = json.loads(text or "[]")
                        if not isinstance(entities, list) or any(
                            not isinstance(e, dict) for e in entities
                        ):
                            raise ValueError("not list of objects")
                    except (ValueError, TypeError):
                        invalid_json += 1
                        entities = []
                    for entity in entities:
                        count_entities += 1
                        for key in [
                            "Label",
                            "Type",
                            "WikidataId",
                            "Confidence",
                            "OccurrenceOffsets",
                            "SurfaceForms",
                        ]:
                            field_missing[key] += key not in entity
                        eid = entity.get("WikidataId")
                        if eid:
                            target.add(eid)
                            article_entities.add(eid)
                        if entity.get("Type"):
                            types.add(entity["Type"])
                        conf = entity.get("Confidence")
                        if isinstance(conf, (int, float)) and np.isfinite(conf):
                            lengths["confidence"][float(conf)] += 1
                lengths["entities_per_news"][count_entities] += 1
                covered = bool(article_entities & entity_ids)
                articles_valid += bool(article_entities)
                articles_covered += covered
                used_entities.update(article_entities)
                status = "warm" if split == "train" or nid in train_ids else "cold"
                for kind, key in [("category", cat), ("catalog_status", status)]:
                    group = groups.setdefault((kind, key), [0, 0])
                    group[0] += 1
                    group[1] += covered
                all_catalog.setdefault(nid, {"hash": content_hash, "category": cat})
        if split == "train":
            train_ids = ids.copy()
        split_ids[split] = ids
        integrity["malformed_entity_json"] += invalid_json
        news_results.append(
            dict(
                split=split,
                rows=rows,
                unique_news=len(ids),
                duplicate_news_rows=rows - len(ids),
                categories=len(categories),
                subcategories=len(subcategories),
                **{
                    f"{name}_{key}": value
                    for name, hist in lengths.items()
                    if name != "confidence"
                    for key, value in distribution(hist).items()
                },
            )
        )
        entity_results.append(
            dict(
                split=split,
                unique_entities=len(title_set | abstract_set),
                entity_types=len(types),
                title_unique=len(title_set),
                abstract_unique=len(abstract_set),
                both=len(title_set & abstract_set),
                title_only=len(title_set - abstract_set),
                abstract_only=len(abstract_set - title_set),
                malformed_json=invalid_json,
                articles_with_entities=articles_valid,
                articles_with_embedding=articles_covered,
                articles_without_embedding=rows - articles_covered,
                missing_embedding_entities=len(used_entities - entity_ids),
                missing_embedding_ids=json.dumps(sorted(used_entities - entity_ids)),
                **{f"confidence_{k}": v for k, v in distribution(lengths["confidence"]).items()},
                **{f"missing_{k}": v for k, v in field_missing.items()},
            )
        )
        coverage.extend(
            {
                "split": split,
                "group": kind,
                "value": key,
                "articles": a,
                "covered": b,
                "coverage": b / a if a else 0,
            }
            for (kind, key), (a, b) in groups.items()
        )
        missing_rows.extend(
            {"split": split, "field": k, "missing": v, "total": rows} for k, v in missing.items()
        )
        category_rows.extend(
            {"split": split, "category": k, "count": v} for k, v in categories.items()
        )
    behavior_results, histories, candidate_rows, timestamps = [], [], [], []
    all_referenced = set()
    for split in ["train", "dev", "test"]:
        if split not in directories:
            continue
        print(f"Auditing {split} behaviors (streaming)", flush=True)
        users, history_ids, candidate_ids, impression_ids = set(), set(), set(), set()
        histograms = {
            k: Counter()
            for k in ["history_length", "candidate_count", "positive_count", "negative_count"]
        }
        counts = Counter()
        days, hours = Counter(), Counter()
        minimum, maximum = None, None
        first_history, changing_history_users = {}, set()
        date_cache = {}
        with (directories[split] / "behaviors.tsv").open(encoding="utf-8") as stream:
            for line in stream:
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) != 5:
                    integrity["behavior_schema_errors"] += 1
                    continue
                iid, uid, timestamp, raw_history, raw_candidates = fields
                iid = int(iid)
                counts["duplicate_impressions"] += iid in impression_ids
                impression_ids.add(iid)
                users.add(uid)
                history = raw_history.split()
                tokens = raw_candidates.split()
                candidates = [t.rsplit("-", 1)[0] if "-" in t else t for t in tokens]
                positive = sum(t.endswith("-1") for t in tokens)
                negative = sum(t.endswith("-0") for t in tokens)
                history_ids.update(history)
                candidate_ids.update(candidates)
                hset = set(history)
                counts.update(
                    impressions=1,
                    candidate_occurrences=len(candidates),
                    positives=positive,
                    negatives=negative,
                    unlabeled=len(candidates) - positive - negative,
                    no_positive=positive == 0,
                    no_negative=negative == 0,
                    multiple_positive=positive > 1,
                    empty_history=not history,
                    duplicate_candidates=len(candidates) - len(set(candidates)),
                    duplicate_history=len(history) - len(hset),
                    history_candidate_overlap=len(hset.intersection(candidates)),
                )
                for key, value in [
                    ("history_length", len(history)),
                    ("candidate_count", len(candidates)),
                    ("positive_count", positive),
                    ("negative_count", negative),
                ]:
                    histograms[key][value] += 1
                fingerprint = hashlib.blake2b(raw_history.encode(), digest_size=8).digest()
                if uid in first_history and first_history[uid] != fingerprint:
                    changing_history_users.add(uid)
                first_history.setdefault(uid, fingerprint)
                date, clock, ampm = timestamp.split()
                if date not in date_cache:
                    date_cache[date] = datetime.strptime(date, "%m/%d/%Y").date().isoformat()
                hour = int(clock.split(":")[0]) % 12 + (12 if ampm == "PM" else 0)
                normalized = f"{date_cache[date]}T{hour:02d}:{clock.split(':', 1)[1]}"
                minimum = min(minimum, normalized) if minimum else normalized
                maximum = max(maximum, normalized) if maximum else normalized
                days[date_cache[date]] += 1
                hours[f"{date_cache[date]}T{hour:02d}"] += 1
        refs = history_ids | candidate_ids
        all_referenced.update(refs)
        behavior_results.append(
            dict(
                split=split,
                **counts,
                unique_users=len(users),
                unique_candidates=len(candidate_ids),
                unique_history=len(history_ids),
                ctr=counts["positives"] / (counts["positives"] + counts["negatives"])
                if counts["positives"] + counts["negatives"]
                else None,
                timestamp_min=minimum,
                timestamp_max=maximum,
                users_with_changing_history=len(changing_history_users),
                metadata_not_referenced=len(split_ids[split] - refs),
                referenced_missing_split_metadata=len(refs - split_ids[split]),
                referenced_missing_all_metadata=len(refs - set(all_catalog)),
                **{
                    f"{name}_{k}": v
                    for name, hist in histograms.items()
                    for k, v in distribution(hist).items()
                },
            )
        )
        behavior_results[-1]["labels_available"] = counts["unlabeled"] == 0
        if counts["unlabeled"] == counts["candidate_occurrences"]:
            for key in list(behavior_results[-1]):
                if key in [
                    "positives",
                    "negatives",
                    "no_positive",
                    "no_negative",
                    "multiple_positive",
                ] or key.startswith(("positive_count_", "negative_count_")):
                    behavior_results[-1][key] = None
        histories.extend(
            {"split": split, "length": k, "count": v}
            for k, v in sorted(histograms["history_length"].items())
        )
        candidate_rows.extend(
            {"split": split, "variable": name, "length": k, "count": v}
            for name, hist in histograms.items()
            if name != "history_length"
            and not (split == "test" and name in ["positive_count", "negative_count"])
            for k, v in sorted(hist.items())
        )
        timestamps.extend(
            {"split": split, "resolution": res, "timestamp": k, "count": v}
            for res, hist in [("day", days), ("hour", hours)]
            for k, v in sorted(hist.items())
        )
        del first_history, impression_ids
    mapping_path = processed_root / "mappings/items"
    mapping = (
        ds.dataset(str(mapping_path), format="parquet")
        .to_table(columns=["news_id", "item_idx"])
        .to_pydict()
    )
    mapping_check = {
        "rows": len(mapping["news_id"]),
        "unique_ids": len(set(mapping["news_id"])),
        "unique_indices": len(set(mapping["item_idx"])),
        "contiguous": sorted(mapping["item_idx"]) == list(range(len(mapping["item_idx"]))),
        "raw_missing_processed": len(set(all_catalog) - set(mapping["news_id"])),
        "processed_missing_raw": len(set(mapping["news_id"]) - set(all_catalog)),
        "mapping_hash": digest(sorted(zip(mapping["item_idx"], mapping["news_id"], strict=False))),
    }
    integrity["cross_split_overlap"] = {
        f"{a}_{b}": len(split_ids[a] & split_ids[b])
        for i, a in enumerate(split_ids)
        for b in list(split_ids)[i + 1 :]
    }
    integrity["metadata_never_referenced"] = len(set(all_catalog) - all_referenced)
    integrity["referenced_without_metadata"] = len(all_referenced - set(all_catalog))
    integrity["history_order"] = (
        "Official documentation: chronological; no click timestamps to verify individual ordering."
    )
    integrity["history_online_update_assumed"] = False
    integrity["kg_triples_found"] = any(
        p.suffix.lower() in {".ttl", ".nt"} or "triple" in p.name.lower()
        for p in raw_root.rglob("*")
        if p.is_file()
    )
    integrity["processed_content_validation"] = audit_processed_content(raw_root, processed_root)
    result = {
        "sampled": False,
        "news": news_results,
        "behaviors": behavior_results,
        "embeddings": embeddings,
        "unique_catalog": len(all_catalog),
        "integrity": integrity,
    }
    for name, rows in [
        ("news_statistics", news_results),
        ("behavior_statistics", behavior_results),
        ("entity_statistics", entity_results),
        ("entity_coverage", coverage),
        ("history_distribution", histories),
        ("candidate_distribution", candidate_rows),
        ("timestamp_distribution", timestamps),
        ("category_distribution", category_rows),
        ("missing_values", missing_rows),
    ]:
        save_csv(output / f"{name}.csv", rows)
    write_json(output / "dataset_statistics.json", result)
    write_json(output / "mapping_validation.json", mapping_check)
    write_json(output / "data_integrity_report.json", integrity)
    summary = [
        "# MIND raw data audit",
        "",
        "Full streaming audit; exact histogram quantiles (population standard deviation).",
        f"Unique union catalog: {len(all_catalog):,}. No raw data modified.",
        "",
        "History is ordered by time according to the official introduction; individual click timestamps are unavailable.",
        "No online history updates or publication timestamps are inferred. Unlabeled test rows are not negatives.",
        "",
        "Sources: https://msnews.github.io/ ; https://aclanthology.org/2020.acl-main.331/ ;",
        "https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news ;",
        "https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md",
        "",
    ]
    for row in behavior_results:
        summary.append(
            f"- {row['split']}: {row['impressions']:,} impressions, {row['unique_users']:,} users, "
            f"{row['candidate_occurrences']:,} candidates; {row['timestamp_min']} – {row['timestamp_max']}."
        )
    summary += [
        "",
        "See CSV files for every field, missingness, entity coverage and exact distributions.",
        "Relation vectors do not provide KG edges; no relation-aware GNN is enabled.",
        "Processed mapping is checked at ID level; category/subcategory/title/abstract equality is checked by split.",
        "See data_integrity_report.json for processed content mismatch counts.",
    ]
    (output / "data_audit_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return result
