"""Sparse train-scope lexical and content matching; no full dense TF-IDF matrix."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from src.models.neural_content.utils import ordered_history


def recency_weights(length, mode="exponential", decay=0.1):
    distance = np.arange(length - 1, -1, -1, dtype=float)
    if mode == "uniform":
        weights = np.ones(length)
    elif mode == "exponential":
        weights = np.exp(-decay * distance)
    elif mode == "linear":
        weights = np.arange(1, length + 1, dtype=float)
    else:
        raise ValueError(f"Unknown recency mode: {mode}")
    return weights / max(weights.sum(), 1e-12)


class LexicalMatcher:
    """One fixed feature schema for classical and neural rankers."""

    names = [
        f"{field}_{stat}"
        for field in ["title", "abstract"]
        for stat in ["tfidf_mean", "tfidf_max", "tfidf_recency", "bm25"]
    ]
    names += [
        f"{field}_{stat}"
        for field in ["category", "subcategory"]
        for stat in ["count", "ratio", "recency"]
    ]
    names += [
        "entity_overlap",
        "entity_jaccard",
        "title_title_overlap",
        "title_abstract_overlap",
        "abstract_abstract_overlap",
        "confidence_overlap",
        "entity_cosine",
        "title_present",
        "abstract_present",
        "entity_vector_present",
        "history_missing",
    ]

    def __init__(
        self,
        catalog,
        train_indices,
        ngram_range=(1, 2),
        decay=0.1,
        recency="exponential",
        max_history=50,
        max_features=100000,
    ):
        self.catalog = catalog
        self.decay, self.recency, self.max_history = decay, recency, max_history
        self.tfidf, self.counts, self.idf, self.lengths = {}, {}, {}, {}
        self.avg_length = {}
        train_indices = list(map(int, train_indices))
        self.train_indices = train_indices
        if not train_indices:
            raise ValueError("Empty train-scope lexical vocabulary")
        for field in ["title", "abstract"]:
            texts = [row.get(field, "") or "" for row in catalog]
            fit_texts = [texts[i] for i in train_indices]
            # A sentinel handles completely missing abstracts without using held-out text.
            if not any(t.strip() for t in fit_texts):
                fit_texts = ["ncbemptyfield"]
            vectorizer = TfidfVectorizer(
                ngram_range=ngram_range, max_features=max_features, dtype=np.float32
            )
            try:
                vectorizer.fit(fit_texts)
            except ValueError as exc:
                if "empty vocabulary" not in str(exc):
                    raise
                vectorizer.fit(["ncbemptyfield"])
            self.tfidf[field] = vectorizer.transform(texts).tocsr()
            counter = CountVectorizer(vocabulary=vectorizer.vocabulary_, ngram_range=ngram_range)
            counts = counter.transform(texts).astype(np.float32).tocsr()
            train_counts = counts[train_indices]
            df = np.asarray((train_counts > 0).sum(axis=0)).ravel()
            self.idf[field] = np.log1p((len(train_indices) - df + 0.5) / (df + 0.5))
            self.counts[field] = counts
            self.lengths[field] = np.asarray(counts.sum(axis=1)).ravel()
            self.avg_length[field] = max(float(self.lengths[field][train_indices].mean()), 1.0)
        self.entity_vectors = None

    def features(self, history, candidates):
        candidates = np.asarray(candidates, dtype=np.int64)
        result = np.zeros((len(candidates), len(self.names)), dtype=np.float32)
        hist = ordered_history(
            [int(x) for x in history if 0 <= x < len(self.catalog)], self.max_history
        )
        weights = recency_weights(len(hist), self.recency, self.decay)
        active = getattr(self, "active_groups", None)

        def enabled(field):
            return active is None or field in active

        valid_rows = np.flatnonzero((candidates >= 0) & (candidates < len(self.catalog)))
        columns = {row: column for column, row in enumerate(valid_rows)}
        matching = {}
        if hist and len(valid_rows):
            for field in ["title", "abstract"]:
                if not enabled(field):
                    continue
                selected = candidates[valid_rows]
                similarities = (self.tfidf[field][hist] @ self.tfidf[field][selected].T).toarray()
                query = sparse.csr_matrix(weights.reshape(1, -1)) @ self.counts[field][hist]
                documents = self.counts[field][selected].copy()
                lengths = np.repeat(self.lengths[field][selected], np.diff(documents.indptr))
                denominator = documents.data + 1.2 * (
                    1 - 0.75 + 0.75 * lengths / self.avg_length[field]
                )
                documents.data = (
                    documents.data * 2.2 / denominator * self.idf[field][documents.indices]
                )
                matching[field] = (similarities, (query @ documents.T).toarray().ravel())

        def entities(record, field):
            return (
                {e["id"]: e["confidence"] for e in record.get(field, [])} if enabled(field) else {}
            )

        htitle, habstract = {}, {}
        for h in hist:
            for target, field in [(htitle, "title_entities"), (habstract, "abstract_entities")]:
                for key, value in entities(self.catalog[h], field).items():
                    target[key] = max(target.get(key, 0), value)
        entity_profile = (
            np.mean(self.entity_vectors[hist], axis=0)
            if hist and self.entity_vectors is not None and enabled("title_entities")
            else None
        )

        for row_idx, item in enumerate(candidates):
            if not 0 <= item < len(self.catalog):
                result[row_idx, -1] = not hist
                continue
            article = self.catalog[item]
            out = {}
            for field in ["title", "abstract"]:
                out[f"{field}_present"] = bool(article.get(field)) and enabled(field)
                if hist and enabled(field):
                    # Preserve scalar reduction order while batching sparse products.
                    sim = matching[field][0][:, columns[row_idx]].copy()
                    out.update(
                        {
                            f"{field}_tfidf_mean": float(sim.mean()),
                            f"{field}_tfidf_max": float(sim.max()),
                            f"{field}_tfidf_recency": float(sim @ weights),
                        }
                    )
                    out[f"{field}_bm25"] = float(matching[field][1][columns[row_idx]])
            for field in ["category", "subcategory"]:
                if hist and article.get(field) and enabled(field):
                    matches = np.array([self.catalog[h].get(field) == article[field] for h in hist])
                    out.update(
                        {
                            f"{field}_count": matches.sum(),
                            f"{field}_ratio": matches.mean(),
                            f"{field}_recency": matches @ weights,
                        }
                    )

            title = entities(article, "title_entities")
            abstract = entities(article, "abstract_entities")
            current, previous = title | abstract, htitle | habstract
            overlap = current.keys() & previous.keys()
            out.update(
                entity_overlap=len(overlap),
                entity_jaccard=len(overlap) / max(1, len(current.keys() | previous.keys())),
                title_title_overlap=len(title.keys() & htitle.keys()),
                title_abstract_overlap=len(title.keys() & habstract.keys()),
                abstract_abstract_overlap=len(abstract.keys() & habstract.keys()),
                confidence_overlap=sum(min(current[k], previous[k]) for k in overlap),
                history_missing=not hist,
            )
            if self.entity_vectors is not None and enabled("title_entities"):
                a = self.entity_vectors[item]
                b = entity_profile if entity_profile is not None else np.zeros_like(a)
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                out["entity_cosine"] = float(a @ b / norm) if norm else 0.0
                out["entity_vector_present"] = bool(np.linalg.norm(a))
            result[row_idx] = [out.get(name, 0.0) for name in self.names]
        return result

    def score(self, history, candidates, variant="C06"):
        if variant == "C00":
            if not hasattr(self, "original"):
                if not hasattr(self, "train_indices"):
                    raise ValueError(
                        "Rebuild lexical artifact with internal-train fit provenance for C00"
                    )
                self.original = OriginalContentMatcher(self.catalog, self.train_indices)
            return self.original.score(history, candidates)
        features = self.features(history, candidates)
        f = {name: features[:, i] for i, name in enumerate(self.names)}
        if variant in ["C01", "C02"]:
            return (
                0.7 * f["title_tfidf_recency"]
                + 0.15 * f["category_recency"]
                + 0.15 * f["subcategory_recency"]
            )
        if variant == "C03":
            return f["title_bm25"] + 0.2 * f["abstract_bm25"]
        if variant == "C04":
            return 0.5 * f["title_tfidf_mean"] + 0.5 * f["title_tfidf_max"]
        if variant == "C05":
            return f["entity_jaccard"] + f["confidence_overlap"]
        if variant == "C06":
            return (
                0.4 * f["title_tfidf_recency"]
                + 0.2 * f["title_tfidf_max"]
                + 0.1 * f["abstract_tfidf_recency"]
                + 0.1 * f["category_recency"]
                + 0.1 * f["subcategory_recency"]
                + 0.1 * f["entity_jaccard"]
            )
        raise ValueError(f"Unsupported classical variant {variant}")


class OriginalContentMatcher:
    """Exact exp05 feature/scoring method, fitted on internal-train content only."""

    names = []

    def __init__(self, catalog, train_indices, max_features=20000, min_df=2):
        self.catalog = catalog
        self.train_indices = list(map(int, train_indices))
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            strip_accents="unicode",
            stop_words="english",
            sublinear_tf=True,
            dtype=np.float32,
        )
        texts = [(row.get("title") or "").strip() for row in catalog]
        self.vectorizer.fit([texts[i] for i in self.train_indices])
        self.matrices = {"title": self.vectorizer.transform(texts).tocsr()}
        self.encoders = {}
        for field in ["category", "subcategory"]:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
            values = np.array([[(row.get(field) or "").strip()] for row in catalog], dtype=object)
            encoder.fit(values[self.train_indices])
            self.matrices[field] = encoder.transform(values).tocsr()
            self.encoders[field] = encoder
        self.weights = {"title": 0.70, "category": 0.15, "subcategory": 0.15}
        from src.models.neural_content.utils import digest

        self.fit_identity = {
            "method": "exp05-original-internal-v1",
            "train_indices_hash": digest(self.train_indices),
            "title_max_features": max_features,
            "min_df": min_df,
            "history_truncation": None,
            "history_deduplication": "np.unique valid original indices",
            "fallback": "zero",
        }

    def score(self, history, candidates, variant="C00"):
        if variant != "C00":
            raise ValueError("OriginalContentMatcher only implements C00")
        candidates = np.asarray(candidates, dtype=np.int64)
        history = np.asarray(history, dtype=np.int64)
        history = np.unique(history[(history >= 0) & (history < len(self.catalog))])
        valid = (candidates >= 0) & (candidates < len(self.catalog))
        scores = np.zeros(len(candidates), dtype=np.float32)
        if not len(history):
            return scores
        for field, matrix in self.matrices.items():
            profile = sparse.csr_matrix(matrix[history].mean(axis=0), dtype=np.float32)
            norm = float(np.sqrt(profile.multiply(profile).sum()))
            if norm > 0:
                profile = profile / norm
                similarity = np.asarray(
                    (matrix[candidates[valid]] @ profile.T).toarray(), dtype=np.float32
                ).ravel()
                scores[valid] += self.weights[field] * similarity
        return scores
