from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from src.features.lexical_matching import LexicalMatcher, recency_weights
from src.models.neural_content.utils import ordered_history


def _scalar_lexical_reference(self, history, candidates):
    candidates = np.asarray(candidates, dtype=np.int64)
    result = np.zeros((len(candidates), len(self.names)), dtype=np.float32)
    hist = ordered_history(
        [int(x) for x in history if 0 <= x < len(self.catalog)], self.max_history
    )
    weights = recency_weights(len(hist), self.recency, self.decay)
    active = getattr(self, "active_groups", None)

    def enabled(field):
        return active is None or field in active

    for row_idx, item in enumerate(candidates):
        if not 0 <= item < len(self.catalog):
            result[row_idx, -1] = not hist
            continue
        article = self.catalog[item]
        out = {}
        for field in ["title", "abstract"]:
            out[f"{field}_present"] = bool(article.get(field)) and enabled(field)
            if hist and enabled(field):
                sim = (self.tfidf[field][hist] @ self.tfidf[field][item].T).toarray().ravel()
                out.update(
                    {
                        f"{field}_tfidf_mean": float(sim.mean()),
                        f"{field}_tfidf_max": float(sim.max()),
                        f"{field}_tfidf_recency": float(sim @ weights),
                    }
                )
                query = sparse.csr_matrix(weights.reshape(1, -1)) @ self.counts[field][hist]
                doc = self.counts[field][item].copy()
                denom = doc.data + 1.2 * (
                    1 - 0.75 + 0.75 * self.lengths[field][item] / self.avg_length[field]
                )
                doc.data = doc.data * 2.2 / denom * self.idf[field][doc.indices]
                out[f"{field}_bm25"] = float((query @ doc.T).toarray()[0, 0])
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

        def entities(record, field):
            return (
                {e["id"]: e["confidence"] for e in record.get(field, [])} if enabled(field) else {}
            )

        title = entities(article, "title_entities")
        abstract = entities(article, "abstract_entities")
        htitle, habstract = ({}, {})
        for h in hist:
            for target, field in [(htitle, "title_entities"), (habstract, "abstract_entities")]:
                for key, value in entities(self.catalog[h], field).items():
                    target[key] = max(target.get(key, 0), value)
        current, previous = (title | abstract, htitle | habstract)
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
            b = np.mean(self.entity_vectors[hist], axis=0) if hist else np.zeros_like(a)
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            out["entity_cosine"] = float(a @ b / norm) if norm else 0.0
            out["entity_vector_present"] = bool(np.linalg.norm(a))
        result[row_idx] = [out.get(name, 0.0) for name in self.names]
    return result


@pytest.mark.parametrize(
    "groups", [None, ["title"], ["title", "abstract"], ["title_entities", "category"]]
)
@pytest.mark.parametrize("history", [[], [-1, 0, 3, 3, 9, 25], list(range(55))])
def test_batched_lexical_matches_scalar_reference(groups, history):
    rng = np.random.default_rng(37)
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "theta"]
    catalog = []
    for i in range(70):
        catalog.append(
            {
                "title": " ".join(rng.choice(words, size=8)),
                "abstract": " ".join(rng.choice(words, size=13)) if i % 3 else "",
                "category": str(i % 3) if i % 4 else "",
                "subcategory": str(i % 7),
                "title_entities": [{"id": "Q" + str(i % 5), "confidence": i / 80}] if i % 2 else [],
                "abstract_entities": [{"id": "Q" + str(i % 7), "confidence": 0.4}] if i % 4 else [],
            }
        )
    matcher = LexicalMatcher(catalog, np.arange(60))
    matcher.entity_vectors = rng.normal(size=(70, 10)).astype(np.float32)
    matcher.entity_vectors[0] = 0
    matcher.active_groups = groups
    candidates = [-1, 0, 2, 6, 6, 13, 69, 150]
    expected = _scalar_lexical_reference(matcher, history, candidates)
    actual = matcher.features(history, candidates)
    np.testing.assert_array_equal(actual, expected)
