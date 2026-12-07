import numpy as np

from src.analysis.error_analysis import tag_impression
from src.evaluation.item_slices import HEAD, LONG_TAIL


def test_tag_impression_flags_measurable_causes():
    news = {
        "category": ["sports", "sports", "finance", "tech"],
        "title": ["a", "b", "c", "d"],
        "has_entity": [True, True, False, True],
        "has_abstract": [True, False, True, True],
    }
    head = np.array([HEAD, LONG_TAIL, LONG_TAIL, HEAD])
    tags = tag_impression([0, 1], [2], 60, {2: False}, news, head)
    assert tags["topic_shift"] and tags["cold_click"] and tags["no_entity_click"]
    assert tags["many_candidates"] and not tags["popular_click"]
    assert not tags["empty_history"] and tags["short_history"]
    tags = tag_impression([], [3], 5, {3: True}, news, head)
    assert tags["empty_history"] and tags["popular_click"] and not tags["topic_shift"]
