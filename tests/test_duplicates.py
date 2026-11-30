import pandas as pd
import pytest

from khipu_weave import duplicates as d


def test_exact_and_normalized_groups_do_not_delete_rows_or_use_target():
    frame = pd.DataFrame(
        {"name": ["Book", "Book", " book "], "year": [2020, 2020, 2021], "target": [1, 2, 3]}
    )
    detector = d.DuplicateDetector(exclude_columns=["target"])
    pd.testing.assert_frame_equal(detector.fit_transform(frame), frame)
    assert any(g["kind"] == "exact" and g["rows"] == [0, 1] for g in detector.groups_)
    assert not any(2 in g["rows"] for g in detector.groups_)
    assert "target" not in str(detector.groups_)


def test_normalized_matching_handles_spelling_formats_but_preserves_code_identity():
    frame = pd.DataFrame({"name": ["Book", " book "], "code": ["001", "002"]})
    detector = d.DuplicateDetector()
    detector.fit_transform(frame)
    assert not detector.groups_
    detector = d.DuplicateDetector(columns=["name"])
    detector.fit_transform(frame)
    assert detector.groups_[0]["kind"] == "normalized"


def test_explicit_duplicate_removal_returns_positionally_aligned_targets_and_mask():
    frame = pd.DataFrame({"x": [1, 1, 2]}, index=[9, 9, 9])
    y = pd.Series([10, 20, 30], index=[7, 8, 9])
    result, target, mask = d.drop_duplicate_rows(frame, y)
    assert result.x.tolist() == [1, 2]
    assert target.tolist() == [10, 30]
    assert mask.tolist() == [True, False, True]
    with pytest.raises(ValueError):
        d.drop_duplicate_rows(frame, [1])


class PairBackend:
    def __init__(self, bad=False):
        self.calls = []
        self.bad = bad

    def complete(self, *, system, payload):
        self.calls.append(payload)
        judgments = []
        for pair in payload["pairs"]:
            judgments.append(
                {
                    "pair_id": "unknown" if self.bad else pair["pair_id"],
                    "decision": "same_entity",
                    "reason": "Name spelling variation; review required before any merge",
                    "evidence": [
                        {"side": side, "column": "name", "value": pair[side]["name"]}
                        for side in ["left", "right"]
                    ],
                }
            )
        return {"judgments": judgments}


def test_near_duplicate_review_is_bounded_excludes_secrets_and_never_merges():
    frame = pd.DataFrame(
        {"name": ["MacBook Pro", "MacBook Prp", "MacBook Proo"], "target": ["SECRET"] * 3}
    )
    backend = PairBackend()
    reviewer = d.LLMDuplicateReviewer(
        backend=backend, columns=["name"], max_pairs=1, threshold=0.8, exclude_columns=["target"]
    )
    pd.testing.assert_frame_equal(reviewer.fit_transform(frame), frame)
    assert len(reviewer.report_) == 1
    assert reviewer.report_.decision.tolist() == ["same_entity"]
    assert "SECRET" not in str(backend.calls)
    assert sum(len(c["pairs"]) for c in backend.calls) == 1


def test_invalid_near_duplicate_pair_reference_cannot_confirm_another_pair():
    reviewer = d.LLMDuplicateReviewer(backend=PairBackend(bad=True), threshold=0.8)
    reviewer.fit_transform(pd.DataFrame({"name": ["MacBook Pro", "MacBook Prp"]}))
    assert reviewer.report_.decision.tolist() == ["unverified"]


def test_mixed_numeric_rows_never_round_distinct_large_integers_into_duplicates():
    frame = pd.DataFrame({"serial": [9007199254740992, 9007199254740993], "v": [0.0, 0.0]})
    detector = d.DuplicateDetector()
    detector.fit_transform(frame)
    assert detector.groups_ == []
    result, _, mask = d.drop_duplicate_rows(frame)
    pd.testing.assert_frame_equal(result, frame)
    assert mask.tolist() == [True, True]
