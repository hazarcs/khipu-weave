import pandas as pd

from khipu_weave import BackendError, LLMDataCleaner


class FindingsBackend:
    def __init__(self, bad=False, split=False):
        self.bad, self.split = bad, split

    def complete(self, *, system, payload):
        if self.split and len(payload["records"]) > 1:
            raise BackendError("Too long", reason_code="output_limit")
        row = next((i for i, r in enumerate(payload["records"]) if r["area"] < 0), None)
        if row is None:
            return {"changes": [], "issues": []}
        issue = {
            "row": 0 if self.bad else row,
            "column": "area",
            "reason": "Negative area",
            "row_id": payload["row_ids"][row],
            "original": payload["records"][row]["area"],
            "evidence": [{"column": "area", "value": payload["records"][row]["area"]}],
        }
        return {"changes": [], "issues": [issue]}


def test_issue_with_another_rows_value_cannot_flag_an_innocent_row():
    cleaner = LLMDataCleaner(
        backend=FindingsBackend(bad=True),
        schema={"area": {"type": "number"}},
        operations=("detect",),
        verify_issues=True,
    )
    frame = pd.DataFrame({"area": [14778, -4113]}, index=[5, 5])
    pd.testing.assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert not cleaner.report_.status.eq("flagged").any()
    rejected = cleaner.report_.query('status == "rejected"')
    assert len(rejected) == 1 and rejected.row_position.isna().all()


def test_verified_issue_identifies_the_correct_position_with_duplicate_index_labels():
    cleaner = LLMDataCleaner(
        backend=FindingsBackend(),
        schema={"area": {"type": "number"}},
        operations=("detect",),
        verify_issues=True,
    )
    cleaner.fit_transform(pd.DataFrame({"area": [14778, -4113]}, index=[5, 5]))
    assert cleaner.report_.query('status == "flagged"').row_position.tolist() == [1]


def test_row_tokens_survive_output_limit_subbatch_splitting():
    cleaner = LLMDataCleaner(
        backend=FindingsBackend(split=True),
        schema={"area": {"type": "number"}},
        operations=("detect",),
        verify_issues=True,
    )
    cleaner.fit_transform(pd.DataFrame({"area": [1, -2, -3, 4]}))
    assert cleaner.report_.query('status == "flagged"').row_position.tolist() == [1, 2]
