import copy

import pandas as pd
import pytest
from sklearn.base import clone

from khipu_weave import (
    LLMCategoryNormalizer,
    LLMDataCleaner,
    LLMErrorDetector,
    LLMFormatNormalizer,
    LLMValueRepairer,
)


class Backend:
    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def complete(self, *, system, payload):
        self.calls.append(copy.deepcopy(payload))
        if payload["operation"] == "discover":
            return copy.deepcopy(self.plan)
        records = payload["records"]
        changes = []
        for i, row in enumerate(records):
            if row.get("genre") == "ficton":
                changes.append(
                    dict(
                        row=i,
                        column="genre",
                        value="Fiction",
                        reason="Typo",
                        evidence=[dict(column="genre", value="ficton")],
                    )
                )
        return dict(changes=changes, issues=[])


def plan():
    return dict(
        schema={
            "genre": dict(
                type="string", categories=["Fiction", "Poetry"], aliases={"ficton": "Fiction"}
            )
        },
        constraints=[],
        reason="Genre labels with an apparent spelling error",
    )


def test_schema_free_categories_apply_inferred_mapping_and_report_provenance():
    cleaner = LLMCategoryNormalizer(backend=Backend(plan()))
    result = cleaner.fit_transform(pd.DataFrame({"genre": ["ficton", "Poetry"]}))
    assert result.genre.tolist() == ["Fiction", "Poetry"]
    assert cleaner.schema is None
    assert cleaner.report_.iloc[0].verification == "inferred"
    assert cleaner.cleaning_plan_["origin"] == "inferred"


def test_transform_reuses_plan_and_does_not_learn_from_test_data():
    backend = Backend(plan())
    cleaner = LLMCategoryNormalizer(backend=backend).fit(pd.DataFrame({"genre": ["ficton"]}))
    before = copy.deepcopy(cleaner.cleaning_plan_)
    result = cleaner.transform(pd.DataFrame({"genre": ["Poetry"]}))
    assert result.genre.tolist() == ["Poetry"]
    assert sum(c["operation"] == "discover" for c in backend.calls) == 1
    assert cleaner.cleaning_plan_ == before


def test_propose_mode_preserves_input_and_reports_inferred_proposal():
    cleaner = LLMCategoryNormalizer(backend=Backend(plan()), mode="propose")
    frame = pd.DataFrame({"genre": ["ficton"]})
    pd.testing.assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.iloc[0].status == "proposed"
    assert cleaner.report_.iloc[0].verification == "inferred"


def test_exclusions_and_y_never_enter_discovery():
    backend = Backend(plan())
    cleaner = LLMCategoryNormalizer(backend=backend, exclude_columns=["private"])
    cleaner.fit(pd.DataFrame({"genre": ["ficton"], "private": ["SECRET"]}), y=["TARGET"])
    assert "SECRET" not in str(backend.calls)
    assert "private" not in str(backend.calls)
    assert "TARGET" not in str(backend.calls)


@pytest.mark.parametrize(
    "bad",
    [
        dict(schema={"unknown": {"type": "string"}}, constraints=[], reason="bad"),
        dict(schema={"genre": {"type": "python"}}, constraints=[], reason="bad"),
        dict(schema={"genre": {"type": "string", "code": "run()"}}, constraints=[], reason="bad"),
        dict(schema={}, constraints=[], reason="bad"),
        dict(schema={"genre": {"type": "string"}}, constraints=["execute code"], reason="bad"),
        dict(schema={"genre": {"type": []}}, constraints=[], reason="bad"),
        dict(
            schema={"genre": {"type": "string"}},
            constraints=[dict(name=[], left="genre", right="genre", op="eq")],
            reason="bad",
        ),
    ],
)
def test_invalid_discovery_plan_is_rejected(bad):
    with pytest.raises(ValueError):
        LLMDataCleaner(backend=Backend(bad)).fit(pd.DataFrame({"genre": ["Fiction"]}))


def test_explicit_schema_bypasses_discovery():
    backend = Backend(plan())
    cleaner = LLMCategoryNormalizer(backend=backend, schema=plan()["schema"])
    cleaner.fit_transform(pd.DataFrame({"genre": ["ficton"]}))
    assert all(c["operation"] != "discover" for c in backend.calls)
    assert cleaner.report_.iloc[0].verification == "verified"
    assert cleaner.cleaning_plan_["origin"] == "explicit"


def test_profile_is_bounded_and_refit_discovers_again():
    backend = Backend(dict(schema={"text": dict(type="string")}, constraints=[], reason="Text"))
    cleaner = LLMFormatNormalizer(backend=backend)
    frame = pd.DataFrame({"text": [str(i) + "x" * 2000 for i in range(150)]})
    cleaner.fit(frame)
    profile = backend.calls[0]
    assert len(profile["sample_records"]) <= 50
    assert len(profile["columns"]["text"]["examples"]) <= 20
    assert max(len(row["text"]) for row in profile["sample_records"]) <= 500
    cleaner.fit(frame.iloc[:1])
    assert sum(c["operation"] == "discover" for c in backend.calls) == 2
    assert clone(cleaner).schema is None


def test_empty_automatic_input_is_rejected_without_requests():
    backend = Backend(plan())
    with pytest.raises(ValueError):
        LLMDataCleaner(backend=backend).fit(pd.DataFrame({"genre": []}))
    assert not backend.calls


def test_discovery_accepts_dtype_spelling_without_changing_explicit_schema_contract():
    inferred = plan()
    inferred["schema"]["genre"]["dtype"] = inferred["schema"]["genre"].pop("type")
    cleaner = LLMCategoryNormalizer(backend=Backend(inferred))
    result = cleaner.fit_transform(pd.DataFrame({"genre": ["ficton", "Poetry"]}))
    assert result.genre.tolist() == ["Fiction", "Poetry"]
    assert cleaner.schema_["genre"]["type"] == "string"
    assert "dtype" not in cleaner.schema_["genre"]


def test_discovery_rejects_conflicting_type_and_dtype():
    inferred = plan()
    inferred["schema"]["genre"]["dtype"] = "integer"
    with pytest.raises(ValueError, match="Conflicting"):
        LLMCategoryNormalizer(backend=Backend(inferred)).fit(pd.DataFrame({"genre": ["ficton"]}))


def test_automatic_detector_marks_inferred_relationship_and_keeps_values():
    inferred = dict(
        schema={"genre": dict(type="string")},
        constraints=[dict(name="ordering", left="genre", op="le", right="other", type="string")],
        reason="Possible ordering",
    )
    frame = pd.DataFrame({"genre": ["Z"], "other": ["A"]})
    detector = LLMErrorDetector(backend=Backend(inferred))
    pd.testing.assert_frame_equal(detector.fit_transform(frame), frame)
    assert detector.report_.iloc[0].verification == "inferred_rule"


def test_inferred_repair_sources_are_reported_as_inferred_authorization():
    class RepairBackend(Backend):
        def complete(self, *, system, payload):
            if payload["operation"] == "discover":
                return dict(
                    schema={"ram": dict(type="integer", unit="GB", source_columns=["description"])},
                    constraints=[],
                    reason="Explicit RAM evidence",
                )
            return dict(
                changes=[
                    dict(
                        row=0,
                        column="ram",
                        value=8,
                        reason="Explicit RAM",
                        evidence=[dict(column="description", value="RAM: 8 GB")],
                    )
                ],
                issues=[],
            )

    cleaner = LLMValueRepairer(backend=RepairBackend(None))
    result = cleaner.fit_transform(pd.DataFrame({"ram": [None], "description": ["RAM: 8 GB"]}))
    assert result.ram.iloc[0] == 8
    assert cleaner.report_.iloc[0].verification == "inferred"


def test_failed_refit_invalidates_previous_fitted_plan():
    backend = Backend(plan())
    cleaner = LLMCategoryNormalizer(backend=backend).fit(pd.DataFrame({"genre": ["ficton"]}))
    backend.plan = dict(schema={}, constraints=[], reason="Invalid")
    with pytest.raises(ValueError):
        cleaner.fit(pd.DataFrame({"genre": ["Poetry"]}))
    assert not hasattr(cleaner, "schema_")
    assert not hasattr(cleaner, "cleaning_plan_")
