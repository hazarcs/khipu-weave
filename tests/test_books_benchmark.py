import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from khipu_weave.cleaning_pipeline import _load_truth
from khipu_weave.evaluation import evaluate_cleaning
from khipu_weave.verification import verify_change


def test_benchmark_cli_uses_provider_data_when_input_is_omitted(
    tmp_path, monkeypatch, books_dataset
):
    from benchmarks import prepare_books_benchmark as benchmark

    def provider_csv(path=None):
        assert path is None
        return books_dataset

    output = tmp_path / "benchmark"
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(benchmark, "books_csv_path", provider_csv, raising=False)
    monkeypatch.setattr(sys, "argv", ["prepare_books_benchmark.py", "--output-dir", str(output)])

    benchmark.main()

    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["sample_rows"] == 100
    assert metadata["source_sha256"] == hashlib.sha256(books_dataset.read_bytes()).hexdigest()


def test_all_rows_benchmark_uses_every_row_without_overwriting_the_source(tmp_path):
    source = tmp_path / "books.csv"
    pd.DataFrame(
        {
            "Name": [f"Book {i}" for i in range(550)],
            "Author": [f"Author {i}" for i in range(550)],
            "User Rating": [4.5] * 550,
            "Reviews": list(range(1000, 1550)),
            "Price": [10] * 550,
            "Year": [2010] * 550,
            "Genre": ["Fiction", "Non Fiction"] * 275,
        }
    ).to_csv(source, index=False)
    original = source.read_bytes()
    a, b = tmp_path / "a", tmp_path / "b"
    metadata = builder()(source, a, seed=42, sample_size=None)
    builder()(source, b, seed=42, sample_size=None)
    assert metadata["sample_rows"] == 550
    assert metadata["injected_errors"] == 330
    assert metadata["repairable_errors"] == 220
    assert metadata["required_abstentions"] == 110
    assert metadata["untouched_scored_cells"] == 2970
    assert pd.read_csv(a / "sample_rows.csv").source_row_position.tolist() == list(range(550))
    assert source.read_bytes() == original
    assert (a / "input.csv").read_bytes() == (b / "input.csv").read_bytes()
    assert (a / "labels.json").read_bytes() == (b / "labels.json").read_bytes()
    truth, expected, columns = _load_truth(
        a / "labels.json",
        pd.read_csv(a / "input.csv", dtype=object, keep_default_na=False, na_values=[""]),
        ["Genre"],
    )
    actual_source = pd.read_csv(
        a / "input.csv", dtype=object, keep_default_na=False, na_values=[""]
    )
    score = evaluate_cleaning(
        actual_source,
        expected,
        expected,
        pd.DataFrame(),
        errors=truth["errors"],
        abstain_cells=truth["abstain_cells"],
        columns=columns,
        schema=truth["schema"],
        numeric_text_equivalence=True,
    )
    assert score["counts"]["correct_repairs"] == 220
    assert score["counts"]["false_edits"] == 0


def builder():
    path = Path(__file__).parents[1] / "benchmarks/prepare_books_benchmark.py"
    spec = importlib.util.spec_from_file_location("books_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prepare_benchmark


def test_numeric_csv_representation_is_not_a_cleaning_error_when_labels_declare_types():
    source = pd.DataFrame({"rating": ["4.7", "3.9"], "count": ["1,234", "123"]})
    expected = pd.DataFrame({"rating": [4.7, 3.9], "count": [1234, 123]})
    result = evaluate_cleaning(
        source,
        expected,
        expected,
        pd.DataFrame(),
        errors=[(0, "count")],
        numeric_text_equivalence=True,
        schema={"rating": {"type": "number"}, "count": {"type": "integer"}},
    )
    assert result["counts"]["correct_repairs"] == 1
    assert result["counts"]["false_edits"] == 0
    assert result["counts"]["edited_cells"] == 1


def test_benchmark_is_reproducible_and_has_honest_noop_and_perfect_baselines(tmp_path):
    # Test the builder, not the availability/licensing of a downloaded dataset.
    source = tmp_path / "books.csv"
    pd.DataFrame(
        {
            "Name": [f"Book {i}" for i in range(120)],
            "Author": [f"Author {i}" for i in range(120)],
            "User Rating": [4.0 + (i % 10) / 10 for i in range(120)],
            "Reviews": [1000 + i * 13 for i in range(120)],
            "Price": [5 + i % 20 for i in range(120)],
            "Year": [2009 + i % 11 for i in range(120)],
            "Genre": ["Fiction" if i % 2 else "Non Fiction" for i in range(120)],
        }
    ).to_csv(source, index=False)
    original = source.read_bytes()
    first, second = tmp_path / "first", tmp_path / "second"
    prepare = builder()
    prepare(source, first)
    prepare(source, second)
    assert (first / "input.csv").read_bytes() == (second / "input.csv").read_bytes()
    assert (first / "labels.json").read_bytes() == (second / "labels.json").read_bytes()
    assert source.read_bytes() == original
    dirty = pd.read_csv(first / "input.csv", dtype=object, keep_default_na=False, na_values=[""])
    truth, expected, columns = _load_truth(first / "labels.json", dirty, ["Genre"])
    assert len(dirty) == 100
    assert len(truth["errors"]) == 60
    assert len(truth["abstain_cells"]) == 20
    assert columns == ["Name", "Author", "User Rating", "Reviews", "Price", "Year"]
    noop = evaluate_cleaning(
        dirty,
        expected,
        dirty,
        pd.DataFrame(),
        errors=truth["errors"],
        abstain_cells=truth["abstain_cells"],
        columns=columns,
        schema=truth["schema"],
        numeric_text_equivalence=truth["numeric_text_equivalence"],
    )
    assert noop["counts"]["total_cells"] == 600
    assert noop["counts"]["repairable_cells"] == 40
    assert noop["counts"]["valid_cells"] == 540
    assert noop["metrics"]["correct_repair_rate"] == 0
    assert noop["counts"]["missed_repairs"] == 40
    perfect = evaluate_cleaning(
        dirty,
        expected,
        expected,
        pd.DataFrame(),
        errors=truth["errors"],
        abstain_cells=truth["abstain_cells"],
        columns=columns,
        schema=truth["schema"],
        numeric_text_equivalence=truth["numeric_text_equivalence"],
    )
    assert perfect["counts"]["correct_repairs"] == 40
    assert perfect["counts"]["false_edits"] == 0
    corruptions = pd.read_csv(first / "corruptions.csv")
    assert corruptions["row_position"].nunique() == 60
    assert corruptions.groupby("kind").size().tolist() == [10] * 6
    reference = pd.read_csv(first / "reference.csv")
    assert reference.Genre.tolist() == pd.read_csv(first / "input.csv").Genre.tolist()
    assert "Genre" not in columns
    assert "Price" in columns
    assert not corruptions.column.eq("Genre").any()
    assert set(corruptions.query('column == "Price"').kind) == {
        "price_decimal_format",
        "price_missing_with_evidence",
    }
    for row in corruptions.query('kind == "review_missing_with_evidence"').row_position:
        note = dirty.loc[row, "Reference Notes"]
        supported, reason = verify_change(
            None,
            int(reference.loc[row, "Reviews"]),
            {"type": "integer", "source_columns": ["Reference Notes"]},
            {"Reference Notes": note},
            [{"column": "Reference Notes", "value": note}],
            "repair",
        )
        assert supported is True, reason
    with pytest.raises(FileExistsError):
        prepare(source, first)
