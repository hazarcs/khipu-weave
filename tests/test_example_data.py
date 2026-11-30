import sys
from io import StringIO
from types import SimpleNamespace

import pandas as pd
import pytest


def test_books_uses_the_original_csv_in_kaggle_cache(monkeypatch, tmp_path):
    from khipu_weave._example_data import books_csv_path

    cached = tmp_path / "bestsellers with categories.csv"
    csv = b"Name,Genre\nExample book,Fiction\n"
    cached.write_bytes(csv)

    def dataset_download(handle, *, path):
        assert handle == "sootersaalu/amazon-top-50-bestselling-books-2009-2019/versions/1"
        assert path == cached.name
        return str(cached)

    monkeypatch.setitem(
        sys.modules, "kagglehub", SimpleNamespace(dataset_download=dataset_download)
    )

    path = books_csv_path()

    assert path == cached
    assert path.read_bytes() == csv


def test_local_overrides_can_run_without_kagglehub(monkeypatch, tmp_path):
    from khipu_weave._example_data import books_csv_path, read_auto_mpg

    monkeypatch.setitem(sys.modules, "kagglehub", None)
    source = tmp_path / "custom.csv"
    source.write_text("car_name;mpg\nsample;20\n")

    assert books_csv_path(source) == source
    assert read_auto_mpg(source, sep=";").to_dict(orient="records") == [
        {"car_name": "sample", "mpg": 20}
    ]


def test_books_reports_the_optional_dependency_when_missing(monkeypatch):
    from khipu_weave._example_data import books_csv_path

    monkeypatch.setitem(sys.modules, "kagglehub", None)

    with pytest.raises(RuntimeError, match=r"\[datasets\]"):
        books_csv_path()


def test_auto_mpg_reads_the_uci_csv_without_the_car_identifier(monkeypatch):
    from khipu_weave._example_data import read_auto_mpg

    read_csv = pd.read_csv

    def read_remote(source, **options):
        assert source == "https://archive.ics.uci.edu/static/public/9/data.csv"
        csv = StringIO("car_name,mpg,weight\nexample,19.5,900\n")
        return read_csv(csv, **options)

    monkeypatch.setattr(pd, "read_csv", read_remote)

    result = read_auto_mpg(dtype={"weight": "float64"})

    expected = pd.DataFrame({"mpg": [19.5], "weight": [900.0]})
    pd.testing.assert_frame_equal(result, expected)
