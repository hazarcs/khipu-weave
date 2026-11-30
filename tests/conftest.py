import pandas as pd
import pytest


@pytest.fixture
def books_dataset(tmp_path):
    # Keep the experiment's split and batch sizes with fully synthetic rows.
    row_count = 550
    dataset = tmp_path / "datasets" / "amazon_bestselling_books.csv"
    dataset.parent.mkdir()
    pd.DataFrame(
        {
            "Name": [f"Fixture book {i % 25}" for i in range(row_count)],
            "Author": [f"Fixture author {i % 9}" for i in range(row_count)],
            "User Rating": [4.1, 4.7] * (row_count // 2),
            "Reviews": range(1000, 1000 + row_count),
            "Price": [10, 30] * (row_count // 2),
            "Year": [2010] * row_count,
            "Genre": ["Fiction", "Non Fiction"] * (row_count // 2),
        }
    ).to_csv(dataset, index=False)
    return dataset
