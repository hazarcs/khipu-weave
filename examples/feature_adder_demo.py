import argparse
from pathlib import Path

import pandas as pd

from khipu_weave import ChatBackend, LLMFeatureAdder
from khipu_weave._example_data import books_csv_path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explore LLM-derived features on the Books dataset."
    )
    parser.add_argument("--input", type=Path, help="Use a local CSV instead of the Kaggle source")
    args = parser.parse_args()
    df = pd.read_csv(books_csv_path(args.input))
    backend = ChatBackend.from_env(str(ROOT / ".env"))

    print("Which experiment do you want to run?")
    print("  1 — User selects features from LLM candidate list")
    print("  2 — LLM generates 10 features")
    print("  3 — User provides dataset description")
    experiment = input("Enter 1, 2, or 3: ").strip()

    if experiment == "1":
        adder = LLMFeatureAdder(
            backend=backend, batch_size=10, discovery_sample=10, n_features=5, interactive=True
        )
    elif experiment == "2":
        adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=10, n_features=10)
    elif experiment == "3":
        adder = LLMFeatureAdder(
            backend=backend, batch_size=10, discovery_sample=10, n_features=5, ask_description=True
        )
    else:
        print("Invalid choice. Running default (2 features, no interaction).")
        adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=10)

    result = adder.fit_transform(df)

    print("\nFeatures the LLM decided to add:", adder.features_to_add_)
    print("Reasons:", adder.feature_reasons_)
    print("\nReport status counts:")
    print(
        adder.report_["status"].value_counts()
        if not adder.report_.empty
        else "EMPTY — no rows were processed at all"
    )
    print("\nFeature values:")
    print(result[adder.features_to_add_].to_string())


if __name__ == "__main__":
    main()
