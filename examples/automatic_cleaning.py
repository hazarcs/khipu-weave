"""Live schema-free toy example. Loads .env and calls the configured provider.

Run with --apply to edit values; the default only proposes changes. Prints toy
data, the inferred plan and findings, never API configuration or credentials.
"""

import argparse
import json
from dataclasses import replace

import pandas as pd

from khipu_weave import ChatBackend, LLMDataCleaner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    data = pd.DataFrame(
        {
            "genre": ["Fiction", "fiction", "ficton", "Poetry"],
            "duration": ["2 hours", "30 minutes", "1 hour", "45 minutes"],
        }
    )
    cleaner = LLMDataCleaner(
        backend=replace(ChatBackend.from_env(), timeout=45, max_retries=0),
        operations=("categories", "formats"),
        mode="apply" if args.apply else "propose",
    )
    cleaned = cleaner.fit_transform(data)
    print(json.dumps(cleaner.cleaning_plan_, indent=2))
    print(cleaned.to_string(index=False))
    print(cleaner.report_.to_string(index=False))


if __name__ == "__main__":
    main()
