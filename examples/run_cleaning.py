"""Dataset cleaning CLI; see --help. Actual runs call the configured LLM API."""

from khipu_weave.cleaning_pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
