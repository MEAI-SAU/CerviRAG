# Data availability
`rag_feature_meta.csv` contains field definitions, not individual patient records.
`example_case_table.csv` is generated entirely from a seeded random number generator.
It is not sampled, fitted, anonymized, or resampled from the clinical cohort.
`raw_case_table_template.csv` contains column headers only.

The original individual-level clinical dataset is not distributed in this release.
Its release and any access process require authorization from the data custodians;
this package does not promise access that has not been approved.

For an authorized local study, create `data/private/rag_case_table.csv` using your own data.
See `docs/data_dictionary.md`, `docs/preprocessing.md`, and `docs/feature_engineering.md`.
