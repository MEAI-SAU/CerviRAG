# Data

This directory is used for local CerviRAG data files. The original clinical dataset is not included in this repository because it contains patient-level medical information.

## Dataset overview

CerviRAG is designed for structured clinical data collected during external beam radiotherapy (EBRT) in cervical cancer patients who subsequently receive intracavitary brachytherapy.

The prediction task is a three-class dose-fractionation regimen classification problem:

```text
0: 7Gy × 4f
1: 6Gy × 5f
2: 7Gy × 5f
```

Each row in the case table represents one patient-level treatment case. The feature space is organized by clinical role and treatment stage, including baseline clinical variables, blood indicators, SCC-related markers, tumor measurements, and derived longitudinal changes.

## Required local files

For local experiments, place the following files in this directory:

```text
data/
├── rag_case_table.csv
└── rag_feature_meta.csv
```

These CSV files should remain local and should not be committed to GitHub.

## Case table

`rag_case_table.csv` should contain the structured patient-level feature table and one target label column. The table should not include direct identifiers such as patient names, hospital numbers, admission numbers, phone numbers, addresses, or free-text notes.

## Feature metadata

`rag_feature_meta.csv` defines how each feature is used by CerviRAG. Required columns include:

```text
feature, feature_cn, role, stage, type, source,
is_target, use_for_retrieval, use_for_counterevidence, use_for_prompt
```

Supported `role` values:

```text
id, label, baseline, blood, scc, tumor
```

Supported `stage` values:

```text
none, start, early, mid, late, end, derived
```

## Privacy note

Do not upload real clinical data, raw LLM prompts, LLM responses, model outputs, checkpoints, or experimental results.
