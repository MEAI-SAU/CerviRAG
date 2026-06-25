# CerviRAG

CerviRAG is a retrieval-augmented large language model framework for predicting dose-fractionation regimens in intracavitary brachytherapy for cervical cancer.

This repository provides the **core implementation** of CerviRAG only. It does not include patient-level clinical data, experimental results, trained checkpoints, raw LLM outputs, or comparative-model code.

## 1. Overview

Dose-fractionation regimen prediction for cervical cancer intracavitary brachytherapy is formulated as a patient-level classification task based on structured clinical evidence collected during external beam radiotherapy (EBRT).

CerviRAG organizes treatment-course evidence into a structured retrieval context and uses an LLM decision layer to predict one of the following candidate regimens:

```text
7Gy × 4f
6Gy × 5f
7Gy × 5f
```

The framework contains four main components:

1. **Data and Feature Preparation**  
   Reads structured case data and feature metadata, performs fold-wise preprocessing, and constructs stage- and role-based feature groups.

2. **Stage-Aware Support Retrieval**  
   Retrieves clinically similar historical cases by combining global similarity, treatment-stage similarity, and clinical-role similarity.

3. **Counter-Evidence Retrieval**  
   Retrieves similar cases with different dose-fractionation labels to provide discriminative counter-evidence.

4. **Iterative Role-Completion Retrieval and LLM Decision Layer**  
   Supplements weakly covered clinical roles and feeds support evidence, counter-evidence, and supplementary evidence into an LLM decision layer.

## 2. Repository structure

The public repository is organized as follows:

```text
CerviRAG/
├── configs/
│   └── cervirag_config.example.yaml
├── data/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── config_utils.py
│   ├── data_utils.py
│   ├── eval_utils.py
│   ├── retrieval_utils.py
│   ├── rag_flexible_module_full_llm.py
│   └── run_cervirag_full_llm.py
├── .gitignore
├── README.md
└── requirements.txt
```

### File descriptions

| File | Description |
|---|---|
| `configs/cervirag_config.example.yaml` | Public example configuration with RAG parameters and generic LLM-layer parameters. |
| `data/.gitkeep` | Keeps the local `data/` directory in the repository without uploading private data. |
| `src/config_utils.py` | Loads and validates YAML configuration files. |
| `src/data_utils.py` | Loads case tables and feature metadata, performs fold-wise preprocessing, and builds feature groups. |
| `src/retrieval_utils.py` | Implements cosine similarity, stage-aware retrieval, support retrieval, counter-evidence retrieval, and role-focused retrieval utilities. |
| `src/rag_flexible_module_full_llm.py` | Implements the CerviRAG model, retrieval-enhanced training logic, iterative role completion, and generic LLM decision layer. |
| `src/run_cervirag_full_llm.py` | Main entry script for running CerviRAG with the full LLM decision layer. |
| `src/eval_utils.py` | Computes metrics and saves local evaluation artifacts. |
| `requirements.txt` | Python package dependencies. |
| `.gitignore` | Prevents private data, checkpoints, outputs, and secrets from being uploaded. |

## 3. Files intentionally excluded

The following files and directories are intentionally excluded from this repository:

```text
data/rag_case_table.csv
data/rag_feature_meta.csv
data/*.xlsx
outputs/
plot_results/
runs/
checkpoints/
*.pt
*.pth
*.ckpt
*.npy
*.npz
*.json
*.pkl
*.pickle
eval_report.txt
config_used.yaml
.env
*.key
secrets.*
```

These files may contain patient-level clinical data, model outputs, evaluation results, checkpoints, raw LLM responses, or private credentials.

## 4. Environment setup

Recommended Python version:

```bash
python >= 3.10
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Core dependencies include:

```text
numpy
pandas
scikit-learn
torch
PyYAML
matplotlib
openpyxl
```

## 5. Data preparation

The code expects two local CSV files:

```text
data/rag_case_table.csv
data/rag_feature_meta.csv
```

These files are **not included** in the public repository.

### 5.1 Case table

`rag_case_table.csv` should contain the structured patient-level feature table and the target label column.

This file should be prepared locally and should not be committed to GitHub.

### 5.2 Feature metadata

`rag_feature_meta.csv` defines how each feature is used by CerviRAG. It should include columns similar to:

```text
feature
feature_cn
role
stage
type
source
is_target
use_for_retrieval
use_for_counterevidence
use_for_prompt
```

Supported clinical roles include:

```text
baseline
blood
scc
tumor
```

Supported treatment stages include:

```text
start
early
mid
late
end
derived
```

The feature metadata is used to construct role-aware and stage-aware retrieval groups.

## 6. Configuration

The public configuration file is:

```text
configs/cervirag_config.example.yaml
```

It contains only RAG parameters and generic LLM-layer parameters. It should not contain any real API key, private endpoint, or specific model name.

Example LLM configuration:

```yaml
llm_head:
  enabled: true
  provider: openai_compatible
  api_mode: chat_completions
  model: your_llm_model_name
  api_key: ""
  api_key_env: LLM_API_KEY
  base_url: https://your-llm-endpoint.example.com/v1
  timeout_seconds: 180
  temperature: 0.0
  max_output_tokens: 180
  save_raw_outputs: false
```

Set the API key locally through an environment variable.

Windows PowerShell:

```powershell
$env:LLM_API_KEY="your_api_key_here"
```

Linux/macOS:

```bash
export LLM_API_KEY="your_api_key_here"
```

For private experiments, create a local configuration file such as:

```text
configs/cervirag_config.local.yaml
```

and ensure it is ignored by Git.

## 7. Running CerviRAG

Run CerviRAG with the full LLM decision layer:

```bash
python -m src.run_cervirag_full_llm \
  --config configs/cervirag_config.example.yaml \
  --outdir outputs/CerviRAG_Run
```

The output directory is local and should not be committed to GitHub.

## 8. Output files

Depending on the configuration, the local output directory may contain:

```text
fold model checkpoints
out-of-fold prediction probabilities
ground-truth labels
evaluation reports
evaluation metadata
configuration snapshots
```

These files are generated during experiments and should remain local.

## 9. Privacy and security

Before pushing to GitHub, verify that the repository does not contain:

```text
patient records
patient identifiers
hospital-private data
API keys
private endpoints
specific LLM service credentials
raw LLM outputs
model checkpoints
experimental result files
```

Recommended checks:

```bash
git status
git diff --cached
```

Search for possible secrets or private model settings:

```bash
findstr /s /i "api_key sk- hk- base_url openai-hk token-plan dashscope aliyuncs qwen deepseek gpt gpt54mini bailian DASHSCOPE_API_KEY" *.py *.yaml *.md
```

On Linux/macOS:

```bash
grep -RniE "api_key|sk-|hk-|base_url|openai-hk|token-plan|dashscope|aliyuncs|qwen|deepseek|gpt|gpt54mini|bailian|DASHSCOPE_API_KEY" .
```

If any private API key has ever been placed in a local file, reset that key from the provider dashboard before publishing the repository.

## 10. Notes

This repository is intended for research and code release purposes. The framework is not a standalone clinical decision system and should not be used for direct clinical decision-making without institutional validation, expert review, and appropriate regulatory approval.

## 11. Citation

If you use this code, please cite the corresponding CerviRAG paper after publication.
