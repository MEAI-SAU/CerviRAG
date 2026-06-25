# -*- coding: utf-8 -*-
"""
config_utils.py

Configuration utilities for CerviRAG.

This module:
1. Reads a YAML configuration file;
2. Merges user settings with safe default values;
3. Validates key training, retrieval, regularization, and LLM-layer parameters;
4. Uses generic LLM placeholders only, without any private API key, endpoint, or model name.

This file only handles configuration loading and validation.
It does not perform training, data preprocessing, retrieval, evaluation, or LLM inference.
"""

from __future__ import annotations

import copy
import os
from typing import Any, Dict

import yaml


# =========================================================
# Default config
# =========================================================
DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 42,

    "data": {
        "rag_case_table": "data/rag_case_table.csv",
        "rag_feature_meta": "data/rag_feature_meta.csv",
    },

    "train": {
        "folds": 5,
        "batch_size": 64,
        "max_epochs": 80,
        "patience": 15,
        "progress_interval": 5,
    },

    "model": {
        "hid": 128,
        "emb": 64,
        "dropout": 0.20,
    },

    "optim": {
        "lr": 0.001,
        "weight_decay": 0.0001,
    },

    # CerviRAG module switches.
    # Use these public field names in GitHub configs.
    "switches": {
        "enable_phase": True,
        "enable_counter": True,
        "enable_iterative": True,
    },

    # Stage-Aware Support Retrieval
    "phase_retrieval": {
        "w_start": 0.15,
        "w_early": 0.08,
        "w_mid": 0.08,
        "w_late": 0.12,
        "w_end": 0.17,
        "w_derived": 0.20,

        "w_baseline": 0.12,
        "w_blood": 0.16,
        "w_scc": 0.14,
        "w_tumor": 0.14,

        "w_fused": 0.40,
        "k_support": 5,
    },

    # Counter-Evidence Retrieval
    "counter_retrieval": {
        "k_counter": 6,
        "w_support": 0.55,
        "w_counter": 0.45,
    },

    # Iterative Role-Completion Retrieval
    "iterative_retrieval": {
        "max_rounds": 2,
        "min_evidence_per_role": 3,
        "enable_role_completion": True,
    },

    "output": {
        "save_fold_models": True,
        "save_oof_probs": True,
        "save_eval_report": True,
    },

    "regularization": {
        "aux_base_loss_weight": 0.2,
        "consistency_loss_weight": 0.05,
        "consistency_temperature": 1.5,
        "sparsity_phase_weight": 0.02,
        "sparsity_counter_weight": 0.02,
        "sparsity_iterative_weight": 0.005,
        "aux_base_final_scale": 0.7,
        "consistency_final_scale": 0.3,
        "sparsity_phase_final_scale": 0.7,
        "sparsity_counter_final_scale": 0.2,
        "sparsity_iterative_final_scale": 0.8,
    },

    "stage_training": {
        "stage3_ratio_a": 0.30,
        "stage3_ratio_b": 0.25,
        "stage2_ratio_a": 0.45,
    },

    "hard_sample_counter": {
        "counter_hard_threshold": 0.35,
        "counter_hard_sharpness": 12.0,
        "counter_hard_bonus": 0.5,
    },

    # Generic LLM decision layer settings.
    # Do not put real API keys, private endpoints, or concrete model names here.
    "llm_head": {
        "enabled": True,
        "provider": "openai_compatible",
        "api_mode": "chat_completions",
        "model": "your_llm_model_name",
        "api_key": "",
        "api_key_env": "LLM_API_KEY",
        "base_url": "https://your-llm-endpoint.example.com/v1",

        "timeout_seconds": 180,
        "temperature": 0.0,
        "llm_max_retries": 2,
        "llm_retry_sleep": 3.0,
        "max_output_tokens": 180,

        "call_mode": "full",
        "uncertainty_threshold": 0.0,
        "max_samples_per_fold": -1,

        "max_support_examples": 2,
        "max_counter_examples": 1,
        "max_iterative_roles": 1,
        "max_features_per_section": 30,

        "strict_mode": False,
        "include_base_probs": False,
        "include_rag_vectors": False,
        "save_raw_outputs": False,

        "class_names": [
            "7Gyx4f",
            "6Gyx5f",
            "7Gyx5f",
        ],
    },
}


# =========================================================
# Helpers
# =========================================================
def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge two dictionaries.

    Values in `override` overwrite values in `base`.
    Missing keys are filled from `base`.
    """
    result = copy.deepcopy(base)

    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_update(result[k], v)
        else:
            result[k] = v

    return result


def _normalize_switch_names(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert old switch names to public switch names when needed.

    Old names:
        use_phase_rag
        use_counter_rag
        use_iterative_rag

    Public names:
        enable_phase
        enable_counter
        enable_iterative

    If both old and public names exist, the public names take priority.
    """
    cfg = copy.deepcopy(cfg)
    sw = cfg.get("switches", {})
    if not isinstance(sw, dict):
        return cfg

    mapping = {
        "use_phase_rag": "enable_phase",
        "use_counter_rag": "enable_counter",
        "use_iterative_rag": "enable_iterative",
    }

    for old_key, new_key in mapping.items():
        if new_key not in sw and old_key in sw:
            sw[new_key] = sw[old_key]

    cfg["switches"] = sw
    return cfg


def _ensure_file_exists(path: str, name: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} not found: {path}")


def _ensure_positive_int(x: Any, name: str) -> None:
    if not isinstance(x, int) or x <= 0:
        raise ValueError(f"{name} must be a positive int, got: {x}")


def _ensure_int(x: Any, name: str) -> None:
    if not isinstance(x, int):
        raise ValueError(f"{name} must be an int, got: {x}")


def _ensure_float_between_0_1(x: Any, name: str) -> None:
    if not isinstance(x, (int, float)) or float(x) < 0 or float(x) > 1:
        raise ValueError(f"{name} must be in [0, 1], got: {x}")


def _ensure_nonnegative_float(x: Any, name: str) -> None:
    if not isinstance(x, (int, float)) or float(x) < 0:
        raise ValueError(f"{name} must be >= 0, got: {x}")


def _ensure_positive_float(x: Any, name: str) -> None:
    if not isinstance(x, (int, float)) or float(x) <= 0:
        raise ValueError(f"{name} must be > 0, got: {x}")


def _ensure_bool(x: Any, name: str) -> None:
    if not isinstance(x, bool):
        raise ValueError(f"{name} must be bool, got: {x}")


def _ensure_required_keys(section: Dict[str, Any], keys: list[str], prefix: str) -> None:
    missing = [k for k in keys if k not in section]
    if missing:
        raise KeyError(f"Missing required config keys under {prefix}: {missing}")


# =========================================================
# Validation
# =========================================================
def validate_config(cfg: Dict[str, Any], check_data_files: bool = True) -> None:
    """
    Validate the merged configuration.

    Parameters
    ----------
    cfg:
        Merged configuration dictionary.
    check_data_files:
        Whether to check that data.rag_case_table and data.rag_feature_meta exist.
        Keep this True for normal training runs. Set False only for documentation tests.
    """
    required_top = [
        "data",
        "train",
        "model",
        "optim",
        "switches",
        "phase_retrieval",
        "counter_retrieval",
        "iterative_retrieval",
        "output",
        "regularization",
        "stage_training",
        "hard_sample_counter",
        "llm_head",
    ]
    missing_top = [k for k in required_top if k not in cfg]
    if missing_top:
        raise KeyError(f"Missing required config sections: {missing_top}")

    # -------------------------
    # data
    # -------------------------
    data_cfg = cfg["data"]
    _ensure_required_keys(data_cfg, ["rag_case_table", "rag_feature_meta"], "data")

    if check_data_files:
        _ensure_file_exists(data_cfg["rag_case_table"], "rag_case_table")
        _ensure_file_exists(data_cfg["rag_feature_meta"], "rag_feature_meta")

    # -------------------------
    # train
    # -------------------------
    train_cfg = cfg["train"]
    _ensure_required_keys(
        train_cfg,
        ["folds", "batch_size", "max_epochs", "patience", "progress_interval"],
        "train",
    )
    _ensure_positive_int(train_cfg["folds"], "train.folds")
    _ensure_positive_int(train_cfg["batch_size"], "train.batch_size")
    _ensure_positive_int(train_cfg["max_epochs"], "train.max_epochs")
    _ensure_positive_int(train_cfg["patience"], "train.patience")
    _ensure_positive_int(train_cfg["progress_interval"], "train.progress_interval")

    # -------------------------
    # model
    # -------------------------
    model_cfg = cfg["model"]
    _ensure_required_keys(model_cfg, ["hid", "emb", "dropout"], "model")
    _ensure_positive_int(model_cfg["hid"], "model.hid")
    _ensure_positive_int(model_cfg["emb"], "model.emb")
    _ensure_float_between_0_1(model_cfg["dropout"], "model.dropout")

    # -------------------------
    # optim
    # -------------------------
    optim_cfg = cfg["optim"]
    _ensure_required_keys(optim_cfg, ["lr", "weight_decay"], "optim")
    _ensure_positive_float(optim_cfg["lr"], "optim.lr")
    _ensure_nonnegative_float(optim_cfg["weight_decay"], "optim.weight_decay")

    # -------------------------
    # switches
    # -------------------------
    sw = cfg["switches"]
    _ensure_required_keys(sw, ["enable_phase", "enable_counter", "enable_iterative"], "switches")

    for k in ["enable_phase", "enable_counter", "enable_iterative"]:
        _ensure_bool(sw[k], f"switches.{k}")

    # Counter and iterative retrieval depend on the phase-aware retrieval branch.
    if sw["enable_counter"] and not sw["enable_phase"]:
        raise ValueError("switches.enable_counter=True requires switches.enable_phase=True")

    if sw["enable_iterative"] and not sw["enable_phase"]:
        raise ValueError("switches.enable_iterative=True requires switches.enable_phase=True")

    # -------------------------
    # phase_retrieval
    # -------------------------
    ph = cfg["phase_retrieval"]
    phase_float_keys = [
        "w_start",
        "w_early",
        "w_mid",
        "w_late",
        "w_end",
        "w_derived",
        "w_baseline",
        "w_blood",
        "w_scc",
        "w_tumor",
        "w_fused",
    ]
    _ensure_required_keys(ph, phase_float_keys + ["k_support"], "phase_retrieval")

    for k in phase_float_keys:
        _ensure_nonnegative_float(ph[k], f"phase_retrieval.{k}")
    _ensure_positive_int(ph["k_support"], "phase_retrieval.k_support")

    # -------------------------
    # counter_retrieval
    # -------------------------
    ct = cfg["counter_retrieval"]
    _ensure_required_keys(ct, ["k_counter", "w_support", "w_counter"], "counter_retrieval")
    _ensure_positive_int(ct["k_counter"], "counter_retrieval.k_counter")
    _ensure_nonnegative_float(ct["w_support"], "counter_retrieval.w_support")
    _ensure_nonnegative_float(ct["w_counter"], "counter_retrieval.w_counter")

    # -------------------------
    # iterative_retrieval
    # -------------------------
    it = cfg["iterative_retrieval"]
    _ensure_required_keys(
        it,
        ["max_rounds", "min_evidence_per_role", "enable_role_completion"],
        "iterative_retrieval",
    )
    _ensure_positive_int(it["max_rounds"], "iterative_retrieval.max_rounds")
    _ensure_positive_int(it["min_evidence_per_role"], "iterative_retrieval.min_evidence_per_role")
    _ensure_bool(it["enable_role_completion"], "iterative_retrieval.enable_role_completion")

    # -------------------------
    # output
    # -------------------------
    out = cfg["output"]
    _ensure_required_keys(out, ["save_fold_models", "save_oof_probs", "save_eval_report"], "output")
    for k in ["save_fold_models", "save_oof_probs", "save_eval_report"]:
        _ensure_bool(out[k], f"output.{k}")

    # -------------------------
    # regularization
    # -------------------------
    reg = cfg["regularization"]
    reg_keys = [
        "aux_base_loss_weight",
        "consistency_loss_weight",
        "consistency_temperature",
        "sparsity_phase_weight",
        "sparsity_counter_weight",
        "sparsity_iterative_weight",
        "aux_base_final_scale",
        "consistency_final_scale",
        "sparsity_phase_final_scale",
        "sparsity_counter_final_scale",
        "sparsity_iterative_final_scale",
    ]
    _ensure_required_keys(reg, reg_keys, "regularization")
    for k in reg_keys:
        if k == "consistency_temperature":
            _ensure_positive_float(reg[k], f"regularization.{k}")
        else:
            _ensure_nonnegative_float(reg[k], f"regularization.{k}")

    # -------------------------
    # stage_training
    # -------------------------
    stage = cfg["stage_training"]
    _ensure_required_keys(stage, ["stage3_ratio_a", "stage3_ratio_b", "stage2_ratio_a"], "stage_training")
    for k in ["stage3_ratio_a", "stage3_ratio_b", "stage2_ratio_a"]:
        _ensure_float_between_0_1(stage[k], f"stage_training.{k}")
    if float(stage["stage3_ratio_a"]) + float(stage["stage3_ratio_b"]) >= 1.0:
        raise ValueError("stage_training.stage3_ratio_a + stage_training.stage3_ratio_b must be < 1.0")

    # -------------------------
    # hard_sample_counter
    # -------------------------
    hard = cfg["hard_sample_counter"]
    _ensure_required_keys(
        hard,
        ["counter_hard_threshold", "counter_hard_sharpness", "counter_hard_bonus"],
        "hard_sample_counter",
    )
    _ensure_float_between_0_1(hard["counter_hard_threshold"], "hard_sample_counter.counter_hard_threshold")
    _ensure_positive_float(hard["counter_hard_sharpness"], "hard_sample_counter.counter_hard_sharpness")
    _ensure_nonnegative_float(hard["counter_hard_bonus"], "hard_sample_counter.counter_hard_bonus")

    # -------------------------
    # llm_head
    # -------------------------
    llm = cfg["llm_head"]
    llm_required = [
        "enabled",
        "provider",
        "api_mode",
        "model",
        "api_key",
        "api_key_env",
        "base_url",
        "timeout_seconds",
        "temperature",
        "llm_max_retries",
        "llm_retry_sleep",
        "max_output_tokens",
        "call_mode",
        "uncertainty_threshold",
        "max_samples_per_fold",
        "max_support_examples",
        "max_counter_examples",
        "max_iterative_roles",
        "max_features_per_section",
        "strict_mode",
        "include_base_probs",
        "include_rag_vectors",
        "save_raw_outputs",
        "class_names",
    ]
    _ensure_required_keys(llm, llm_required, "llm_head")

    _ensure_bool(llm["enabled"], "llm_head.enabled")
    _ensure_bool(llm["strict_mode"], "llm_head.strict_mode")
    _ensure_bool(llm["include_base_probs"], "llm_head.include_base_probs")
    _ensure_bool(llm["include_rag_vectors"], "llm_head.include_rag_vectors")
    _ensure_bool(llm["save_raw_outputs"], "llm_head.save_raw_outputs")

    if str(llm["api_mode"]) not in {"chat_completions", "responses"}:
        raise ValueError("llm_head.api_mode must be either 'chat_completions' or 'responses'")

    if str(llm["call_mode"]) not in {"full", "topk_uncertain", "disabled"}:
        raise ValueError("llm_head.call_mode must be one of: full, topk_uncertain, disabled")

    _ensure_positive_int(llm["timeout_seconds"], "llm_head.timeout_seconds")
    _ensure_nonnegative_float(llm["temperature"], "llm_head.temperature")
    _ensure_positive_int(llm["llm_max_retries"], "llm_head.llm_max_retries")
    _ensure_nonnegative_float(llm["llm_retry_sleep"], "llm_head.llm_retry_sleep")
    _ensure_positive_int(llm["max_output_tokens"], "llm_head.max_output_tokens")
    _ensure_float_between_0_1(llm["uncertainty_threshold"], "llm_head.uncertainty_threshold")
    _ensure_int(llm["max_samples_per_fold"], "llm_head.max_samples_per_fold")
    if int(llm["max_samples_per_fold"]) < -1:
        raise ValueError("llm_head.max_samples_per_fold must be -1 or a non-negative integer")

    for key in [
        "max_support_examples",
        "max_counter_examples",
        "max_iterative_roles",
        "max_features_per_section",
    ]:
        _ensure_positive_int(llm[key], f"llm_head.{key}")

    if not isinstance(llm["class_names"], list):
        raise ValueError("llm_head.class_names must be a list")


# =========================================================
# Main API
# =========================================================
def load_config(config_path: str, check_data_files: bool = True) -> Dict[str, Any]:
    """
    Read a YAML config file, fill missing fields with defaults, and validate it.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}

    if not isinstance(user_cfg, dict):
        raise ValueError(f"Config file must contain a YAML mapping, got: {type(user_cfg)}")

    user_cfg = _normalize_switch_names(user_cfg)
    cfg = _deep_update(DEFAULT_CONFIG, user_cfg)
    cfg = _normalize_switch_names(cfg)

    validate_config(cfg, check_data_files=check_data_files)
    return cfg
