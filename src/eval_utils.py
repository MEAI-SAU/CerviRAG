# -*- coding: utf-8 -*-
"""
eval_utils.py

Evaluation and artifact-saving utilities for CerviRAG.

This module is responsible for:
1. Saving `eval_report.txt`;
2. Saving `eval_meta.json`;
3. Saving `oof_probs.npy`;
4. Saving `oof_y.npy`;
5. Computing common classification metrics in a unified format;
6. Ensuring that evaluation reports are written with real newline characters.

This file only handles evaluation and local output.
It does not perform model training, data loading, retrieval, or LLM inference.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# =========================================================
# Basic helpers
# =========================================================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(obj: Dict[str, Any], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_numpy(arr: np.ndarray, path: str):
    np.save(path, arr)


# =========================================================
# Metric computation
# =========================================================
def compute_main_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute the main classification metrics.

    Parameters
    ----------
    y_true:
        Ground-truth labels with shape [N].
    probs:
        Predicted class probabilities with shape [N, C].

    Returns
    -------
    Dict[str, Any]
        A dictionary containing main metrics, the classification report, and the confusion matrix.
    """
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=np.float64)

    if probs.ndim != 2:
        raise ValueError(f"probs must be 2D array [N, C], got shape={probs.shape}")
    if y_true.ndim != 1:
        raise ValueError(f"y_true must be 1D array [N], got shape={y_true.shape}")
    if len(y_true) != probs.shape[0]:
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true)} vs probs.shape[0]={probs.shape[0]}"
        )

    y_pred = probs.argmax(axis=1)

    report_text = classification_report(
        y_true,
        y_pred,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        "n_samples": int(len(y_true)),
        "n_classes": int(probs.shape[1]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "classification_report_text": report_text,
        "confusion_matrix": cm.tolist(),
    }

    # AUROC
    try:
        metrics["auroc_macro_ovr"] = float(
            roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
        )
    except Exception:
        metrics["auroc_macro_ovr"] = None

    # AUPRC
    try:
        ap_list = []
        for c in range(probs.shape[1]):
            y_bin = (y_true == c).astype(int)
            ap = average_precision_score(y_bin, probs[:, c])
            ap_list.append(float(ap))
        metrics["auprc_macro_ovr"] = float(np.mean(ap_list)) if len(ap_list) > 0 else None
        metrics["auprc_each_class"] = ap_list
    except Exception:
        metrics["auprc_macro_ovr"] = None
        metrics["auprc_each_class"] = None

    return metrics


# =========================================================
# Report writing
# =========================================================
def write_eval_report(
    out_dir: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    filename: str = "eval_report.txt",
) -> Dict[str, Any]:
    """
    Write a plain-text evaluation report.

    Notes
    -----
    The report uses real newline characters rather than literal '\\n' strings.
    """
    ensure_dir(out_dir)
    metrics = compute_main_metrics(y_true, probs)

    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write("[RAW Classification Report]\n\n")
        f.write(metrics["classification_report_text"])
        f.write("\n\n")

        f.write("[Main Metrics]\n")
        f.write(f"Accuracy={metrics['accuracy']:.6f}\n")
        f.write(f"Macro-Precision={metrics['macro_precision']:.6f}\n")
        f.write(f"Macro-Recall={metrics['macro_recall']:.6f}\n")
        f.write(f"Macro-F1={metrics['macro_f1']:.6f}\n")
        f.write(f"Weighted-F1={metrics['weighted_f1']:.6f}\n")
        f.write(f"Balanced-Accuracy={metrics['balanced_accuracy']:.6f}\n")

        if metrics["auroc_macro_ovr"] is None:
            f.write("AUROC(macro,OVR)=None\n")
        else:
            f.write(f"AUROC(macro,OVR)={metrics['auroc_macro_ovr']:.6f}\n")

        if metrics["auprc_macro_ovr"] is None:
            f.write("AUPRC(macro,OVR)=None\n")
        else:
            f.write(f"AUPRC(macro,OVR)={metrics['auprc_macro_ovr']:.6f}\n")

        f.write("\n[Confusion Matrix]\n")
        f.write(np.array2string(np.asarray(metrics["confusion_matrix"])))
        f.write("\n")

    return metrics


# =========================================================
# Meta writing
# =========================================================
def write_eval_meta(
    out_dir: str,
    metrics: Dict[str, Any],
    extra_meta: Optional[Dict[str, Any]] = None,
    filename: str = "eval_meta.json",
):
    """
    Save structured evaluation metadata as a JSON file.
    """
    ensure_dir(out_dir)

    out = {
        "n_samples": metrics["n_samples"],
        "n_classes": metrics["n_classes"],
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "auroc_macro_ovr": metrics["auroc_macro_ovr"],
        "auprc_macro_ovr": metrics["auprc_macro_ovr"],
        "auprc_each_class": metrics["auprc_each_class"],
        "confusion_matrix": metrics["confusion_matrix"],
    }

    if extra_meta is not None:
        out["extra_meta"] = extra_meta

    save_json(out, os.path.join(out_dir, filename))


# =========================================================
# Unified export API
# =========================================================
def save_all_eval_artifacts(
    out_dir: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    extra_meta: Optional[Dict[str, Any]] = None,
    save_probs_name: str = "oof_probs.npy",
    save_y_name: str = "oof_y.npy",
    report_name: str = "eval_report.txt",
    meta_name: str = "eval_meta.json",
) -> Dict[str, Any]:
    """
    Save all local evaluation artifacts in one call.

    Files written by default:
    - `oof_probs.npy`;
    - `oof_y.npy`;
    - `eval_report.txt`;
    - `eval_meta.json`.

    These generated files are experiment outputs and should not be committed to GitHub.
    """
    ensure_dir(out_dir)

    y_true = np.asarray(y_true).astype(np.int64)
    probs = np.asarray(probs, dtype=np.float32)

    save_numpy(probs, os.path.join(out_dir, save_probs_name))
    save_numpy(y_true, os.path.join(out_dir, save_y_name))

    metrics = write_eval_report(
        out_dir=out_dir,
        y_true=y_true,
        probs=probs,
        filename=report_name,
    )

    write_eval_meta(
        out_dir=out_dir,
        metrics=metrics,
        extra_meta=extra_meta,
        filename=meta_name,
    )

    return metrics
