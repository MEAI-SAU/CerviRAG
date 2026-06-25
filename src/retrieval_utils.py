# -*- coding: utf-8 -*-
"""
retrieval_utils.py

Retrieval utilities for CerviRAG.

This module is responsible for:
1. Cosine similarity computation;
2. Phase-aware similarity construction;
3. Support-evidence retrieval;
4. Counter-evidence retrieval;
5. General retrieval utilities for iterative role-completion refinement.

This file only handles the retrieval layer.
It does not perform model training, data loading, evaluation, or LLM inference.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import numpy as np


# =========================================================
# Basic similarity
# =========================================================
def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, eps)


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Compute the pairwise cosine similarity matrix.

    Parameters
    ----------
    A:
        Query matrix with shape [Nq, D].
    B:
        Bank matrix with shape [Nb, D].

    Returns
    -------
    np.ndarray
        Cosine similarity matrix with shape [Nq, Nb].
    """
    A = l2_normalize(A)
    B = l2_normalize(B)
    return (A @ B.T).astype(np.float32)


def safe_cosine_by_indices(
    q_mat: np.ndarray,
    b_mat: np.ndarray,
    idxs: List[int],
) -> np.ndarray:
    """
    Compute cosine similarity in a selected feature subspace.

    If `idxs` is empty, return an all-zero similarity matrix.
    """
    if len(idxs) == 0:
        return np.zeros((q_mat.shape[0], b_mat.shape[0]), dtype=np.float32)
    return cosine_sim_matrix(q_mat[:, idxs], b_mat[:, idxs])


# =========================================================
# Phase-aware similarity
# =========================================================
def build_phase_aware_similarity(
    q_mat: np.ndarray,
    b_mat: np.ndarray,
    role_groups: Dict[str, List[int]],
    stage_groups: Dict[str, List[int]],
    stage_weights: Dict[str, float],
    role_weights: Dict[str, float],
    fused_weight: float = 0.40,
) -> np.ndarray:
    """
    Build the stage-aware and role-aware similarity matrix.

    The final similarity is computed as a weighted combination of:
    - global fused similarity;
    - treatment-stage-aware similarity;
    - clinical-role-aware similarity.
    """
    sim_total = np.zeros((q_mat.shape[0], b_mat.shape[0]), dtype=np.float32)

    # Global fused similarity.
    if fused_weight != 0:
        sim_total += float(fused_weight) * cosine_sim_matrix(q_mat, b_mat)

    # Stage-aware similarity.
    for stage, w in stage_weights.items():
        idxs = stage_groups.get(stage, [])
        if len(idxs) > 0 and w != 0:
            sim_total += float(w) * safe_cosine_by_indices(q_mat, b_mat, idxs)

    # Role-aware similarity.
    for role, w in role_weights.items():
        idxs = role_groups.get(role, [])
        if len(idxs) > 0 and w != 0:
            sim_total += float(w) * safe_cosine_by_indices(q_mat, b_mat, idxs)

    return sim_total.astype(np.float32)


# =========================================================
# Utility
# =========================================================
def one_hot_distribution(labels: np.ndarray, n_classes: int) -> np.ndarray:
    if len(labels) == 0:
        return np.ones(n_classes, dtype=np.float32) / float(n_classes)

    cnt = np.bincount(labels.astype(int), minlength=n_classes).astype(np.float32)
    sm = cnt.sum()
    if sm <= 0:
        return np.ones(n_classes, dtype=np.float32) / float(n_classes)
    return cnt / sm


def _weighted_prototype(
    bank_emb: np.ndarray,
    sim_scores: np.ndarray,
    top_idx: np.ndarray,
) -> np.ndarray:
    """
    Build a softmax-weighted prototype from the top-k retrieved cases.
    """
    if len(top_idx) == 0:
        return bank_emb.mean(axis=0).astype(np.float32)

    s = sim_scores[top_idx]
    w = np.exp(s - np.max(s))
    w = w / np.maximum(w.sum(), 1e-12)
    proto = np.sum(bank_emb[top_idx] * w[:, None], axis=0)
    return proto.astype(np.float32)


# =========================================================
# Support retrieval
# =========================================================
def retrieve_support_evidence(
    q_mat: np.ndarray,
    bank_mat: np.ndarray,
    bank_emb: np.ndarray,
    bank_y: np.ndarray,
    q_pred_hint: np.ndarray,
    n_classes: int,
    role_groups: Dict[str, List[int]],
    stage_groups: Dict[str, List[int]],
    stage_weights: Dict[str, float],
    role_weights: Dict[str, float],
    k_support: int = 5,
    fused_weight: float = 0.40,
) -> Tuple[np.ndarray, np.ndarray, List[List[int]], np.ndarray]:
    """
    Retrieve support evidence for each query case.

    Returns
    -------
    rsup:
        Support prototype matrix with shape [Nq, E].
    psup:
        Support-label distribution matrix with shape [Nq, C].
    support_case_indices:
        Retrieved support-case indices for each query.
    sim:
        Similarity matrix with shape [Nq, Nb].
    """
    sim = build_phase_aware_similarity(
        q_mat=q_mat,
        b_mat=bank_mat,
        role_groups=role_groups,
        stage_groups=stage_groups,
        stage_weights=stage_weights,
        role_weights=role_weights,
        fused_weight=fused_weight,
    )

    q_cls = q_pred_hint.argmax(axis=1).astype(int)

    Nq = sim.shape[0]
    emb_dim = bank_emb.shape[1]
    rsup = np.zeros((Nq, emb_dim), dtype=np.float32)
    psup = np.zeros((Nq, n_classes), dtype=np.float32)
    support_case_indices: List[List[int]] = []

    for i in range(Nq):
        s = sim[i]
        pred_c = q_cls[i]
        same_idx = np.where(bank_y == pred_c)[0]

        if len(same_idx) == 0:
            top = np.argsort(-s)[:k_support]
        else:
            same_sorted = same_idx[np.argsort(-s[same_idx])]
            top = same_sorted[: min(k_support, len(same_sorted))]

        rsup[i] = _weighted_prototype(bank_emb, s, top)
        psup[i] = one_hot_distribution(bank_y[top], n_classes)
        support_case_indices.append(top.tolist())

    return rsup, psup, support_case_indices, sim


# =========================================================
# Counter retrieval
# =========================================================
def retrieve_counter_evidence(
    q_mat: np.ndarray,
    bank_mat: np.ndarray,
    bank_emb: np.ndarray,
    bank_y: np.ndarray,
    q_pred_hint: np.ndarray,
    n_classes: int,
    role_groups: Dict[str, List[int]],
    stage_groups: Dict[str, List[int]],
    stage_weights: Dict[str, float],
    role_weights: Dict[str, float],
    k_counter: int = 5,
    fused_weight: float = 0.40,
) -> Tuple[np.ndarray, np.ndarray, List[List[int]], np.ndarray]:
    """
    Retrieve counter-evidence for each query case.

    Counter-evidence is defined as clinically similar evidence whose labels are
    different from the current predicted class. This branch is used to provide
    discriminative evidence between competing dose-fractionation regimens.

    Returns
    -------
    rcounter:
        Counter-evidence prototype matrix with shape [Nq, E].
    pcounter:
        Counter-evidence label distribution matrix with shape [Nq, C].
    counter_case_indices:
        Retrieved counter-evidence case indices for each query.
    sim:
        Similarity matrix with shape [Nq, Nb].
    """
    sim = build_phase_aware_similarity(
        q_mat=q_mat,
        b_mat=bank_mat,
        role_groups=role_groups,
        stage_groups=stage_groups,
        stage_weights=stage_weights,
        role_weights=role_weights,
        fused_weight=fused_weight,
    )

    q_cls = q_pred_hint.argmax(axis=1).astype(int)

    Nq = sim.shape[0]
    emb_dim = bank_emb.shape[1]
    rcounter = np.zeros((Nq, emb_dim), dtype=np.float32)
    pcounter = np.zeros((Nq, n_classes), dtype=np.float32)
    counter_case_indices: List[List[int]] = []

    for i in range(Nq):
        s = sim[i]
        pred_c = q_cls[i]
        diff_idx = np.where(bank_y != pred_c)[0]

        if len(diff_idx) == 0:
            top = np.argsort(-s)[:k_counter]
        else:
            diff_sorted = diff_idx[np.argsort(-s[diff_idx])]
            top = diff_sorted[: min(k_counter, len(diff_sorted))]

        rcounter[i] = _weighted_prototype(bank_emb, s, top)
        pcounter[i] = one_hot_distribution(bank_y[top], n_classes)
        counter_case_indices.append(top.tolist())

    return rcounter, pcounter, counter_case_indices, sim


# =========================================================
# Iterative refinement helpers
# =========================================================
def summarize_role_coverage(
    retrieved_case_indices: List[int],
    bank_mat: np.ndarray,
    q_vec: np.ndarray,
    role_groups: Dict[str, List[int]],
) -> Dict[str, float]:
    """
    Summarize how well the current retrieved cases cover each clinical role.

    The current implementation uses the mean query-to-retrieved-case similarity
    in each role-specific feature subspace as a simple coverage proxy.
    """
    out = {}
    if len(retrieved_case_indices) == 0:
        for role in role_groups.keys():
            out[role] = 0.0
        return out

    bank_sub = bank_mat[retrieved_case_indices]

    for role, idxs in role_groups.items():
        if len(idxs) == 0:
            out[role] = 0.0
            continue

        q_role = q_vec[None, idxs]
        b_role = bank_sub[:, idxs]
        sim = cosine_sim_matrix(q_role, b_role)[0]
        out[role] = float(np.mean(sim)) if len(sim) > 0 else 0.0

    return out


def find_weakest_role(
    role_coverage: Dict[str, float],
    exclude_roles: Optional[List[str]] = None,
) -> Optional[str]:
    """
    Find the weakest clinical role under the current evidence coverage.
    """
    exclude_roles = exclude_roles or []
    cand = {k: v for k, v in role_coverage.items() if k not in exclude_roles and k not in ("id", "label")}
    if len(cand) == 0:
        return None
    return min(cand.items(), key=lambda x: x[1])[0]


def retrieve_by_specific_role(
    q_mat: np.ndarray,
    bank_mat: np.ndarray,
    bank_emb: np.ndarray,
    bank_y: np.ndarray,
    role_groups: Dict[str, List[int]],
    target_role: str,
    k_top: int = 5,
) -> Tuple[np.ndarray, List[List[int]], np.ndarray]:
    """
    Retrieve additional evidence from a specific clinical-role subspace.

    This helper can be used when the current evidence set has insufficient
    coverage for a particular clinical role.
    """
    idxs = role_groups.get(target_role, [])
    sim = safe_cosine_by_indices(q_mat, bank_mat, idxs)

    Nq = sim.shape[0]
    emb_dim = bank_emb.shape[1]
    rrole = np.zeros((Nq, emb_dim), dtype=np.float32)
    retrieved_case_indices: List[List[int]] = []

    for i in range(Nq):
        s = sim[i]
        top = np.argsort(-s)[:k_top]
        rrole[i] = _weighted_prototype(bank_emb, s, top)
        retrieved_case_indices.append(top.tolist())

    return rrole, retrieved_case_indices, sim
