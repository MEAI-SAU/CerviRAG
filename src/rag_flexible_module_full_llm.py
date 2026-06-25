# -*- coding: utf-8 -*-
"""
rag_flexible_module_full_llm.py

Core CerviRAG module with a full LLM decision layer.

This module implements:
1. configuration-driven CerviRAG training;
2. stage-aware support retrieval;
3. counter-evidence retrieval;
4. iterative role-completion retrieval;
5. optional LLM-based final decision refinement.

The public version does not include patient data, experiment outputs,
private API keys, private endpoints, or specific model-provider settings.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import json
import os
import time
import http.client
import urllib.error
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from src.data_utils import FoldDataBundle
from src.retrieval_utils import (
    retrieve_support_evidence,
    retrieve_counter_evidence,
    summarize_role_coverage,
    find_weakest_role,
    cosine_sim_matrix,
)


# =========================================================
# Switch parsing
# =========================================================
def parse_module_switches(cfg: Dict[str, Any]) -> Dict[str, bool]:
    sw = cfg["switches"]
    return {
        "enable_phase": bool(sw["enable_phase"]),
        "enable_counter": bool(sw["enable_counter"]),
        "enable_iterative": bool(sw["enable_iterative"]),
    }


def make_ablation_tag_from_switches(switches: Dict[str, bool]) -> str:
    names = []
    if switches["enable_phase"]:
        names.append("phase")
    if switches["enable_counter"]:
        names.append("counter")
    if switches["enable_iterative"]:
        names.append("iterative")
    if len(names) == 0:
        return "no_rag"
    return "_".join(names)


# =========================================================
# Config parsing
# =========================================================
def parse_flexible_settings(cfg: Dict[str, Any]) -> Dict[str, Any]:
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    optim_cfg = cfg["optim"]
    phase_cfg = cfg["phase_retrieval"]
    counter_cfg = cfg["counter_retrieval"]
    iterative_cfg = cfg["iterative_retrieval"]
    reg_cfg = cfg["regularization"]
    stage_cfg = cfg["stage_training"]
    hard_cfg = cfg["hard_sample_counter"]

    out = {
        # train / model / optim
        "hid": int(model_cfg["hid"]),
        "emb": int(model_cfg["emb"]),
        "dropout": float(model_cfg["dropout"]),
        "batch_size": int(train_cfg["batch_size"]),
        "max_epochs": int(train_cfg["max_epochs"]),
        "patience": int(train_cfg["patience"]),
        "lr": float(optim_cfg["lr"]),
        "weight_decay": float(optim_cfg["weight_decay"]),

        # phase retrieval
        "k_support": int(phase_cfg["k_support"]),
        "fused_weight": float(phase_cfg["w_fused"]),
        "stage_weights": {
            "start": float(phase_cfg["w_start"]),
            "early": float(phase_cfg["w_early"]),
            "mid": float(phase_cfg["w_mid"]),
            "late": float(phase_cfg["w_late"]),
            "end": float(phase_cfg["w_end"]),
            "derived": float(phase_cfg["w_derived"]),
        },
        "role_weights": {
            "baseline": float(phase_cfg["w_baseline"]),
            "blood": float(phase_cfg["w_blood"]),
            "scc": float(phase_cfg["w_scc"]),
            "tumor": float(phase_cfg["w_tumor"]),
        },

        # counter retrieval
        "k_counter": int(counter_cfg["k_counter"]),

        # iterative retrieval
        "max_rounds": int(iterative_cfg["max_rounds"]),
        "min_evidence_per_role": int(iterative_cfg["min_evidence_per_role"]),
        "enable_role_completion": bool(iterative_cfg["enable_role_completion"]),

        # regularization
        "aux_base_loss_weight": float(reg_cfg["aux_base_loss_weight"]),
        "consistency_loss_weight": float(reg_cfg["consistency_loss_weight"]),
        "consistency_temperature": float(reg_cfg["consistency_temperature"]),
        "sparsity_phase_weight": float(reg_cfg["sparsity_phase_weight"]),
        "sparsity_counter_weight": float(reg_cfg["sparsity_counter_weight"]),
        "sparsity_iterative_weight": float(reg_cfg["sparsity_iterative_weight"]),
        "aux_base_final_scale": float(reg_cfg["aux_base_final_scale"]),
        "consistency_final_scale": float(reg_cfg["consistency_final_scale"]),
        "sparsity_phase_final_scale": float(reg_cfg["sparsity_phase_final_scale"]),
        "sparsity_counter_final_scale": float(reg_cfg["sparsity_counter_final_scale"]),
        "sparsity_iterative_final_scale": float(reg_cfg["sparsity_iterative_final_scale"]),

        # staged training
        "stage3_ratio_a": float(stage_cfg["stage3_ratio_a"]),
        "stage3_ratio_b": float(stage_cfg["stage3_ratio_b"]),
        "stage2_ratio_a": float(stage_cfg["stage2_ratio_a"]),

        # hard sample counter
        "counter_hard_threshold": float(hard_cfg["counter_hard_threshold"]),
        "counter_hard_sharpness": float(hard_cfg["counter_hard_sharpness"]),
        "counter_hard_bonus": float(hard_cfg["counter_hard_bonus"]),
    }

    llm_cfg = cfg.get("llm_head", {})
    out.update({
        "llm_enabled": bool(llm_cfg.get("enabled", False)),
        "llm_provider": str(llm_cfg.get("provider", "openai_compatible")),
        "llm_api_mode": str(llm_cfg.get("api_mode", "chat_completions")),
        "llm_model": str(llm_cfg.get("model", "your_llm_model_name")),
        "llm_api_key": str(llm_cfg.get("api_key", "")).strip(),
        "llm_api_key_env": str(llm_cfg.get("api_key_env", "LLM_API_KEY")),
        "llm_base_url": str(llm_cfg.get("base_url", "https://your-llm-endpoint.example.com/v1")),
        "llm_timeout_seconds": int(llm_cfg.get("timeout_seconds", 120)),
        "llm_max_retries": int(llm_cfg.get("llm_max_retries", llm_cfg.get("max_retries", 5))),
        "llm_retry_sleep": float(llm_cfg.get("llm_retry_sleep", llm_cfg.get("retry_sleep", 3.0))),
        "progress_interval": int(train_cfg.get("progress_interval", 5)),
        "llm_temperature": float(llm_cfg.get("temperature", 0.0)),
        "llm_max_output_tokens": int(llm_cfg.get("max_output_tokens", 256)),
        "llm_max_support_examples": int(llm_cfg.get("max_support_examples", 3)),
        "llm_max_counter_examples": int(llm_cfg.get("max_counter_examples", 2)),
        "llm_max_iterative_roles": int(llm_cfg.get("max_iterative_roles", 2)),
        "llm_max_features_per_section": int(llm_cfg.get("max_features_per_section", 40)),
        "llm_call_mode": str(llm_cfg.get("call_mode", "full")),
        "llm_uncertainty_threshold": float(llm_cfg.get("uncertainty_threshold", 0.30)),
        "llm_max_samples_per_fold": int(llm_cfg.get("max_samples_per_fold", -1)),
        "llm_strict_mode": bool(llm_cfg.get("strict_mode", False)),
        "llm_include_base_probs": bool(llm_cfg.get("include_base_probs", False)),
        "llm_include_rag_vectors": bool(llm_cfg.get("include_rag_vectors", False)),
        "llm_save_raw_outputs": bool(llm_cfg.get("save_raw_outputs", False)),
        "llm_class_names": list(llm_cfg.get("class_names", [])),
    })
    return out


# =========================================================
# Model
# =========================================================
class FlexibleEncoder(nn.Module):
    def __init__(self, in_dim: int, hid: int, emb: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, emb),
            nn.LayerNorm(emb),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EvidenceProjector(nn.Module):
    def __init__(self, emb: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb * 3, emb * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb * 2, emb),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(emb),
        )

    def forward(self, zq: torch.Tensor, re: torch.Tensor) -> torch.Tensor:
        diff = zq - re
        feat = torch.cat([zq, re, diff], dim=1)
        return self.net(feat)


class FlexibleAggregator(nn.Module):
    def __init__(self, emb: int, n_classes: int, dropout: float, settings: Dict[str, Any]):
        super().__init__()
        self.settings = settings

        self.phase_proj = EvidenceProjector(emb=emb, dropout=dropout)
        self.counter_proj = EvidenceProjector(emb=emb, dropout=dropout)
        self.iter_proj = EvidenceProjector(emb=emb, dropout=dropout)

        self.phase_gate_logit = nn.Parameter(torch.tensor(-2.3))
        self.counter_gate_logit = nn.Parameter(torch.tensor(-2.1))
        self.iter_gate_logit = nn.Parameter(torch.tensor(-1.5))

        self.base_head = nn.Sequential(
            nn.Linear(emb, emb),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb, n_classes),
        )

        self.cls_head = nn.Sequential(
            nn.Linear(emb * 2, emb * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb * 2, emb),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb, n_classes),
        )

    def _global_gate(self, logit: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logit)

    def get_gate_values(self) -> Dict[str, float]:
        return {
            "phase_gate_global": float(torch.sigmoid(self.phase_gate_logit).detach().cpu().item()),
            "counter_gate_global": float(torch.sigmoid(self.counter_gate_logit).detach().cpu().item()),
            "iterative_gate_global": float(torch.sigmoid(self.iter_gate_logit).detach().cpu().item()),
        }

    @staticmethod
    def _safe_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        an = torch.norm(a, p=2, dim=1).clamp_min(eps)
        bn = torch.norm(b, p=2, dim=1).clamp_min(eps)
        dot = torch.sum(a * b, dim=1)
        return dot / (an * bn)

    @staticmethod
    def _has_signal(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return (torch.norm(x, p=2, dim=1, keepdim=True) > eps).float()

    def _phase_reliability(self, zq: torch.Tensor, rsup: torch.Tensor) -> torch.Tensor:
        cos = self._safe_cosine(zq, rsup)
        rel = (cos + 1.0) * 0.5
        rel = rel.unsqueeze(1)
        rel = rel * self._has_signal(rsup)
        return rel

    def _iterative_confidence(self, zq: torch.Tensor, rrefine: torch.Tensor) -> torch.Tensor:
        cos = self._safe_cosine(zq, rrefine)
        conf = (cos + 1.0) * 0.5
        conf = conf.unsqueeze(1)
        conf = conf * self._has_signal(rrefine)
        return conf

    def _counter_uncertainty(self, base_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = torch.softmax(base_logits, dim=1)
        top2 = torch.topk(probs, k=2, dim=1).values
        margin = top2[:, 0] - top2[:, 1]
        uncertainty = 1.0 - margin
        uncertainty = uncertainty.unsqueeze(1)

        thr = float(self.settings["counter_hard_threshold"])
        sharp = float(self.settings["counter_hard_sharpness"])
        hard_factor = torch.sigmoid(sharp * (uncertainty - thr))
        return uncertainty, hard_factor

    def forward(
        self,
        zq: torch.Tensor,
        rsup: torch.Tensor,
        rcounter: torch.Tensor,
        rrefine: torch.Tensor,
        use_phase: bool,
        use_counter: bool,
        use_iterative: bool,
        return_aux: bool = False,
    ):
        base_logits = self.base_head(zq)
        z_fused = zq

        phase_gate_sample = torch.zeros((zq.size(0), 1), device=zq.device, dtype=zq.dtype)
        counter_gate_sample = torch.zeros((zq.size(0), 1), device=zq.device, dtype=zq.dtype)
        iterative_gate_sample = torch.zeros((zq.size(0), 1), device=zq.device, dtype=zq.dtype)

        phase_reliability = torch.zeros((zq.size(0), 1), device=zq.device, dtype=zq.dtype)
        counter_uncertainty = torch.zeros((zq.size(0), 1), device=zq.device, dtype=zq.dtype)
        counter_hard_factor = torch.zeros((zq.size(0), 1), device=zq.device, dtype=zq.dtype)
        iterative_confidence = torch.zeros((zq.size(0), 1), device=zq.device, dtype=zq.dtype)

        if use_phase:
            h_phase = self.phase_proj(zq, rsup)
            g_phase_global = self._global_gate(self.phase_gate_logit)
            phase_reliability = self._phase_reliability(zq, rsup)
            phase_gate_sample = g_phase_global * phase_reliability
            z_fused = z_fused + phase_gate_sample * h_phase

        if use_counter:
            h_counter = self.counter_proj(zq, rcounter)
            g_counter_global = self._global_gate(self.counter_gate_logit)

            counter_uncertainty, counter_hard_factor = self._counter_uncertainty(base_logits)
            hard_bonus = 1.0 + float(self.settings["counter_hard_bonus"]) * counter_hard_factor

            counter_gate_sample = (
                g_counter_global
                * counter_uncertainty
                * counter_hard_factor
                * hard_bonus
            )
            counter_gate_sample = counter_gate_sample * self._has_signal(rcounter)
            z_fused = z_fused + counter_gate_sample * h_counter

        if use_iterative:
            h_iter = self.iter_proj(zq, rrefine)
            g_iter_global = self._global_gate(self.iter_gate_logit)
            iterative_confidence = self._iterative_confidence(zq, rrefine)
            iterative_gate_sample = g_iter_global * iterative_confidence
            z_fused = z_fused + iterative_gate_sample * h_iter

        cls_feat = torch.cat([zq, z_fused], dim=1)
        fused_logits = self.cls_head(cls_feat)

        if not return_aux:
            return fused_logits

        aux = {
            "base_logits": base_logits,
            "phase_gate_sample": phase_gate_sample,
            "counter_gate_sample": counter_gate_sample,
            "iterative_gate_sample": iterative_gate_sample,
            "phase_reliability": phase_reliability,
            "counter_uncertainty": counter_uncertainty,
            "counter_hard_factor": counter_hard_factor,
            "iterative_confidence": iterative_confidence,
        }
        return fused_logits, aux


class FlexibleRAGNet(nn.Module):
    def __init__(self, in_dim: int, hid: int, emb: int, n_classes: int, dropout: float, settings: Dict[str, Any]):
        super().__init__()
        self.encoder = FlexibleEncoder(in_dim=in_dim, hid=hid, emb=emb, dropout=dropout)
        self.aggregator = FlexibleAggregator(
            emb=emb,
            n_classes=n_classes,
            dropout=dropout,
            settings=settings,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def get_gate_values(self) -> Dict[str, float]:
        return self.aggregator.get_gate_values()

    def forward_flexible(
        self,
        x: torch.Tensor,
        rsup: torch.Tensor,
        rcounter: torch.Tensor,
        rrefine: torch.Tensor,
        psup: torch.Tensor,
        pcounter: torch.Tensor,
        use_phase: bool,
        use_counter: bool,
        use_iterative: bool,
        return_aux: bool = False,
    ):
        zq = self.encoder(x)

        out = self.aggregator(
            zq=zq,
            rsup=rsup,
            rcounter=rcounter,
            rrefine=rrefine,
            use_phase=use_phase,
            use_counter=use_counter,
            use_iterative=use_iterative,
            return_aux=return_aux,
        )

        if return_aux:
            fused_logits, aux = out
            return fused_logits, zq, aux

        fused_logits = out
        return fused_logits, zq


# =========================================================
# Regularization helpers
# =========================================================
def compute_regularization_terms(
    fused_logits: torch.Tensor,
    base_logits: torch.Tensor,
    aux: Dict[str, torch.Tensor],
    settings: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    T = float(settings["consistency_temperature"])

    log_p_fused = F.log_softmax(fused_logits / T, dim=1)
    p_base = F.softmax(base_logits.detach() / T, dim=1)
    consistency_loss = F.kl_div(
        log_p_fused,
        p_base,
        reduction="batchmean",
    ) * (T * T)

    return {
        "consistency_loss": consistency_loss,
        "phase_gate_mean": aux["phase_gate_sample"].mean(),
        "counter_gate_mean": aux["counter_gate_sample"].mean(),
        "iterative_gate_mean": aux["iterative_gate_sample"].mean(),
    }


# =========================================================
# Stage helpers
# =========================================================
def _make_stage_flags(phase: bool, counter: bool, iterative: bool) -> Dict[str, bool]:
    return {
        "enable_phase": bool(phase),
        "enable_counter": bool(counter),
        "enable_iterative": bool(iterative),
    }


def build_progressive_stage_plan(switches: Dict[str, bool]) -> List[Dict[str, Any]]:
    ordered = []
    if switches["enable_iterative"]:
        ordered.append("iterative")
    if switches["enable_phase"]:
        ordered.append("phase")
    if switches["enable_counter"]:
        ordered.append("counter")

    if len(ordered) == 0:
        return [{
            "name": "stage_no_rag",
            "flags": _make_stage_flags(False, False, False),
        }]

    stages: List[Dict[str, Any]] = []
    active = {"phase": False, "counter": False, "iterative": False}

    for i, m in enumerate(ordered):
        active[m] = True
        stages.append({
            "name": f"stage_{chr(ord('a') + i)}",
            "flags": _make_stage_flags(
                phase=active["phase"],
                counter=active["counter"],
                iterative=active["iterative"],
            ),
        })
    return stages


def build_stage_boundaries(max_epochs: int, n_stages: int, settings: Dict[str, Any]) -> List[Tuple[int, int]]:
    if n_stages <= 1:
        return [(0, max_epochs)]

    if n_stages == 2:
        b1 = max(1, int(max_epochs * float(settings["stage2_ratio_a"])))
        b1 = min(max_epochs - 1, b1) if max_epochs > 1 else 0
        return [(0, b1), (b1, max_epochs)]

    b1 = max(1, int(max_epochs * float(settings["stage3_ratio_a"])))
    b2 = max(b1 + 1, int(max_epochs * (float(settings["stage3_ratio_a"]) + float(settings["stage3_ratio_b"]))))

    if max_epochs > 2:
        b1 = min(max_epochs - 2, b1)
        b2 = min(max_epochs - 1, b2)

    return [(0, b1), (b1, b2), (b2, max_epochs)]


def get_stage_idx_from_boundaries(epoch_idx: int, boundaries: List[Tuple[int, int]]) -> int:
    for i, (s, e) in enumerate(boundaries):
        if s <= epoch_idx < e:
            return i
    return len(boundaries) - 1


# =========================================================
# Annealing helpers
# =========================================================
def get_final_stage_progress(epoch_idx: int, boundaries: List[Tuple[int, int]]) -> float:
    s, e = boundaries[-1]
    if e - s <= 1:
        return 1.0
    progress = float(epoch_idx - s) / float(max(1, (e - s - 1)))
    return float(np.clip(progress, 0.0, 1.0))


def lerp(start: float, end: float, t: float) -> float:
    return start + (end - start) * t


def get_dynamic_regularization_weights(
    epoch_idx: int,
    stage_idx: int,
    final_stage_idx: int,
    boundaries: List[Tuple[int, int]],
    settings: Dict[str, Any],
) -> Dict[str, float]:
    if stage_idx < final_stage_idx:
        progress = 0.0
    else:
        progress = get_final_stage_progress(epoch_idx, boundaries)

    aux_scale = lerp(1.0, float(settings["aux_base_final_scale"]), progress)
    cons_scale = lerp(1.0, float(settings["consistency_final_scale"]), progress)
    sp_phase_scale = lerp(1.0, float(settings["sparsity_phase_final_scale"]), progress)
    sp_counter_scale = lerp(1.0, float(settings["sparsity_counter_final_scale"]), progress)
    sp_iter_scale = lerp(1.0, float(settings["sparsity_iterative_final_scale"]), progress)

    return {
        "progress": progress,
        "aux_base_weight": float(settings["aux_base_loss_weight"]) * aux_scale,
        "consistency_weight": float(settings["consistency_loss_weight"]) * cons_scale,
        "sparsity_phase_weight": float(settings["sparsity_phase_weight"]) * sp_phase_scale,
        "sparsity_counter_weight": float(settings["sparsity_counter_weight"]) * sp_counter_scale,
        "sparsity_iterative_weight": float(settings["sparsity_iterative_weight"]) * sp_iter_scale,
    }


# =========================================================
# Generic helpers
# =========================================================
def build_class_weights(y_tr: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    w = counts.sum() / (counts + 1e-6)
    w = w / np.mean(w)
    return torch.tensor(w, dtype=torch.float32)


def batch_encode(
    model: FlexibleRAGNet,
    X: np.ndarray,
    batch_size: int = 256,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            e = min(s + batch_size, len(X))
            xb = torch.tensor(X[s:e], dtype=torch.float32, device=device)
            z = model.encode(xb)
            outs.append(z.cpu().numpy())
    return np.concatenate(outs, axis=0)


def batch_forward_probs(
    model: FlexibleRAGNet,
    X: np.ndarray,
    rsup: np.ndarray,
    rcounter: np.ndarray,
    rrefine: np.ndarray,
    psup: np.ndarray,
    pcounter: np.ndarray,
    use_phase: bool,
    use_counter: bool,
    use_iterative: bool,
    batch_size: int = 256,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    probs = []

    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            e = min(s + batch_size, len(X))

            xb = torch.tensor(X[s:e], dtype=torch.float32, device=device)
            sb = torch.tensor(rsup[s:e], dtype=torch.float32, device=device)
            cb = torch.tensor(rcounter[s:e], dtype=torch.float32, device=device)
            rb = torch.tensor(rrefine[s:e], dtype=torch.float32, device=device)
            psb = torch.tensor(psup[s:e], dtype=torch.float32, device=device)
            pcb = torch.tensor(pcounter[s:e], dtype=torch.float32, device=device)

            fused_logits, _ = model.forward_flexible(
                x=xb,
                rsup=sb,
                rcounter=cb,
                rrefine=rb,
                psup=psb,
                pcounter=pcb,
                use_phase=use_phase,
                use_counter=use_counter,
                use_iterative=use_iterative,
                return_aux=False,
            )
            probs.append(torch.softmax(fused_logits, dim=1).cpu().numpy())

    return np.concatenate(probs, axis=0)


def batch_forward_with_base_probs(
    model: FlexibleRAGNet,
    X: np.ndarray,
    rsup: np.ndarray,
    rcounter: np.ndarray,
    rrefine: np.ndarray,
    psup: np.ndarray,
    pcounter: np.ndarray,
    use_phase: bool,
    use_counter: bool,
    use_iterative: bool,
    batch_size: int = 256,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    fused_probs = []
    base_probs = []

    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            e = min(s + batch_size, len(X))

            xb = torch.tensor(X[s:e], dtype=torch.float32, device=device)
            sb = torch.tensor(rsup[s:e], dtype=torch.float32, device=device)
            cb = torch.tensor(rcounter[s:e], dtype=torch.float32, device=device)
            rb = torch.tensor(rrefine[s:e], dtype=torch.float32, device=device)
            psb = torch.tensor(psup[s:e], dtype=torch.float32, device=device)
            pcb = torch.tensor(pcounter[s:e], dtype=torch.float32, device=device)

            fused_logits, _, aux = model.forward_flexible(
                x=xb,
                rsup=sb,
                rcounter=cb,
                rrefine=rb,
                psup=psb,
                pcounter=pcb,
                use_phase=use_phase,
                use_counter=use_counter,
                use_iterative=use_iterative,
                return_aux=True,
            )
            fused_probs.append(torch.softmax(fused_logits, dim=1).cpu().numpy())
            base_probs.append(torch.softmax(aux["base_logits"], dim=1).cpu().numpy())

    return np.concatenate(fused_probs, axis=0), np.concatenate(base_probs, axis=0)


def batch_collect_gate_stats(
    model: FlexibleRAGNet,
    X: np.ndarray,
    rsup: np.ndarray,
    rcounter: np.ndarray,
    rrefine: np.ndarray,
    psup: np.ndarray,
    pcounter: np.ndarray,
    use_phase: bool,
    use_counter: bool,
    use_iterative: bool,
    batch_size: int = 256,
    device: str = "cpu",
) -> Dict[str, float]:
    model.eval()

    stats_sum = {
        "phase_gate_sample_mean": 0.0,
        "counter_gate_sample_mean": 0.0,
        "iterative_gate_sample_mean": 0.0,
        "phase_reliability_mean": 0.0,
        "counter_uncertainty_mean": 0.0,
        "counter_hard_factor_mean": 0.0,
        "iterative_confidence_mean": 0.0,
    }
    n_batches = 0

    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            e = min(s + batch_size, len(X))

            xb = torch.tensor(X[s:e], dtype=torch.float32, device=device)
            sb = torch.tensor(rsup[s:e], dtype=torch.float32, device=device)
            cb = torch.tensor(rcounter[s:e], dtype=torch.float32, device=device)
            rb = torch.tensor(rrefine[s:e], dtype=torch.float32, device=device)
            psb = torch.tensor(psup[s:e], dtype=torch.float32, device=device)
            pcb = torch.tensor(pcounter[s:e], dtype=torch.float32, device=device)

            _, _, aux = model.forward_flexible(
                x=xb,
                rsup=sb,
                rcounter=cb,
                rrefine=rb,
                psup=psb,
                pcounter=pcb,
                use_phase=use_phase,
                use_counter=use_counter,
                use_iterative=use_iterative,
                return_aux=True,
            )

            stats_sum["phase_gate_sample_mean"] += float(aux["phase_gate_sample"].mean().cpu().item())
            stats_sum["counter_gate_sample_mean"] += float(aux["counter_gate_sample"].mean().cpu().item())
            stats_sum["iterative_gate_sample_mean"] += float(aux["iterative_gate_sample"].mean().cpu().item())
            stats_sum["phase_reliability_mean"] += float(aux["phase_reliability"].mean().cpu().item())
            stats_sum["counter_uncertainty_mean"] += float(aux["counter_uncertainty"].mean().cpu().item())
            stats_sum["counter_hard_factor_mean"] += float(aux["counter_hard_factor"].mean().cpu().item())
            stats_sum["iterative_confidence_mean"] += float(aux["iterative_confidence"].mean().cpu().item())
            n_batches += 1

    if n_batches == 0:
        return {k: 0.0 for k in stats_sum.keys()}

    return {k: v / n_batches for k, v in stats_sum.items()}


def _zero_proto(n: int, emb: int) -> np.ndarray:
    return np.zeros((n, emb), dtype=np.float32)


def _zero_probs(n: int, n_classes: int) -> np.ndarray:
    return np.zeros((n, n_classes), dtype=np.float32)


def _empty_case_indices(n: int) -> List[List[int]]:
    return [[] for _ in range(n)]


def _weighted_prototype(
    bank_emb: np.ndarray,
    sim_scores: np.ndarray,
    top_idx: np.ndarray,
) -> np.ndarray:
    if len(top_idx) == 0:
        return bank_emb.mean(axis=0).astype(np.float32)

    s = sim_scores[top_idx]
    w = np.exp(s - np.max(s))
    w = w / np.maximum(w.sum(), 1e-12)
    proto = np.sum(bank_emb[top_idx] * w[:, None], axis=0)
    return proto.astype(np.float32)


def merge_seed_case_indices(
    support_case_indices: List[List[int]],
    counter_case_indices: List[List[int]],
) -> List[List[int]]:
    out: List[List[int]] = []
    n = max(len(support_case_indices), len(counter_case_indices))

    for i in range(n):
        a = support_case_indices[i] if i < len(support_case_indices) else []
        b = counter_case_indices[i] if i < len(counter_case_indices) else []

        seen = set()
        merged = []
        for idx in a + b:
            if idx not in seen:
                merged.append(idx)
                seen.add(idx)
        out.append(merged)

    return out


# =========================================================
# Flexible iterative refinement
# =========================================================
def retrieve_iterative_refinement_flexible(
    q_mat: np.ndarray,
    bank_mat: np.ndarray,
    bank_emb: np.ndarray,
    seed_case_indices: List[List[int]],
    role_groups: Dict[str, List[int]],
    max_rounds: int = 2,
    min_evidence_per_role: int = 3,
    enable_role_completion: bool = True,
) -> Tuple[np.ndarray, List[List[int]], List[List[str]]]:
    Nq = q_mat.shape[0]
    emb_dim = bank_emb.shape[1]
    rrefine = np.zeros((Nq, emb_dim), dtype=np.float32)

    refined_case_indices: List[List[int]] = []
    refined_roles: List[List[str]] = []

    k_refine = max(1, int(min_evidence_per_role))

    for i in range(Nq):
        pool = list(seed_case_indices[i]) if i < len(seed_case_indices) else []
        seen = set(pool)

        role_history: List[str] = []
        refine_protos: List[np.ndarray] = []

        if not enable_role_completion:
            if len(pool) > 0:
                rrefine[i] = bank_emb[pool].mean(axis=0).astype(np.float32)
            else:
                rrefine[i] = np.zeros((emb_dim,), dtype=np.float32)

            refined_case_indices.append(pool)
            refined_roles.append(role_history)
            continue

        for _ in range(max_rounds):
            role_cov = summarize_role_coverage(
                retrieved_case_indices=pool,
                bank_mat=bank_mat,
                q_vec=q_mat[i],
                role_groups=role_groups,
            )
            weakest_role = find_weakest_role(role_cov)

            if weakest_role is None:
                break

            idxs = role_groups.get(weakest_role, [])
            if len(idxs) == 0:
                break

            sim = cosine_sim_matrix(
                q_mat[i:i + 1, idxs],
                bank_mat[:, idxs],
            )[0]

            top = np.argsort(-sim)[:k_refine]
            proto = _weighted_prototype(bank_emb, sim, top)

            refine_protos.append(proto)
            role_history.append(weakest_role)

            for idx in top.tolist():
                if idx not in seen:
                    pool.append(idx)
                    seen.add(idx)

        if len(refine_protos) > 0:
            rrefine[i] = np.mean(np.stack(refine_protos, axis=0), axis=0).astype(np.float32)
        elif len(pool) > 0:
            rrefine[i] = bank_emb[pool].mean(axis=0).astype(np.float32)
        else:
            rrefine[i] = np.zeros((emb_dim,), dtype=np.float32)

        refined_case_indices.append(pool)
        refined_roles.append(role_history)

    return rrefine, refined_case_indices, refined_roles


# =========================================================
# LLM decision head helpers
# =========================================================
def _normalize_probs(p: np.ndarray, n_classes: int) -> np.ndarray:
    p = np.asarray(p, dtype=np.float32).reshape(-1)
    if p.size != n_classes or not np.all(np.isfinite(p)):
        return np.ones((n_classes,), dtype=np.float32) / float(n_classes)
    p = np.clip(p, 1e-8, None)
    s = float(p.sum())
    if s <= 0:
        return np.ones((n_classes,), dtype=np.float32) / float(n_classes)
    return (p / s).astype(np.float32)


def _class_names(settings: Dict[str, Any], n_classes: int) -> List[str]:
    names = list(settings.get("llm_class_names", []))
    if len(names) == n_classes:
        return [str(x) for x in names]
    return [f"class_{i}" for i in range(n_classes)]


def _feature_names_from_bundle(fold_bundle: FoldDataBundle, n_features: int) -> List[str]:
    candidate_attrs = [
        "feature_names", "all_feature_names", "columns", "raw_feature_names",
        "input_feature_names", "used_feature_names",
    ]
    for attr in candidate_attrs:
        if hasattr(fold_bundle, attr):
            vals = getattr(fold_bundle, attr)
            if isinstance(vals, (list, tuple)) and len(vals) == n_features:
                return [str(x) for x in vals]
    meta = getattr(fold_bundle, "meta_info", None)
    if meta is not None:
        for attr in ["feature_names", "all_feature_names", "feature_cols", "used_feature_cols"]:
            if hasattr(meta, attr):
                vals = getattr(meta, attr)
                if isinstance(vals, (list, tuple)) and len(vals) == n_features:
                    return [str(x) for x in vals]
    return [f"f_{i:03d}" for i in range(n_features)]


def _top_abs_indices(values: np.ndarray, idxs: List[int], max_items: int) -> List[int]:
    if len(idxs) == 0 or max_items <= 0:
        return []
    scored = [(j, abs(float(values[j]))) for j in idxs]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [j for j, _ in scored[:max_items]]


def _format_pairs(names: List[str], values: np.ndarray, idxs: List[int], max_items: int) -> str:
    idxs = _top_abs_indices(values, idxs, max_items)
    if len(idxs) == 0:
        return "(none)"
    items = []
    for j in idxs:
        v = float(values[j])
        if abs(v) < 1e-12:
            v = 0.0
        items.append(f"{names[j]}={v:.4g}")
    return "; ".join(items)


def _serialize_sample_sections(
    x: np.ndarray,
    feature_names: List[str],
    role_groups: Dict[str, List[int]],
    stage_groups: Dict[str, List[int]],
    max_features_per_section: int,
) -> str:
    parts: List[str] = []
    all_idx = list(range(len(feature_names)))
    parts.append("TopFeatures: " + _format_pairs(feature_names, x, all_idx, max_features_per_section))

    role_lines = []
    for role_name in ["baseline", "blood", "scc", "tumor"]:
        idxs = role_groups.get(role_name, [])
        txt = _format_pairs(feature_names, x, idxs, 2)
        if txt != "(none)":
            role_lines.append(f"{role_name}: {txt}")
    if len(role_lines) > 0:
        parts.append("RoleFocus: " + " | ".join(role_lines))

    stage_lines = []
    for stage_name in ["start", "early", "mid", "late", "end", "derived"]:
        idxs = stage_groups.get(stage_name, [])
        txt = _format_pairs(feature_names, x, idxs, 2)
        if txt != "(none)":
            stage_lines.append(f"{stage_name}: {txt}")
    if len(stage_lines) > 0:
        parts.append("StageFocus: " + " | ".join(stage_lines))
    return "\n".join(parts)


def _serialize_case_example(
    x: np.ndarray,
    y: int,
    feature_names: List[str],
    class_names: List[str],
    role_groups: Dict[str, List[int]],
    stage_groups: Dict[str, List[int]],
    max_features_per_section: int,
    title: str,
) -> str:
    label_name = class_names[int(y)] if 0 <= int(y) < len(class_names) else str(int(y))
    body = _serialize_sample_sections(
        x=x,
        feature_names=feature_names,
        role_groups=role_groups,
        stage_groups=stage_groups,
        max_features_per_section=max_features_per_section,
    )
    return f"{title} | label={int(y)} ({label_name})\n{body}"


def _build_llm_messages(
    x_query: np.ndarray,
    base_probs: np.ndarray,
    support_examples: List[str],
    counter_examples: List[str],
    refined_roles: List[str],
    class_names: List[str],
    feature_names: List[str],
    role_groups: Dict[str, List[int]],
    stage_groups: Dict[str, List[int]],
    settings: Dict[str, Any],
    rsup: Optional[np.ndarray] = None,
    rcounter: Optional[np.ndarray] = None,
    rrefine: Optional[np.ndarray] = None,
) -> List[Dict[str, str]]:
    system_prompt = (
        "You classify the final cervical cancer intracavitary brachytherapy dose-fractionation scheme. "
        "Return compact JSON only with keys: pred_label, probs, confidence."
    )

    patient_text = _serialize_sample_sections(
        x=x_query,
        feature_names=feature_names,
        role_groups=role_groups,
        stage_groups=stage_groups,
        max_features_per_section=int(settings["llm_max_features_per_section"]),
    )

    class_block = "; ".join([f"{i}={name}" for i, name in enumerate(class_names)])
    base_prob_block = json.dumps([round(float(v), 4) for v in base_probs.tolist()], ensure_ascii=False)
    refined_role_block = ", ".join(refined_roles[: int(settings["llm_max_iterative_roles"])]) if len(refined_roles) > 0 else "none"

    evidence_blocks = [
        "Support:\n" + ("\n\n".join(support_examples) if len(support_examples) > 0 else "(none)"),
        "Counter:\n" + ("\n\n".join(counter_examples) if len(counter_examples) > 0 else "(none)"),
        f"IterativeRoles: {refined_role_block}",
    ]

    if bool(settings.get("llm_include_rag_vectors", False)):
        rag_parts = []
        for name, vec in [("support_proto", rsup), ("counter_proto", rcounter), ("iterative_proto", rrefine)]:
            if vec is not None:
                vals = [round(float(v), 4) for v in vec[: min(8, len(vec))].tolist()]
                rag_parts.append(f"{name}: {vals}")
        evidence_blocks.append("ProtoHeads:\n" + ("\n".join(rag_parts) if len(rag_parts) > 0 else "(none)"))

    user_prompt = (
        "Predict the class id for this patient.\n"
        f"Classes: {class_block}\n"
        + (f"BaseProbs: {base_prob_block}\n" if bool(settings.get("llm_include_base_probs", True)) else "")
        + "Patient:\n" + patient_text + "\n\n"
        + "Evidence:\n" + "\n\n".join(evidence_blocks) + "\n\n"
        + 'Return JSON only, example: {"pred_label": 1, "probs": [0.1, 0.7, 0.2], "confidence": 0.76}'
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

def _call_openai_compatible_api(messages: List[Dict[str, str]], settings: Dict[str, Any]) -> str:
    api_key = str(settings.get("llm_api_key", "")).strip()
    if len(api_key) == 0:
        api_key = os.getenv(settings["llm_api_key_env"], "").strip()
    if len(api_key) == 0:
        raise RuntimeError(
            f"Missing API key. Put it in llm_head.api_key in the yaml config or set environment variable: {settings['llm_api_key_env']}"
        )

    base_url = settings["llm_base_url"].rstrip("/")
    api_mode = settings["llm_api_mode"]

    if api_mode == "responses":
        url = f"{base_url}/responses"
        payload = {
            "model": settings["llm_model"],
            "input": messages,
            "temperature": settings["llm_temperature"],
            "max_output_tokens": settings["llm_max_output_tokens"],
            "text": {"format": {"type": "json_object"}},
        }
    else:
        url = f"{base_url}/chat/completions"
        payload = {
            "model": settings["llm_model"],
            "messages": messages,
            "temperature": settings["llm_temperature"],
            "max_tokens": settings["llm_max_output_tokens"],
            "response_format": {"type": "json_object"},
        }

    body = json.dumps(payload).encode("utf-8")
    max_retries = int(settings.get("llm_max_retries", 5))
    retry_sleep = float(settings.get("llm_retry_sleep", 3.0))
    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "Connection": "close",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=int(settings["llm_timeout_seconds"])) as resp:
                raw = resp.read().decode("utf-8")

            data = json.loads(raw)

            if api_mode == "responses":
                if isinstance(data.get("output_text"), str) and len(data["output_text"].strip()) > 0:
                    return data["output_text"]
                for item in data.get("output", []):
                    for content in item.get("content", []):
                        text = content.get("text")
                        if isinstance(text, str) and len(text.strip()) > 0:
                            return text
                raise RuntimeError(f"Cannot parse LLM response text from responses API: {raw[:1000]}")

            choices = data.get("choices", [])
            if len(choices) == 0:
                raise RuntimeError(f"No choices in chat completion response: {raw[:1000]}")
            content = choices[0].get("message", {}).get("content", "")
            if not isinstance(content, str) or len(content.strip()) == 0:
                raise RuntimeError(f"Empty content in chat completion response: {raw[:1000]}")
            return content

        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            last_err = RuntimeError(f"LLM HTTPError {e.code}: {detail}")
            if e.code in (400, 401, 403):
                raise last_err from e

        except (urllib.error.URLError, http.client.RemoteDisconnected, TimeoutError, ConnectionResetError) as e:
            last_err = RuntimeError(f"LLM connection error on attempt {attempt}/{max_retries}: {repr(e)}")

        except Exception as e:
            last_err = RuntimeError(f"LLM unexpected error on attempt {attempt}/{max_retries}: {repr(e)}")

        if attempt < max_retries:
            wait = retry_sleep * attempt
            print(f"[LLM RETRY] attempt={attempt}/{max_retries}, wait={wait:.1f}s, error={last_err}", flush=True)
            time.sleep(wait)

    raise last_err if last_err is not None else RuntimeError("LLM request failed without explicit error")

def _parse_llm_json(raw_text: str, n_classes: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    raw_text = raw_text.strip()
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start >= 0 and end > start:
        raw_text = raw_text[start:end + 1]
    obj = json.loads(raw_text)

    pred_label = int(obj.get("pred_label", -1))
    probs = obj.get("probs", None)
    if not isinstance(probs, list):
        probs = [1.0 / n_classes] * n_classes
    probs_np = _normalize_probs(np.asarray(probs, dtype=np.float32), n_classes=n_classes)

    if pred_label < 0 or pred_label >= n_classes:
        pred_label = int(np.argmax(probs_np))

    meta = {
        "pred_label": pred_label,
        "confidence": float(obj.get("confidence", float(np.max(probs_np)))),
        "evidence_for": obj.get("evidence_for", []),
        "evidence_against": obj.get("evidence_against", []),
        "raw_json": obj,
    }
    return probs_np, meta


def _compute_uncertainty_scores(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float32)
    top2 = np.sort(np.partition(probs, -2, axis=1)[:, -2:], axis=1)
    margin = top2[:, 1] - top2[:, 0]
    return 1.0 - margin


def _select_llm_indices(fused_probs_val: np.ndarray, settings: Dict[str, Any]) -> List[int]:
    mode = str(settings.get("llm_call_mode", "full")).strip().lower()
    n = int(len(fused_probs_val))
    if n == 0:
        return []
    if mode == "disabled":
        return []
    if mode == "full":
        return list(range(n))

    scores = _compute_uncertainty_scores(fused_probs_val)
    thr = float(settings.get("llm_uncertainty_threshold", 0.30))
    max_k = int(settings.get("llm_max_samples_per_fold", n))
    candidate = np.where(scores >= thr)[0].tolist()
    if len(candidate) == 0:
        candidate = list(range(n))
    candidate.sort(key=lambda i: float(scores[i]), reverse=True)
    if max_k > 0:
        candidate = candidate[:max_k]
    return candidate


def run_llm_decision_head(
    fold_bundle: FoldDataBundle,
    settings: Dict[str, Any],
    fused_probs_val: np.ndarray,
    base_probs_val: np.ndarray,
    support_idx_val: List[List[int]],
    counter_idx_val: List[List[int]],
    refined_roles_val: List[List[str]],
    rsup_val: np.ndarray,
    rcounter_val: np.ndarray,
    rrefine_val: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    X_tr = fold_bundle.X_train
    X_va = fold_bundle.X_val
    y_tr = fold_bundle.y_train
    n_classes = fused_probs_val.shape[1]

    feature_names = _feature_names_from_bundle(fold_bundle, X_va.shape[1])
    class_names = _class_names(settings, n_classes)

    llm_probs = np.asarray(fused_probs_val, dtype=np.float32).copy()
    raw_outputs: List[Dict[str, Any]] = []
    fallback_count = 0

    max_support = int(settings["llm_max_support_examples"])
    max_counter = int(settings["llm_max_counter_examples"])
    call_indices = _select_llm_indices(fused_probs_val=fused_probs_val, settings=settings)
    call_set = set(call_indices)
    total_calls = len(call_indices)
    print(
        f"[LLM] decision head started | "
        f"call_mode={settings.get('llm_call_mode')} | samples={total_calls}/{len(X_va)}",
        flush=True,
    )

    call_counter = 0
    for i in range(len(X_va)):
        if i not in call_set:
            continue
        call_counter += 1
        if call_counter == 1 or call_counter % 10 == 0 or call_counter == total_calls:
            print(f"[LLM] calling sample {call_counter}/{total_calls} (val_index={i})", flush=True)

        support_examples = []
        for rank, idx in enumerate(support_idx_val[i][:max_support], start=1):
            support_examples.append(_serialize_case_example(
                x=X_tr[idx],
                y=int(y_tr[idx]),
                feature_names=feature_names,
                class_names=class_names,
                role_groups=fold_bundle.role_groups,
                stage_groups=fold_bundle.stage_groups,
                max_features_per_section=int(settings["llm_max_features_per_section"]),
                title=f"SupportCase#{rank}",
            ))

        counter_examples = []
        for rank, idx in enumerate(counter_idx_val[i][:max_counter], start=1):
            counter_examples.append(_serialize_case_example(
                x=X_tr[idx],
                y=int(y_tr[idx]),
                feature_names=feature_names,
                class_names=class_names,
                role_groups=fold_bundle.role_groups,
                stage_groups=fold_bundle.stage_groups,
                max_features_per_section=int(settings["llm_max_features_per_section"]),
                title=f"CounterCase#{rank}",
            ))

        messages = _build_llm_messages(
            x_query=X_va[i],
            base_probs=base_probs_val[i],
            support_examples=support_examples,
            counter_examples=counter_examples,
            refined_roles=refined_roles_val[i],
            class_names=class_names,
            feature_names=feature_names,
            role_groups=fold_bundle.role_groups,
            stage_groups=fold_bundle.stage_groups,
            settings=settings,
            rsup=rsup_val[i],
            rcounter=rcounter_val[i],
            rrefine=rrefine_val[i],
        )

        try:
            raw_text = _call_openai_compatible_api(messages=messages, settings=settings)
            probs_i, meta_i = _parse_llm_json(raw_text, n_classes=n_classes)
            llm_probs[i] = probs_i
            if call_counter == 1 or call_counter % 10 == 0 or call_counter == total_calls:
                print(
                    f"[LLM] done sample {call_counter}/{total_calls} | "
                    f"pred={int(np.argmax(probs_i))} | conf={float(np.max(probs_i)):.4f}",
                    flush=True,
                )
            if bool(settings.get("llm_save_raw_outputs", False)):
                raw_outputs.append({
                    "sample_idx": i,
                    "raw_text": raw_text,
                    "messages": messages,
                    "parsed": meta_i,
                })
        except Exception as e:
            fallback_count += 1
            print(f"[LLM] fallback sample {call_counter}/{total_calls} | val_index={i} | error={e}", flush=True)
            llm_probs[i] = fused_probs_val[i]
            if bool(settings.get("llm_save_raw_outputs", False)):
                raw_outputs.append({
                    "sample_idx": i,
                    "error": str(e),
                    "messages": messages,
                    "fallback": "fused_probs",
                })
            if bool(settings.get("llm_strict_mode", False)):
                raise

    meta = {
        "enabled": True,
        "api_mode": settings["llm_api_mode"],
        "n_samples": int(len(X_va)),
        "llm_called_samples": int(len(call_indices)),
        "call_mode": str(settings.get("llm_call_mode", "full")),
        "uncertainty_threshold": float(settings.get("llm_uncertainty_threshold", 0.30)),
        "max_samples_per_fold": int(settings.get("llm_max_samples_per_fold", 24)),
        "fallback_count": int(fallback_count),
        "raw_outputs": raw_outputs if bool(settings.get("llm_save_raw_outputs", False)) else None,
    }
    return llm_probs, meta


# =========================================================
# Core train
# =========================================================
def train_one_fold_flexible(
    fold_bundle: FoldDataBundle,
    cfg: Dict[str, Any],
    device: str = "cpu",
) -> Tuple[np.ndarray, float, FlexibleRAGNet, Dict[str, Any]]:
    settings = parse_flexible_settings(cfg)
    switches = parse_module_switches(cfg)
    print(
        f"[TRAIN] fold data received | switches="
        f"phase={switches['enable_phase']}, counter={switches['enable_counter']}, iterative={switches['enable_iterative']} | "
        f"llm_enabled={settings.get('llm_enabled')}",
        flush=True,
    )

    X_tr = fold_bundle.X_train
    X_va = fold_bundle.X_val
    y_tr = fold_bundle.y_train
    y_va = fold_bundle.y_val

    n_classes = int(np.max(np.concatenate([y_tr, y_va])) + 1)

    model = FlexibleRAGNet(
        in_dim=X_tr.shape[1],
        hid=settings["hid"],
        emb=settings["emb"],
        n_classes=n_classes,
        dropout=settings["dropout"],
        settings=settings,
    ).to(device)

    loss_fn = nn.CrossEntropyLoss(weight=build_class_weights(y_tr, n_classes).to(device))
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
    )

    best_mf1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_meta: Dict[str, Any] = {}
    bad_epochs = 0
    Ntr = len(y_tr)
    order = np.arange(Ntr)

    qhint_tr = np.ones((len(y_tr), n_classes), dtype=np.float32) / float(n_classes)
    qhint_va = np.ones((len(y_va), n_classes), dtype=np.float32) / float(n_classes)

    stage_plan = build_progressive_stage_plan(switches)
    n_stages = len(stage_plan)
    final_stage_idx = n_stages - 1
    boundaries = build_stage_boundaries(settings["max_epochs"], n_stages, settings)
    print(f"[TRAIN] stage_plan={stage_plan} | boundaries={boundaries}", flush=True)

    current_stage_name = stage_plan[0]["name"]
    current_stage_flags = stage_plan[0]["flags"]

    last_stage_printed = None
    progress_interval = max(1, int(settings.get("progress_interval", 5)))

    for epoch_idx in range(settings["max_epochs"]):
        epoch_t0 = time.time()
        stage_idx = get_stage_idx_from_boundaries(epoch_idx, boundaries)
        current_stage_name = stage_plan[stage_idx]["name"]
        current_stage_flags = stage_plan[stage_idx]["flags"]

        use_phase = current_stage_flags["enable_phase"]
        use_counter = current_stage_flags["enable_counter"]
        use_iterative = current_stage_flags["enable_iterative"]
        has_any_rag = bool(use_phase or use_counter or use_iterative)

        if last_stage_printed != stage_idx:
            print(
                f"[TRAIN] enter {current_stage_name} | epoch={epoch_idx + 1}/{settings['max_epochs']} | "
                f"phase={use_phase}, counter={use_counter}, iterative={use_iterative}",
                flush=True,
            )
            last_stage_printed = stage_idx

        dyn_reg = get_dynamic_regularization_weights(
            epoch_idx=epoch_idx,
            stage_idx=stage_idx,
            final_stage_idx=final_stage_idx,
            boundaries=boundaries,
            settings=settings,
        )

        # 1) encode
        if epoch_idx == 0 or (epoch_idx + 1) % progress_interval == 0:
            print(f"[TRAIN] epoch {epoch_idx + 1}/{settings['max_epochs']} | encoding train embeddings...", flush=True)
        z_tr = batch_encode(model, X_tr, batch_size=settings["batch_size"], device=device)

        # 2) support branch
        if use_phase:
            rsup_tr, psup_tr, support_idx_tr, _ = retrieve_support_evidence(
                q_mat=X_tr,
                bank_mat=X_tr,
                bank_emb=z_tr,
                bank_y=y_tr,
                q_pred_hint=qhint_tr,
                n_classes=n_classes,
                role_groups=fold_bundle.role_groups,
                stage_groups=fold_bundle.stage_groups,
                stage_weights=settings["stage_weights"],
                role_weights=settings["role_weights"],
                k_support=settings["k_support"],
                fused_weight=settings["fused_weight"],
            )
            rsup_va, psup_va, support_idx_va, _ = retrieve_support_evidence(
                q_mat=X_va,
                bank_mat=X_tr,
                bank_emb=z_tr,
                bank_y=y_tr,
                q_pred_hint=qhint_va,
                n_classes=n_classes,
                role_groups=fold_bundle.role_groups,
                stage_groups=fold_bundle.stage_groups,
                stage_weights=settings["stage_weights"],
                role_weights=settings["role_weights"],
                k_support=settings["k_support"],
                fused_weight=settings["fused_weight"],
            )
        else:
            rsup_tr = _zero_proto(len(X_tr), settings["emb"])
            psup_tr = _zero_probs(len(X_tr), n_classes)
            support_idx_tr = _empty_case_indices(len(X_tr))

            rsup_va = _zero_proto(len(X_va), settings["emb"])
            psup_va = _zero_probs(len(X_va), n_classes)
            support_idx_va = _empty_case_indices(len(X_va))

        # 3) counter branch
        if use_counter:
            rcounter_tr, pcounter_tr, counter_idx_tr, _ = retrieve_counter_evidence(
                q_mat=X_tr,
                bank_mat=X_tr,
                bank_emb=z_tr,
                bank_y=y_tr,
                q_pred_hint=qhint_tr,
                n_classes=n_classes,
                role_groups=fold_bundle.role_groups,
                stage_groups=fold_bundle.stage_groups,
                stage_weights=settings["stage_weights"],
                role_weights=settings["role_weights"],
                k_counter=settings["k_counter"],
                fused_weight=settings["fused_weight"],
            )
            rcounter_va, pcounter_va, counter_idx_va, _ = retrieve_counter_evidence(
                q_mat=X_va,
                bank_mat=X_tr,
                bank_emb=z_tr,
                bank_y=y_tr,
                q_pred_hint=qhint_va,
                n_classes=n_classes,
                role_groups=fold_bundle.role_groups,
                stage_groups=fold_bundle.stage_groups,
                stage_weights=settings["stage_weights"],
                role_weights=settings["role_weights"],
                k_counter=settings["k_counter"],
                fused_weight=settings["fused_weight"],
            )
        else:
            rcounter_tr = _zero_proto(len(X_tr), settings["emb"])
            pcounter_tr = _zero_probs(len(X_tr), n_classes)
            counter_idx_tr = _empty_case_indices(len(X_tr))

            rcounter_va = _zero_proto(len(X_va), settings["emb"])
            pcounter_va = _zero_probs(len(X_va), n_classes)
            counter_idx_va = _empty_case_indices(len(X_va))

        # 4) iterative branch
        if use_iterative:
            seed_idx_tr = merge_seed_case_indices(support_idx_tr, counter_idx_tr)
            seed_idx_va = merge_seed_case_indices(support_idx_va, counter_idx_va)

            rrefine_tr, refined_idx_tr, refined_roles_tr = retrieve_iterative_refinement_flexible(
                q_mat=X_tr,
                bank_mat=X_tr,
                bank_emb=z_tr,
                seed_case_indices=seed_idx_tr,
                role_groups=fold_bundle.role_groups,
                max_rounds=settings["max_rounds"],
                min_evidence_per_role=settings["min_evidence_per_role"],
                enable_role_completion=settings["enable_role_completion"],
            )
            rrefine_va, refined_idx_va, refined_roles_va = retrieve_iterative_refinement_flexible(
                q_mat=X_va,
                bank_mat=X_tr,
                bank_emb=z_tr,
                seed_case_indices=seed_idx_va,
                role_groups=fold_bundle.role_groups,
                max_rounds=settings["max_rounds"],
                min_evidence_per_role=settings["min_evidence_per_role"],
                enable_role_completion=settings["enable_role_completion"],
            )
        else:
            rrefine_tr = _zero_proto(len(X_tr), settings["emb"])
            refined_idx_tr = _empty_case_indices(len(X_tr))
            refined_roles_tr = [[] for _ in range(len(X_tr))]

            rrefine_va = _zero_proto(len(X_va), settings["emb"])
            refined_idx_va = _empty_case_indices(len(X_va))
            refined_roles_va = [[] for _ in range(len(X_va))]

        # 5) train one epoch
        model.train()
        np.random.shuffle(order)

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)

        rsup_tr_t = torch.tensor(rsup_tr, dtype=torch.float32, device=device)
        rcounter_tr_t = torch.tensor(rcounter_tr, dtype=torch.float32, device=device)
        rrefine_tr_t = torch.tensor(rrefine_tr, dtype=torch.float32, device=device)
        psup_tr_t = torch.tensor(psup_tr, dtype=torch.float32, device=device)
        pcounter_tr_t = torch.tensor(pcounter_tr, dtype=torch.float32, device=device)

        for s in range(0, Ntr, settings["batch_size"]):
            idx = order[s:s + settings["batch_size"]]

            fused_logits, _, aux = model.forward_flexible(
                x=X_tr_t[idx],
                rsup=rsup_tr_t[idx],
                rcounter=rcounter_tr_t[idx],
                rrefine=rrefine_tr_t[idx],
                psup=psup_tr_t[idx],
                pcounter=pcounter_tr_t[idx],
                use_phase=use_phase,
                use_counter=use_counter,
                use_iterative=use_iterative,
                return_aux=True,
            )

            loss_main = loss_fn(fused_logits, y_tr_t[idx])

            if has_any_rag:
                loss_base = loss_fn(aux["base_logits"], y_tr_t[idx])

                reg_terms = compute_regularization_terms(
                    fused_logits=fused_logits,
                    base_logits=aux["base_logits"],
                    aux=aux,
                    settings=settings,
                )

                loss_sparsity = (
                    dyn_reg["sparsity_phase_weight"] * reg_terms["phase_gate_mean"]
                    + dyn_reg["sparsity_counter_weight"] * reg_terms["counter_gate_mean"]
                    + dyn_reg["sparsity_iterative_weight"] * reg_terms["iterative_gate_mean"]
                )

                total_loss = (
                    loss_main
                    + dyn_reg["aux_base_weight"] * loss_base
                    + dyn_reg["consistency_weight"] * reg_terms["consistency_loss"]
                    + loss_sparsity
                )
            else:
                total_loss = loss_main

            optim.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

        # 6) update hints
        qhint_tr = batch_forward_probs(
            model=model,
            X=X_tr,
            rsup=rsup_tr,
            rcounter=rcounter_tr,
            rrefine=rrefine_tr,
            psup=psup_tr,
            pcounter=pcounter_tr,
            use_phase=use_phase,
            use_counter=use_counter,
            use_iterative=use_iterative,
            batch_size=settings["batch_size"],
            device=device,
        )
        qhint_va = batch_forward_probs(
            model=model,
            X=X_va,
            rsup=rsup_va,
            rcounter=rcounter_va,
            rrefine=rrefine_va,
            psup=psup_va,
            pcounter=pcounter_va,
            use_phase=use_phase,
            use_counter=use_counter,
            use_iterative=use_iterative,
            batch_size=settings["batch_size"],
            device=device,
        )

        pred_va = qhint_va.argmax(axis=1)
        mf1 = f1_score(y_va, pred_va, average="macro", zero_division=0)

        if epoch_idx == 0 or (epoch_idx + 1) % progress_interval == 0 or stage_idx == final_stage_idx:
            print(
                f"[TRAIN] epoch {epoch_idx + 1}/{settings['max_epochs']} | "
                f"stage={current_stage_name} | val_macro_f1={mf1:.6f} | "
                f"best={best_mf1:.6f} | elapsed={time.time() - epoch_t0:.1f}s",
                flush=True,
            )

        if stage_idx == final_stage_idx:
            if mf1 > best_mf1 + 1e-6:
                best_mf1 = mf1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                gate_stats_val = batch_collect_gate_stats(
                    model=model,
                    X=X_va,
                    rsup=rsup_va,
                    rcounter=rcounter_va,
                    rrefine=rrefine_va,
                    psup=psup_va,
                    pcounter=pcounter_va,
                    use_phase=use_phase,
                    use_counter=use_counter,
                    use_iterative=use_iterative,
                    batch_size=settings["batch_size"],
                    device=device,
                )

                best_meta = {
                    "best_stage_name": current_stage_name,
                    "best_stage_flags": current_stage_flags,
                    "avg_refined_rounds_train": float(np.mean([len(x) for x in refined_roles_tr])) if len(refined_roles_tr) > 0 else 0.0,
                    "avg_refined_rounds_val": float(np.mean([len(x) for x in refined_roles_va])) if len(refined_roles_va) > 0 else 0.0,
                    "gate_values_global": model.get_gate_values(),
                    "gate_stats_val": gate_stats_val,
                    "dynamic_regularization_at_best": dyn_reg,
                    "hard_sample_counter": {
                        "counter_hard_threshold": float(settings["counter_hard_threshold"]),
                        "counter_hard_sharpness": float(settings["counter_hard_sharpness"]),
                        "counter_hard_bonus": float(settings["counter_hard_bonus"]),
                    },
                }
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= settings["patience"]:
                    print(f"[TRAIN] early stopping triggered | bad_epochs={bad_epochs}", flush=True)
                    break

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    print("[FINAL] rebuilding retrieval evidence for final validation inference...", flush=True)

    # final inference uses target switches
    final_use_phase = switches["enable_phase"]
    final_use_counter = switches["enable_counter"]
    final_use_iterative = switches["enable_iterative"]

    z_tr = batch_encode(model, X_tr, batch_size=settings["batch_size"], device=device)
    final_hint = np.ones((len(y_va), n_classes), dtype=np.float32) / float(n_classes)

    if final_use_phase:
        rsup_va, psup_va, support_idx_va, _ = retrieve_support_evidence(
            q_mat=X_va,
            bank_mat=X_tr,
            bank_emb=z_tr,
            bank_y=y_tr,
            q_pred_hint=final_hint,
            n_classes=n_classes,
            role_groups=fold_bundle.role_groups,
            stage_groups=fold_bundle.stage_groups,
            stage_weights=settings["stage_weights"],
            role_weights=settings["role_weights"],
            k_support=settings["k_support"],
            fused_weight=settings["fused_weight"],
        )
    else:
        rsup_va = _zero_proto(len(X_va), settings["emb"])
        psup_va = _zero_probs(len(X_va), n_classes)
        support_idx_va = _empty_case_indices(len(X_va))

    if final_use_counter:
        rcounter_va, pcounter_va, counter_idx_va, _ = retrieve_counter_evidence(
            q_mat=X_va,
            bank_mat=X_tr,
            bank_emb=z_tr,
            bank_y=y_tr,
            q_pred_hint=final_hint,
            n_classes=n_classes,
            role_groups=fold_bundle.role_groups,
            stage_groups=fold_bundle.stage_groups,
            stage_weights=settings["stage_weights"],
            role_weights=settings["role_weights"],
            k_counter=settings["k_counter"],
            fused_weight=settings["fused_weight"],
        )
    else:
        rcounter_va = _zero_proto(len(X_va), settings["emb"])
        pcounter_va = _zero_probs(len(X_va), n_classes)
        counter_idx_va = _empty_case_indices(len(X_va))

    if final_use_iterative:
        seed_idx_va = merge_seed_case_indices(support_idx_va, counter_idx_va)
        rrefine_va, refined_idx_va, refined_roles_va = retrieve_iterative_refinement_flexible(
            q_mat=X_va,
            bank_mat=X_tr,
            bank_emb=z_tr,
            seed_case_indices=seed_idx_va,
            role_groups=fold_bundle.role_groups,
            max_rounds=settings["max_rounds"],
            min_evidence_per_role=settings["min_evidence_per_role"],
            enable_role_completion=settings["enable_role_completion"],
        )
    else:
        rrefine_va = _zero_proto(len(X_va), settings["emb"])
        refined_idx_va = _empty_case_indices(len(X_va))
        refined_roles_va = [[] for _ in range(len(X_va))]

    probs_va_fused, probs_va_base = batch_forward_with_base_probs(
        model=model,
        X=X_va,
        rsup=rsup_va,
        rcounter=rcounter_va,
        rrefine=rrefine_va,
        psup=psup_va,
        pcounter=pcounter_va,
        use_phase=final_use_phase,
        use_counter=final_use_counter,
        use_iterative=final_use_iterative,
        batch_size=settings["batch_size"],
        device=device,
    )

    llm_meta: Dict[str, Any] = {"enabled": False}
    if bool(settings.get("llm_enabled", False)):
        print("[FINAL] LLM decision head will be called now...", flush=True)
        probs_va, llm_meta = run_llm_decision_head(
            fold_bundle=fold_bundle,
            settings=settings,
            fused_probs_val=probs_va_fused,
            base_probs_val=probs_va_base,
            support_idx_val=support_idx_va,
            counter_idx_val=counter_idx_va,
            refined_roles_val=refined_roles_va,
            rsup_val=rsup_va,
            rcounter_val=rcounter_va,
            rrefine_val=rrefine_va,
        )
    else:
        print("[FINAL] LLM disabled; using neural fused probabilities.", flush=True)
        probs_va = probs_va_fused

    print("[FINAL] collecting gate statistics...", flush=True)
    final_gate_stats = batch_collect_gate_stats(
        model=model,
        X=X_va,
        rsup=rsup_va,
        rcounter=rcounter_va,
        rrefine=rrefine_va,
        psup=psup_va,
        pcounter=pcounter_va,
        use_phase=final_use_phase,
        use_counter=final_use_counter,
        use_iterative=final_use_iterative,
        batch_size=settings["batch_size"],
        device=device,
    )

    final_meta = {
        "stage_plan": stage_plan,
        "stage_boundaries": boundaries,
        "n_stages": int(n_stages),
        "selection_starts_from_stage": stage_plan[final_stage_idx]["name"],
        "avg_refined_rounds_val": float(np.mean([len(x) for x in refined_roles_va])) if len(refined_roles_va) > 0 else 0.0,
        "example_refined_roles": refined_roles_va[:5],
        "gate_values_global_final": model.get_gate_values(),
        "gate_stats_val_final": final_gate_stats,
        "llm_head": llm_meta,
    }
    final_meta.update(best_meta)

    return probs_va, float(best_mf1), model, final_meta


# =========================================================
# Public API
# =========================================================
def run_flexible_fold(
    fold_bundle: FoldDataBundle,
    cfg: Dict[str, Any],
    device: str = "cpu",
) -> Dict[str, Any]:
    switches = parse_module_switches(cfg)
    probs_val, best_macro_f1, model, refine_meta = train_one_fold_flexible(
        fold_bundle=fold_bundle,
        cfg=cfg,
        device=device,
    )

    out = {
        "probs_val": probs_val,
        "best_macro_f1": float(best_macro_f1),
        "model": model,
        "module_name": "cervirag_full_llm",
        "module_meta": {
            "used_feature_dim": int(fold_bundle.X_train.shape[1]),
            "n_train": int(len(fold_bundle.y_train)),
            "n_val": int(len(fold_bundle.y_val)),
            "role_group_sizes": {k: len(v) for k, v in fold_bundle.role_groups.items()},
            "stage_group_sizes": {k: len(v) for k, v in fold_bundle.stage_groups.items()},
            "refine_meta": refine_meta,
        },
        "ablation_tag": make_ablation_tag_from_switches(switches),
        "active_modules": {
            "phase": bool(switches["enable_phase"]),
            "counter": bool(switches["enable_counter"]),
            "iterative": bool(switches["enable_iterative"]),
        },
    }
    return out