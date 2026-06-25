# -*- coding: utf-8 -*-
"""
run_cervirag_full_llm.py

Entry script for CerviRAG with the full LLM decision layer.

This script:
1. Loads the YAML configuration file;
2. Reads structured case data and feature metadata;
3. Performs stratified cross-validation;
4. Runs CerviRAG retrieval and model training;
5. Calls the LLM decision layer when enabled;
6. Saves local evaluation artifacts to the output directory.

Example:
python -m src.run_cervirag_full_llm --config configs/cervirag_config.example.yaml --outdir outputs/CerviRAG_Run
"""

from __future__ import annotations

import argparse
import copy
import http.client
import json
import os
import random
import time
import urllib.error
import urllib.request
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedKFold

try:
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except Exception:
    pass
warnings.filterwarnings("ignore", message=".*DataFrame is highly fragmented.*")

from src.config_utils import load_config
from src.data_utils import load_case_and_meta, prepare_fold_data, summarize_meta
from src.eval_utils import save_all_eval_artifacts

# Import the CerviRAG module with the full LLM decision layer.
# This public entry script does not depend on comparative-experiment modules.
import src.rag_flexible_module_full_llm as rag_module


# =========================================================
# LLM interface helper for the full LLM decision layer
# =========================================================
def _call_openai_compatible_api(messages: List[Dict[str, str]], settings: Dict[str, Any]) -> str:
    """
    Robust OpenAI-compatible API caller.

    The function supports common chat-completions and responses-style
    interfaces. It does not print API keys, private endpoints, or specific
    model names.
    """
    api_key = str(settings.get("llm_api_key", "")).strip()
    if len(api_key) == 0:
        api_key = os.getenv(settings["llm_api_key_env"], "").strip()
    if len(api_key) == 0:
        raise RuntimeError(
            f"Missing API key. Put it in llm_head.api_key in the yaml config "
            f"or set environment variable: {settings['llm_api_key_env']}"
        )

    base_url = str(settings["llm_base_url"]).rstrip("/")
    api_mode = str(settings["llm_api_mode"]).strip()
    max_retries = int(settings.get("llm_max_retries", 5))
    retry_sleep = float(settings.get("llm_retry_sleep", 3.0))
    timeout_seconds = int(settings["llm_timeout_seconds"])

    def _extract_text_from_json_obj(data: Dict[str, Any], raw: str, mode: str) -> str:
        if mode == "responses":
            if isinstance(data.get("output_text"), str) and len(data["output_text"].strip()) > 0:
                return data["output_text"]

            output_items = data.get("output", [])
            if isinstance(output_items, list):
                for item in output_items:
                    if not isinstance(item, dict):
                        continue
                    content_items = item.get("content", [])
                    if isinstance(content_items, list):
                        for content in content_items:
                            if isinstance(content, dict):
                                text = content.get("text")
                                if isinstance(text, str) and len(text.strip()) > 0:
                                    return text

            raise RuntimeError("Cannot parse LLM response text from responses API")

        choices = data.get("choices", [])
        if not isinstance(choices, list) or len(choices) == 0:
            raise RuntimeError("No choices in chat completion response")

        msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = msg.get("content", "") if isinstance(msg, dict) else ""

        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    txt = item.get("text") or item.get("content")
                    if isinstance(txt, str):
                        parts.append(txt)
            content = "".join(parts)

        if not isinstance(content, str) or len(content.strip()) == 0:
            raise RuntimeError("Empty content in chat completion response")

        return content

    def _extract_text_from_sse(raw: str) -> Tuple[Optional[str], int, str]:
        """
        Parse Server-Sent Events:
            data: {...}
            data: [DONE]
        """
        texts: List[str] = []
        parsed_chunks = 0
        last_chunk_head = ""

        for line in raw.splitlines():
            line = line.strip()
            if not line or not line.startswith("data:"):
                continue

            payload = line[len("data:"):].strip()
            if not payload or payload == "[DONE]":
                continue

            last_chunk_head = payload[:1000]

            try:
                obj = json.loads(payload)
            except Exception:
                continue

            parsed_chunks += 1

            if isinstance(obj.get("output_text"), str) and obj["output_text"].strip():
                texts.append(obj["output_text"])

            output_items = obj.get("output", [])
            if isinstance(output_items, list):
                for item in output_items:
                    if not isinstance(item, dict):
                        continue
                    content_items = item.get("content", [])
                    if isinstance(content_items, list):
                        for content in content_items:
                            if isinstance(content, dict):
                                txt = content.get("text")
                                if isinstance(txt, str) and txt.strip():
                                    texts.append(txt)

            choices = obj.get("choices", [])
            if isinstance(choices, list):
                for ch in choices:
                    if not isinstance(ch, dict):
                        continue

                    delta = ch.get("delta", {})
                    if isinstance(delta, dict):
                        txt = delta.get("content")
                        if isinstance(txt, str) and txt:
                            texts.append(txt)

                    msg = ch.get("message", {})
                    if isinstance(msg, dict):
                        content = msg.get("content")
                        if isinstance(content, str) and content.strip():
                            texts.append(content)

        text = "".join(texts).strip()
        if text:
            return text, parsed_chunks, last_chunk_head
        return None, parsed_chunks, last_chunk_head

    def _make_requests() -> List[Tuple[str, str, Dict[str, Any]]]:
        if api_mode == "responses":
            url = f"{base_url}/responses"
            payload = {
                "model": settings["llm_model"],
                "input": messages,
                "temperature": settings["llm_temperature"],
                "max_output_tokens": settings["llm_max_output_tokens"],
                "text": {"format": {"type": "json_object"}},
                "stream": False,
            }
            return [("responses_json_no_stream", url, payload)]

        url = f"{base_url}/chat/completions"

        payload_json = {
            "model": settings["llm_model"],
            "messages": messages,
            "temperature": settings["llm_temperature"],
            "max_tokens": settings["llm_max_output_tokens"],
            "response_format": {"type": "json_object"},
            "stream": False,
        }

        payload_plain_no_stream = {
            "model": settings["llm_model"],
            "messages": messages,
            "temperature": settings["llm_temperature"],
            "max_tokens": settings["llm_max_output_tokens"],
            "stream": False,
        }

        payload_plain_default = {
            "model": settings["llm_model"],
            "messages": messages,
            "temperature": settings["llm_temperature"],
            "max_tokens": settings["llm_max_output_tokens"],
        }

        return [
            ("chat_json_no_stream", url, payload_json),
            ("chat_plain_no_stream", url, payload_plain_no_stream),
            ("chat_plain_default", url, payload_plain_default),
        ]

    request_variants = _make_requests()
    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        for variant_name, url, payload in request_variants:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "Connection": "close",
                    "Accept": "application/json",
                },
                method="POST",
            )

            try:
                print(
                    f"[LLM API] attempt={attempt}/{max_retries} | variant={variant_name} | "
                    f"api_mode={api_mode} | request_body_bytes={len(body)}",
                    flush=True,
                )

                with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                    status_code = getattr(resp, "status", None)
                    headers_text = str(getattr(resp, "headers", ""))
                    raw = resp.read().decode("utf-8", errors="replace")

                if not raw.strip():
                    raise RuntimeError(
                        "LLM API returned empty or whitespace response body | "
                        f"status={status_code} | variant={variant_name}"
                    )

                raw_lstrip = raw.lstrip()

                if raw_lstrip.startswith("data:") or "\ndata:" in raw:
                    sse_text, parsed_chunks, last_chunk_head = _extract_text_from_sse(raw)
                    if isinstance(sse_text, str) and sse_text.strip():
                        return sse_text

                    raise RuntimeError(
                        "LLM API returned SSE/chunk response but no assistant content was found | "
                        f"variant={variant_name} | parsed_chunks={parsed_chunks} | "
                        f"last_chunk_head={last_chunk_head[:300]!r}"
                    )

                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as e:
                    raise RuntimeError(
                        "LLM API returned non-JSON response | "
                        f"status={status_code} | variant={variant_name} | "
                        f"json_error={repr(e)}"
                    ) from e

                return _extract_text_from_json_obj(data=data, raw=raw, mode=api_mode)

            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(
                    f"LLM HTTPError {e.code} on attempt {attempt}/{max_retries}, "
                    f"variant={variant_name}: {detail[:2000]}"
                )

                if e.code in (401, 403):
                    raise last_err from e

                if e.code == 400 and variant_name != request_variants[-1][0]:
                    continue

                if e.code == 400:
                    raise last_err from e

            except (urllib.error.URLError, http.client.RemoteDisconnected, TimeoutError, ConnectionResetError) as e:
                last_err = RuntimeError(
                    f"LLM connection error on attempt {attempt}/{max_retries}, "
                    f"variant={variant_name}: {repr(e)}"
                )

            except Exception as e:
                last_err = RuntimeError(
                    f"LLM unexpected error on attempt {attempt}/{max_retries}, "
                    f"variant={variant_name}: {repr(e)}"
                )

            print(
                f"[LLM RETRY-VARIANT] attempt={attempt}/{max_retries}, "
                f"variant={variant_name}, error={last_err}",
                flush=True,
            )

        if attempt < max_retries:
            wait = retry_sleep * attempt
            print(
                f"[LLM RETRY] attempt={attempt}/{max_retries}, wait={wait:.1f}s, error={last_err}",
                flush=True,
            )
            time.sleep(wait)

    if last_err is not None:
        raise RuntimeError(f"LLM request failed after retries: {repr(last_err)}") from last_err

    raise RuntimeError("LLM request failed without explicit error")


def _run_llm_decision_head(
    fold_bundle,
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

    feature_names = rag_module._feature_names_from_bundle(fold_bundle, X_va.shape[1])
    class_names = rag_module._class_names(settings, n_classes)

    llm_probs = np.asarray(fused_probs_val, dtype=np.float32).copy()
    raw_outputs: List[Dict[str, Any]] = []
    fallback_count = 0

    max_support = int(settings["llm_max_support_examples"])
    max_counter = int(settings["llm_max_counter_examples"])
    call_indices = rag_module._select_llm_indices(fused_probs_val=fused_probs_val, settings=settings)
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
            support_examples.append(rag_module._serialize_case_example(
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
            counter_examples.append(rag_module._serialize_case_example(
                x=X_tr[idx],
                y=int(y_tr[idx]),
                feature_names=feature_names,
                class_names=class_names,
                role_groups=fold_bundle.role_groups,
                stage_groups=fold_bundle.stage_groups,
                max_features_per_section=int(settings["llm_max_features_per_section"]),
                title=f"CounterCase#{rank}",
            ))

        messages = rag_module._build_llm_messages(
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
            probs_i, meta_i = rag_module._parse_llm_json(raw_text, n_classes=n_classes)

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
            err_text = str(e)
            err_repr = repr(e)

            print(
                f"[LLM] fallback sample {call_counter}/{total_calls} | "
                f"val_index={i} | error={err_text}",
                flush=True,
            )

            api_level_error_keywords = [
                "LLM API returned empty",
                "LLM API returned non-JSON",
                "LLM API returned SSE/chunk",
                "LLM HTTPError",
                "LLM connection error",
                "LLM request failed after retries",
                "RemoteDisconnected",
                "ConnectionResetError",
                "URLError",
                "TimeoutError",
                "JSONDecodeError",
                "empty or whitespace response body",
                "non-JSON response",
                "SSE/chunk response",
                "No choices in chat completion response",
                "Empty content in chat completion response",
            ]

            is_api_level_error = any((k in err_text) or (k in err_repr) for k in api_level_error_keywords)

            llm_probs[i] = fused_probs_val[i]

            if bool(settings.get("llm_save_raw_outputs", False)):
                raw_outputs.append({
                    "sample_idx": i,
                    "error": err_text,
                    "error_repr": err_repr,
                    "messages": messages,
                    "fallback": "fused_probs",
                    "is_api_level_error": bool(is_api_level_error),
                })

            if bool(settings.get("llm_strict_mode", False)) and not is_api_level_error:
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


def apply_llm_patch() -> None:
    """Use the public, robust LLM transport and decision-head functions."""
    rag_module._call_openai_compatible_api = _call_openai_compatible_api
    rag_module.run_llm_decision_head = _run_llm_decision_head


# Apply the LLM interface replacement before exposing runner aliases.
apply_llm_patch()

run_flexible_fold = rag_module.run_flexible_fold
parse_module_switches = rag_module.parse_module_switches
make_ablation_tag_from_switches = rag_module.make_ablation_tag_from_switches


# =========================================================
# Basic utils
# =========================================================
def log(msg: str):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def mask_secret_config(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Remove local LLM provider details before saving config_used.yaml."""
    safe = copy.deepcopy(obj)
    llm_head = safe.get("llm_head")
    if isinstance(llm_head, dict):
        for key in ["api_key", "base_url", "model", "provider", "api_key_env"]:
            if llm_head.get(key):
                llm_head[key] = "***REDACTED***"
    return safe


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_yaml(obj: Dict[str, Any], path: str):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


# =========================================================
# Unified runner
# =========================================================
def run_cervirag_fold(
    fold_bundle,
    cfg: Dict[str, Any],
    device: str = "cpu",
) -> Dict[str, Any]:
    return run_flexible_fold(
        fold_bundle=fold_bundle,
        cfg=cfg,
        device=device,
    )


# =========================================================
# Main
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="outputs/CerviRAG_Run")
    args = parser.parse_args()

    t0 = time.time()
    log(f"[START] config={args.config}")
    log(f"[START] outdir={args.outdir}")

    cfg = load_config(args.config)
    ensure_dir(args.outdir)
    save_yaml(mask_secret_config(cfg), os.path.join(args.outdir, "config_used.yaml"))

    seed = int(cfg["seed"])
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[ENV] device={device}, seed={seed}")

    switches = parse_module_switches(cfg)
    module_tag = make_ablation_tag_from_switches(switches)

    log("[CONFIG] active switches: "
        f"phase={switches['enable_phase']}, counter={switches['enable_counter']}, "
        f"iterative={switches['enable_iterative']}, tag={module_tag}")

    llm_cfg = cfg.get("llm_head", {})
    log("[CONFIG] llm_head: "
        f"enabled={bool(llm_cfg.get('enabled', False))}, "
        f"api_mode={llm_cfg.get('api_mode', 'chat_completions')}, "
        f"call_mode={llm_cfg.get('call_mode', 'full')}")

    log("[DATA] loading case table and feature metadata...")
    case_df, meta_info = load_case_and_meta(
        cfg["data"]["rag_case_table"],
        cfg["data"]["rag_feature_meta"],
    )
    y = case_df[meta_info.target_col].to_numpy(dtype=np.int64)
    n_classes = int(np.max(y) + 1)

    log(f"[DATA] case_df shape={case_df.shape}, target_col={meta_info.target_col}, n_classes={n_classes}")

    folds = int(cfg["train"]["folds"])
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    oof_probs = np.zeros((len(y), n_classes), dtype=np.float32)
    fold_info: List[Dict[str, Any]] = []
    log(f"[CV] stratified {folds}-fold OOF evaluation started")

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
        fold_t0 = time.time()
        log(f"[Fold {fold}/{folds}] START | train={len(train_idx)} val={len(val_idx)}")
        log(f"[Fold {fold}/{folds}] preparing fold data...")

        fold_bundle = prepare_fold_data(case_df, meta_info, train_idx, val_idx)

        log(f"[Fold {fold}/{folds}] training + retrieval + LLM inference started...")
        result = run_cervirag_fold(
            fold_bundle=fold_bundle,
            cfg=cfg,
            device=device,
        )

        probs_val = result["probs_val"]
        best_macro_f1 = result["best_macro_f1"]
        model = result["model"]

        oof_probs[val_idx] = probs_val

        if cfg["output"]["save_fold_models"]:
            torch.save(model.state_dict(), os.path.join(args.outdir, f"fold_{fold}.pt"))

        fold_info.append({
            "fold": fold,
            "best_macro_f1": float(best_macro_f1),
            "module_name": result["module_name"],
            "module_meta": result["module_meta"],
            "module_tag": result.get("ablation_tag", module_tag),
            "active_modules": result.get("active_modules", switches),
        })

        log(f"[Fold {fold}/{folds}] DONE | best_macro_f1={best_macro_f1:.6f} | elapsed={(time.time() - fold_t0) / 60:.2f} min")

    metrics = save_all_eval_artifacts(
        out_dir=args.outdir,
        y_true=y,
        probs=oof_probs,
        extra_meta={
            "task": "cervical_brachytherapy_rag",
            "module_tag": module_tag,
            "active_modules": switches,
            "meta_summary": summarize_meta(meta_info),
            "folds": fold_info,
            "config_path": args.config,
            "n_samples": int(len(y)),
            "n_classes": int(n_classes),
        },
        save_probs_name="oof_probs.npy",
        save_y_name="oof_y.npy",
        report_name="eval_report.txt",
        meta_name="eval_meta.json",
    )

    log("[DONE] All folds finished")
    log(f"[RESULT] accuracy={metrics['accuracy']:.6f}")
    log(f"[RESULT] macro_f1={metrics['macro_f1']:.6f}")
    log(f"[SAVE] saved to={args.outdir}")
    log(f"[TIME] total elapsed={(time.time() - t0) / 60:.2f} min")


if __name__ == "__main__":
    main()
