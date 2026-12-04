# backend/evaluation.py
"""
Evaluation metrics module for LawBot 2.0.
Exposes both historical LegalBERT report metrics (evaluation_report.txt) and
Phase 2 multi-approach benchmark comparison (data/evaluation_results.json).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

MODEL_PATH = Path(__file__).resolve().parent.parent
REPORT_PATH = MODEL_PATH / "evaluation_report.txt"
RESULTS_JSON = MODEL_PATH / "data" / "evaluation_results.json"


def _number(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    if not match:
        return None
    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return None


def _as_int(value: float | None) -> int | None:
    return int(value) if value is not None else None


def _parse_report() -> dict[str, Any] | None:
    if not REPORT_PATH.exists():
        return None

    text = REPORT_PATH.read_text(encoding="utf-8")
    accuracy = _number(r"^Accuracy:\s*([0-9.]+)", text)
    if accuracy is None:
        return None

    top_1 = _number(r"^Top-1 Accuracy:\s*([0-9.]+)", text)
    top_3 = _number(r"^Top-3 Accuracy:\s*([0-9.]+)", text)
    top_5 = _number(r"^Top-5 Accuracy:\s*([0-9.]+)", text)

    return {
        "dataset_size": _as_int(_number(r"^Total dataset size:\s*([0-9]+)", text)),
        "test_size": _as_int(
            _number(r"^Test dataset size[^:]*:\s*([0-9]+)", text)
        ),
        "accuracy": accuracy,
        "precision": _number(r"^Precision[^:]*:\s*([0-9.]+)", text),
        "recall": _number(r"^Recall[^:]*:\s*([0-9.]+)", text),
        "f1_score": _number(r"^F1-score[^:]*:\s*([0-9.]+)", text),
        "top_1_accuracy": top_1,
        "top_3_accuracy": top_3,
        "top_5_accuracy": top_5,
        "top_k_accuracy": top_3,
        "avg_inference_ms": _number(
            r"^Avg Inference Time per Query:\s*([0-9.]+)\s*ms", text
        ),
    }


def _load_results() -> dict[str, Any] | None:
    if not RESULTS_JSON.exists():
        return None
    try:
        payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
        return value if 0.0 <= value <= 1.0 else default
    except (TypeError, ValueError):
        return default


def get_evaluation_data(runtime_status: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return model metadata, historical report, and live Phase 2 benchmark comparison."""
    report = _parse_report()
    phase2 = _load_results()

    retrieval: dict[str, Any] = {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1_score": None,
        "top_1_accuracy": None,
        "top_3_accuracy": None,
        "top_5_accuracy": None,
        "top_k_accuracy": None,
        "avg_inference_ms": None,
        "test_size": None,
        "status": "not_available",
        "source": None,
    }

    if report:
        retrieval.update({key: value for key, value in report.items() if value is not None})
        retrieval["status"] = "complete"
        retrieval["source"] = REPORT_PATH.name

    # If phase2 results are present without a legacy report, map top-level summary safely
    if phase2 and isinstance(phase2.get("approaches"), dict) and not report:
        hybrid = phase2["approaches"].get("hybrid", {})
        if hybrid.get("status") == "evaluated":
            retrieval.update({
                "accuracy": hybrid.get("top_1_accuracy"),
                "precision": hybrid.get("precision_at_5"),
                "recall": hybrid.get("recall_at_5"),
                "top_1_accuracy": hybrid.get("top_1_accuracy"),
                "top_5_accuracy": hybrid.get("recall_at_5"),
                "top_k_accuracy": hybrid.get("ndcg_at_5"),
                "avg_inference_ms": hybrid.get("avg_latency_ms"),
                "test_size": phase2.get("total_benchmark_queries"),
                "status": "complete",
                "source": RESULTS_JSON.name,
            })

    active_model = (runtime_status or {}).get("active_model") or (phase2 or {}).get("active_neural_model")
    is_legalbert = (runtime_status or {}).get("is_fine_tuned_legalbert", False)

    return {
        "model_info": {
            "base_model": "nlpaueb/legal-bert-base-uncased",
            "model_type": "SentenceTransformer",
            "embedding_dimension": 768,
            "max_sequence_length": 512,
            "similarity_function": "Cosine Similarity",
            "pooling_mode": "Mean Tokens",
            "architecture": "BertModel + Pooling",
            "fine_tuned": True,
            "runtime_active_model": active_model,
            "runtime_is_fine_tuned_legalbert": is_legalbert,
            "runtime_model_source": (runtime_status or {}).get("model_source"),
            "runtime_embedding_dimension": (runtime_status or {}).get("embedding_dimension"),
        },
        "training_details": {
            "dataset_size": 23481,
            "training_epochs": 6,
            "batch_size": 8,
            "loss_function": "MultipleNegativesRankingLoss",
            "optimizer": "AdamW (fused)",
            "learning_rate": 5e-05,
            "seed": 42,
            "framework_versions": {
                "python": "3.12.12",
                "sentence_transformers": "5.1.2",
                "transformers": "4.57.1",
                "pytorch": "2.8.0+cu126",
            },
        },
        "training_metrics": [
            {"epoch": 0.17, "step": 500, "loss": 0.3705},
            {"epoch": 0.34, "step": 1000, "loss": 0.1711},
            {"epoch": 0.51, "step": 1500, "loss": 0.1441},
            {"epoch": 0.68, "step": 2000, "loss": 0.1351},
            {"epoch": 0.85, "step": 2500, "loss": 0.1306},
            {"epoch": 1.02, "step": 3000, "loss": 0.1208},
            {"epoch": 1.19, "step": 3500, "loss": 0.1275},
            {"epoch": 1.36, "step": 4000, "loss": 0.1180},
            {"epoch": 1.53, "step": 4500, "loss": 0.1245},
            {"epoch": 1.70, "step": 5000, "loss": 0.1281},
            {"epoch": 1.87, "step": 5500, "loss": 0.1376},
            {"epoch": 2.04, "step": 6000, "loss": 0.1109},
            {"epoch": 2.21, "step": 6500, "loss": 0.1236},
            {"epoch": 2.38, "step": 7000, "loss": 0.1212},
            {"epoch": 2.55, "step": 7500, "loss": 0.1255},
            {"epoch": 2.72, "step": 8000, "loss": 0.1196},
            {"epoch": 2.90, "step": 8500, "loss": 0.1179},
            {"epoch": 3.07, "step": 9000, "loss": 0.1179},
            {"epoch": 3.24, "step": 9500, "loss": 0.1251},
            {"epoch": 3.41, "step": 10000, "loss": 0.1188},
            {"epoch": 3.58, "step": 10500, "loss": 0.1151},
            {"epoch": 3.75, "step": 11000, "loss": 0.1186},
            {"epoch": 3.92, "step": 11500, "loss": 0.1103},
            {"epoch": 4.09, "step": 12000, "loss": 0.1182},
            {"epoch": 4.26, "step": 12500, "loss": 0.1156},
            {"epoch": 4.43, "step": 13000, "loss": 0.1150},
            {"epoch": 4.60, "step": 13500, "loss": 0.1258},
            {"epoch": 4.77, "step": 14000, "loss": 0.1164},
            {"epoch": 4.94, "step": 14500, "loss": 0.1182},
            {"epoch": 5.11, "step": 15000, "loss": 0.1162},
            {"epoch": 5.28, "step": 15500, "loss": 0.1133},
            {"epoch": 5.45, "step": 16000, "loss": 0.1183},
            {"epoch": 5.62, "step": 16500, "loss": 0.1133},
            {"epoch": 5.79, "step": 17000, "loss": 0.1142},
            {"epoch": 5.96, "step": 17500, "loss": 0.1161},
        ],
        "system_config": {
            "llm": os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
            "retrieval_method": "Hybrid RRF (Semantic + BM25 + Fact-Pattern Bridge)",
            "min_relevance_score": _env_float("MIN_RELEVANCE_SCORE", 0.35),
            "top_k": _env_int("TOP_K", 5),
            "rag_pipeline": "IPC + BNS 2023 Hybrid RAG",
            "active_embedding_model": active_model or "TF-IDF Fallback",
            "legalbert_active": is_legalbert,
        },
        "evaluation_metrics": {
            "retrieval": retrieval,
            "phase2_benchmark": phase2,
            "document_analysis": {
                "rouge_score": None,
                "clause_precision": None,
                "clause_recall": None,
                "status": "not_evaluated",
                "message": (
                    "Document-analysis metrics require a labelled contract/clause "
                    "dataset that is not included in this build."
                ),
            },
        },
    }
