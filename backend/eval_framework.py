# backend/eval_framework.py
"""
Phase 2 Retrieval Evaluation Framework for LawBot 2.0.
Computes Precision@5, Recall@5, MRR, nDCG@5, negative rejection rate,
latency, index build time, and memory usage across retrieval strategies:
  A. MiniLM semantic retrieval
  B. Fine-tuned LegalBERT retrieval (only if local weights exist; never fabricated)
  C. BM25 keyword retrieval
  D. Hybrid retrieval (Semantic + BM25 + Fact-Pattern Projection + RRF)
"""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.model_loader import detect_local_weights, load_embedding_model_with_status
from backend.retrieval import HybridLegalRetriever, build_statutory_corpus

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BENCHMARK_PATH = DATA_DIR / "evaluation_benchmark.json"
RESULTS_PATH = DATA_DIR / "evaluation_results.json"
COMPARISON_CHART_PATH = ROOT / "retrieval_comparison_chart.png"


def _get_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes; Linux returns kilobytes
    if sys.platform == "darwin":
        return round(usage / (1024 * 1024), 2)
    return round(usage / 1024, 2)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 1.0
    top = retrieved[:k]
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for idx, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: list[str], graded_rel: dict[str, int | float], k: int = 5) -> float:
    if not graded_rel:
        return 1.0
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], 1):
        rel = float(graded_rel.get(doc_id, 0.0))
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1)

    ideal_rels = sorted((float(v) for v in graded_rel.values() if v > 0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_retriever_mode(
    retriever: HybridLegalRetriever,
    benchmark: list[dict[str, Any]],
    mode: str,
    top_k: int = 5,
    include_fact_patterns: bool = True,
) -> dict[str, Any]:
    """Run a single retrieval mode over the benchmark and compute IR metrics."""
    pos_p5: list[float] = []
    pos_r5: list[float] = []
    pos_mrr: list[float] = []
    pos_ndcg5: list[float] = []
    top1_hits: list[float] = []
    latencies_ms: list[float] = []
    neg_rejected: list[float] = []
    by_category: dict[str, list[float]] = {}

    w_fact = 0.9 if include_fact_patterns else 0.0

    for item in benchmark:
        query = item["query"]
        act = item.get("act", "Both")
        expected = set(item.get("expected_provisions") or [])
        graded = item.get("relevance_labels") or {p: 1 for p in expected}
        cat = item.get("category", "general")

        t0 = time.perf_counter()
        out = retriever.retrieve(
            query=query,
            top_k=top_k,
            act=act,
            mode=mode,
            fact_pattern_weight=w_fact,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        retrieved_ids = [r["doc_id"] for r in out["results"]]

        if expected:
            p5 = precision_at_k(retrieved_ids, expected, k=top_k)
            r5 = recall_at_k(retrieved_ids, expected, k=top_k)
            mrr = reciprocal_rank(retrieved_ids[:top_k], expected)
            ndcg = ndcg_at_k(retrieved_ids, graded, k=top_k)
            t1 = 1.0 if (retrieved_ids and retrieved_ids[0] in expected) else 0.0

            pos_p5.append(p5)
            pos_r5.append(r5)
            pos_mrr.append(mrr)
            pos_ndcg5.append(ndcg)
            top1_hits.append(t1)
            by_category.setdefault(cat, []).append(r5)
        else:
            rejected = 1.0 if len(retrieved_ids) == 0 else 0.0
            neg_rejected.append(rejected)
            by_category.setdefault(cat, []).append(rejected)

    avg = lambda vals: round(sum(vals) / len(vals), 4) if vals else 0.0

    return {
        "status": "evaluated",
        "mode": mode,
        "positive_queries": len(pos_p5),
        "negative_queries": len(neg_rejected),
        "precision_at_5": avg(pos_p5),
        "recall_at_5": avg(pos_r5),
        "mrr": avg(pos_mrr),
        "ndcg_at_5": avg(pos_ndcg5),
        "top_1_accuracy": avg(top1_hits),
        "negative_rejection_rate": avg(neg_rejected),
        "avg_latency_ms": round(sum(latencies_ms) / max(len(latencies_ms), 1), 2),
        "category_scores": {cat: avg(vals) for cat, vals in sorted(by_category.items())},
    }


def generate_comparison_chart(approaches: dict[str, dict[str, Any]], out_path: Path = COMPARISON_CHART_PATH) -> bool:
    """Plot Precision@5, Recall@5, MRR, and nDCG@5 across evaluated approaches."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        print(f"[eval] Skipping comparison chart ({exc}).")
        return False

    labels = []
    p5_vals, r5_vals, mrr_vals, ndcg_vals = [], [], [], []
    name_map = {
        "minilm": "MiniLM\n(Semantic)",
        "legalbert": "LegalBERT\n(Fine-Tuned)",
        "bm25": "BM25\n(Keyword)",
        "hybrid": "Hybrid\n(RRF)",
    }

    for key in ("minilm", "legalbert", "bm25", "hybrid"):
        entry = approaches.get(key, {})
        if entry.get("status") != "evaluated":
            continue
        labels.append(name_map.get(key, key))
        p5_vals.append(entry["precision_at_5"])
        r5_vals.append(entry["recall_at_5"])
        mrr_vals.append(entry["mrr"])
        ndcg_vals.append(entry["ndcg_at_5"])

    if not labels:
        return False

    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - 1.5 * width, p5_vals, width, label="Precision@5", color="#475569")
    b2 = ax.bar(x - 0.5 * width, r5_vals, width, label="Recall@5", color="#1a2744")
    b3 = ax.bar(x + 0.5 * width, mrr_vals, width, label="MRR", color="#b8860b")
    b4 = ax.bar(x + 1.5 * width, ndcg_vals, width, label="nDCG@5", color="#0f766e")

    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("LawBot 2.0 Phase 2 — Retrieval Strategy Benchmark Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper left", ncol=4)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def run_benchmark_evaluation(
    benchmark_path: Path = BENCHMARK_PATH,
    results_path: Path = RESULTS_PATH,
    save_chart: bool = True,
) -> dict[str, Any]:
    """Run full Phase 2 multi-retriever benchmark and save data/evaluation_results.json."""
    if not benchmark_path.exists():
        raise FileNotFoundError(f"Evaluation benchmark not found at {benchmark_path}")

    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    provisions = build_statutory_corpus()

    t_init0 = time.perf_counter()
    retriever = HybridLegalRetriever(provisions=provisions, load_neural_model=True)
    index_build_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

    status = retriever.model_status
    weights_found, weights_path = detect_local_weights()

    approaches: dict[str, Any] = {}

    # A. MiniLM semantic retrieval (or active fallback neural retriever)
    if status.retrieval_backend == "sentence-transformers" and not status.is_fine_tuned_legalbert:
        minilm_res = evaluate_retriever_mode(
            retriever, benchmark, mode="semantic", top_k=5, include_fact_patterns=False
        )
        minilm_res["model"] = status.active_model
        minilm_res["embedding_dimension"] = status.embedding_dimension
        approaches["minilm"] = minilm_res
    elif status.retrieval_backend == "sentence-transformers" and status.is_fine_tuned_legalbert:
        # Also evaluate MiniLM baseline separately when LegalBERT is primary
        orig_emb = os.getenv("EMBEDDING_MODEL")
        orig_lb = os.getenv("LEGALBERT_MODEL_PATH")
        approaches["minilm"] = {
            "status": "skipped_when_legalbert_active",
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "message": "Run with LEGALBERT_MODEL_PATH disabled to isolate MiniLM baseline.",
        }
    else:
        approaches["minilm"] = {
            "status": "unavailable",
            "model": None,
            "message": "Neural SentenceTransformer backend unavailable; TF-IDF active.",
        }

    # B. Fine-tuned LegalBERT retrieval (strictly non-fabricated)
    if status.is_fine_tuned_legalbert:
        lb_res = evaluate_retriever_mode(
            retriever, benchmark, mode="semantic", top_k=5, include_fact_patterns=False
        )
        lb_res["model"] = status.active_model
        lb_res["embedding_dimension"] = status.embedding_dimension
        approaches["legalbert"] = lb_res
    else:
        approaches["legalbert"] = {
            "status": "pending_weights",
            "expected_base_model": "nlpaueb/legal-bert-base-uncased",
            "expected_dimension": 768,
            "local_weights_present": weights_found,
            "local_weights_path": str(weights_path) if weights_path else None,
            "message": (
                "Fine-tuned LegalBERT weights (model.safetensors / pytorch_model.bin) are not "
                "present locally. Evaluation is pending weights; metrics are not fabricated."
            ),
        }

    # C. BM25 keyword retrieval
    bm25_res = evaluate_retriever_mode(
        retriever, benchmark, mode="bm25", top_k=5, include_fact_patterns=False
    )
    bm25_res["model"] = "BM25Okapi"
    approaches["bm25"] = bm25_res

    # D. Hybrid retrieval (Semantic + BM25 + Fact-Pattern Projection + RRF)
    hybrid_res = evaluate_retriever_mode(
        retriever, benchmark, mode="hybrid", top_k=5, include_fact_patterns=True
    )
    hybrid_res["model"] = f"{status.active_model or 'TF-IDF'} + BM25 + RRF"
    hybrid_res["is_fine_tuned_legalbert"] = status.is_fine_tuned_legalbert
    approaches["hybrid"] = hybrid_res

    chart_generated = False
    if save_chart:
        chart_generated = generate_comparison_chart(approaches)

    payload = {
        "benchmark_dataset": str(benchmark_path.relative_to(ROOT)),
        "total_benchmark_queries": len(benchmark),
        "positive_queries": sum(1 for x in benchmark if x.get("expected_provisions")),
        "negative_queries": sum(1 for x in benchmark if not x.get("expected_provisions")),
        "total_provisions_indexed": len(provisions),
        "active_neural_model": status.active_model,
        "model_source": status.model_source,
        "is_fine_tuned_legalbert": status.is_fine_tuned_legalbert,
        "embedding_dimension": status.embedding_dimension,
        "device": status.device,
        "index_generation_and_load_ms": index_build_ms,
        "memory_rss_mb": _get_rss_mb(),
        "comparison_chart_generated": chart_generated,
        "approaches": approaches,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
