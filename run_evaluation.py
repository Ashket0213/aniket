"""Generate LawBot 2.0 Phase 2 retrieval benchmark metrics and comparison charts.

Run from the repository root:

    python run_evaluation.py

Evaluates available retrieval approaches (MiniLM semantic, fine-tuned LegalBERT
when weights exist, BM25 keyword, and Hybrid RRF) over the held-out
`data/evaluation_benchmark.json` dataset and writes `data/evaluation_results.json`
plus `retrieval_comparison_chart.png`.
"""

from __future__ import annotations

import argparse
from backend.eval_framework import run_benchmark_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LawBot 2.0 Phase 2 evaluation benchmark")
    parser.add_argument("--no-chart", action="store_true", help="Skip matplotlib chart generation")
    args = parser.parse_args()

    payload = run_benchmark_evaluation(save_chart=not args.no_chart)

    print("\n=== LawBot 2.0 Phase 2 Evaluation Results ===")
    print(f"Benchmark dataset : {payload['benchmark_dataset']} ({payload['total_benchmark_queries']} queries)")
    print(f"Provisions indexed: {payload['total_provisions_indexed']} (IPC + BNS 2023)")
    print(f"Active neural     : {payload['active_neural_model']} (source={payload['model_source']}, legalbert={payload['is_fine_tuned_legalbert']})")
    print(f"Index load/build  : {payload['index_generation_and_load_ms']} ms | Memory RSS: {payload['memory_rss_mb']} MB\n")

    for name in ("minilm", "legalbert", "bm25", "hybrid"):
        entry = payload["approaches"].get(name, {})
        if entry.get("status") != "evaluated":
            print(f"[{name.upper():9}] status={entry.get('status')} — {entry.get('message')}")
            continue
        print(
            f"[{name.upper():9}] P@5={entry['precision_at_5']:.4f} | "
            f"R@5={entry['recall_at_5']:.4f} | MRR={entry['mrr']:.4f} | "
            f"nDCG@5={entry['ndcg_at_5']:.4f} | Top1={entry['top_1_accuracy']:.4f} | "
            f"NegRej={entry['negative_rejection_rate']:.4f} | "
            f"Latency={entry['avg_latency_ms']:.2f} ms/q"
        )
    print(f"\nSaved results -> data/evaluation_results.json (chart={payload['comparison_chart_generated']})")


if __name__ == "__main__":
    main()
