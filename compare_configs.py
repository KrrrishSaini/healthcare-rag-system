"""
Configuration Comparison Script
Runs the RAG pipeline with multiple configurations and compares results.
Generates a comparative evaluation table.
"""

import os
import sys
import json
import time
import logging
from tabulate import tabulate

from config.config import get_config_A, get_config_B, get_config_C
from pipeline.rag_pipeline import RAGPipeline
from evaluation.evaluator import RAGEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_comparison(config_names=None):
    """
    Run and compare multiple RAG configurations.

    Args:
        config_names: List of config names to compare. Default: ["A", "B"].
                     Options: "A", "B", "C"
    """
    if config_names is None:
        config_names = ["A", "B"]

    configs = {
        "A": get_config_A,
        "B": get_config_B,
        "C": get_config_C,
    }

    results = {}

    for name in config_names:
        if name not in configs:
            print(f"Unknown config: {name}. Skipping.")
            continue

        print(f"\n{'#'*70}")
        print(f"# RUNNING CONFIGURATION {name}")
        print(f"{'#'*70}")

        config = configs[name]()

        # Print configuration details
        print(f"\nConfiguration Details:")
        print(f"  Chunking: {config.chunking.strategy} (size={config.chunking.chunk_size})")
        print(f"  Embedding: {config.embedding.model_name} ({config.embedding.embedding_dimension}-dim)")
        print(f"  Vector Store: {config.vectorstore.store_type}")
        print(f"  Retriever: top_k={config.retriever.top_k}, rerank={config.retriever.rerank}")
        print(f"  LLM: {config.llm.model_name}")

        # Build and run pipeline
        pipeline = RAGPipeline(config)

        print(f"\nIngesting documents...")
        start = time.time()
        num_chunks = pipeline.ingest_documents()
        ingest_time = time.time() - start
        print(f"Ingested {num_chunks} chunks in {ingest_time:.2f}s")

        # Evaluate
        print(f"\nRunning evaluation...")
        evaluator = RAGEvaluator(pipeline)
        eval_results = evaluator.evaluate(verbose=True)

        results[name] = {
            "config": {
                "chunking_strategy": config.chunking.strategy,
                "chunk_size": config.chunking.chunk_size,
                "embedding_model": config.embedding.model_name,
                "embedding_dim": config.embedding.embedding_dimension,
                "vector_store": config.vectorstore.store_type,
                "top_k": config.retriever.top_k,
                "rerank": config.retriever.rerank,
                "llm": config.llm.model_name,
            },
            "num_chunks": num_chunks,
            "ingest_time": ingest_time,
            "metrics": eval_results["aggregated"],
        }

    # Print comparison table
    if len(results) >= 2:
        print_comparison_table(results)
        save_results(results)

    return results


def print_comparison_table(results):
    """Print a formatted comparison table."""
    print(f"\n{'='*80}")
    print("COMPARATIVE EVALUATION RESULTS")
    print(f"{'='*80}\n")

    # Configuration comparison
    config_table = []
    for name, data in results.items():
        config_table.append([
            f"Config {name}",
            data["config"]["chunking_strategy"],
            data["config"]["chunk_size"],
            data["config"]["embedding_model"].split("/")[-1],
            data["config"]["embedding_dim"],
            data["config"]["vector_store"],
            data["config"]["llm"].split("/")[-1],
        ])

    print("System Configurations:")
    print(tabulate(
        config_table,
        headers=["Config", "Chunking", "Chunk Size", "Embedding", "Dim", "VectorDB", "LLM"],
        tablefmt="grid",
    ))

    # Metrics comparison
    print(f"\nPerformance Metrics:")
    metric_table = []
    for name, data in results.items():
        m = data["metrics"]
        metric_table.append([
            f"Config {name}",
            data["num_chunks"],
            f"{m['avg_retrieval_precision']:.4f}",
            f"{m['avg_context_relevance']:.4f}",
            f"{m['avg_answer_similarity']:.4f}",
            f"{m['avg_faithfulness']:.4f}",
            f"{m['avg_rouge_l']:.4f}",
            f"{m['avg_retrieval_time']:.3f}s",
            f"{m['avg_generation_time']:.3f}s",
        ])

    print(tabulate(
        metric_table,
        headers=[
            "Config", "Chunks", "Retrieval\nPrecision", "Context\nRelevance",
            "Answer\nSimilarity", "Faithfulness", "ROUGE-L",
            "Avg Retrieval\nTime", "Avg Generation\nTime",
        ],
        tablefmt="grid",
    ))

    # Determine winner
    print(f"\nAnalysis:")
    config_names = list(results.keys())
    for metric in ["avg_retrieval_precision", "avg_context_relevance", "avg_answer_similarity", "avg_faithfulness", "avg_rouge_l"]:
        scores = {name: results[name]["metrics"][metric] for name in config_names}
        winner = max(scores, key=scores.get)
        metric_label = metric.replace("avg_", "").replace("_", " ").title()
        print(f"  Best {metric_label}: Config {winner} ({scores[winner]:.4f})")


def save_results(results, filepath="evaluation_results.json"):
    """Save evaluation results to JSON."""
    # Convert numpy types to Python types
    def convert(obj):
        if hasattr(obj, "item"):
            return obj.item()
        return obj

    serializable = {}
    for name, data in results.items():
        serializable[name] = {
            "config": data["config"],
            "num_chunks": data["num_chunks"],
            "ingest_time": data["ingest_time"],
            "metrics": {k: convert(v) for k, v in data["metrics"].items()},
        }

    with open(filepath, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {filepath}")


if __name__ == "__main__":
    configs_to_run = sys.argv[1:] if len(sys.argv) > 1 else ["A", "B"]
    run_comparison(configs_to_run)
