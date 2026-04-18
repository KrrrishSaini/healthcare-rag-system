"""
Main Entry Point for the Healthcare RAG System
Provides CLI interface for ingestion, querying, and evaluation.
"""

import os
import sys
import argparse
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import RAGConfig, get_config_A, get_config_B, get_config_C
from pipeline.rag_pipeline import RAGPipeline
from evaluation.evaluator import RAGEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Healthcare RAG System - Domain-Specific Question Answering"
    )
    parser.add_argument(
        "command",
        choices=["ingest", "query", "evaluate", "compare", "interactive", "info"],
        help="Command to execute",
    )
    parser.add_argument(
        "--config",
        choices=["A", "B", "C", "default"],
        default="A",
        help="Configuration to use (default: A)",
    )
    parser.add_argument(
        "--question", "-q",
        type=str,
        help="Question to ask (for 'query' command)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing documents to ingest",
    )

    args = parser.parse_args()

    # Select configuration
    config_map = {
        "A": get_config_A,
        "B": get_config_B,
        "C": get_config_C,
        "default": RAGConfig,
    }
    config = config_map[args.config]()
    print(f"\nUsing Configuration: {args.config}")
    print(f"  Chunking: {config.chunking.strategy} (size={config.chunking.chunk_size})")
    print(f"  Embedding: {config.embedding.model_name}")
    print(f"  Vector Store: {config.vectorstore.store_type}")
    print(f"  LLM: {config.llm.model_name}")
    print()

    # Initialize pipeline
    pipeline = RAGPipeline(config)

    if args.command == "ingest":
        data_dir = args.data_dir or config.data_directory
        print(f"Ingesting documents from: {data_dir}")
        num_chunks = pipeline.ingest_documents(data_dir)
        print(f"\nDone! Created and indexed {num_chunks} chunks.")

    elif args.command == "query":
        if not args.question:
            print("Error: --question/-q is required for 'query' command")
            sys.exit(1)

        print(f"Question: {args.question}\n")
        result = pipeline.query(args.question)

        print(f"Answer: {result['answer']}\n")
        print("Sources:")
        for src in result["sources"]:
            print(f"  [{src['rank']}] {src['source']} (score: {src['score']})")
        print(f"\nTimings: {result['timings']}")

    elif args.command == "evaluate":
        print("Running evaluation on benchmark questions...\n")
        evaluator = RAGEvaluator(pipeline)
        results = evaluator.evaluate(verbose=True)
        print(f"\nOverall Score Summary:")
        for key, value in results["aggregated"].items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")

    elif args.command == "compare":
        from compare_configs import run_comparison
        configs = ["A", "B"]
        print(f"Comparing configurations: {configs}")
        run_comparison(configs)

    elif args.command == "interactive":
        run_interactive(pipeline)

    elif args.command == "info":
        info = pipeline.get_pipeline_info()
        print("Pipeline Information:")
        for component, details in info.items():
            if isinstance(details, dict):
                print(f"\n  {component}:")
                for k, v in details.items():
                    print(f"    {k}: {v}")
            else:
                print(f"  {component}: {details}")


def run_interactive(pipeline):
    """Run interactive Q&A session."""
    print("=" * 60)
    print("Healthcare RAG System - Interactive Mode")
    print("=" * 60)
    print("Type your questions below. Commands:")
    print("  'quit' or 'exit' - Exit the session")
    print("  'sources'        - Show sources from last query")
    print("  'info'           - Show pipeline info")
    print("=" * 60)

    last_result = None

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        if question.lower() == "sources" and last_result:
            print("\nSources from last query:")
            for src in last_result["sources"]:
                print(f"  [{src['rank']}] {src['source']} (score: {src['score']})")
                print(f"       {src['preview']}")
            continue

        if question.lower() == "info":
            info = pipeline.get_pipeline_info()
            for k, v in info.items():
                print(f"  {k}: {v}")
            continue

        # Query the pipeline
        last_result = pipeline.query(question)

        print(f"\nAssistant: {last_result['answer']}")
        print(f"\n  [Retrieved {len(last_result['sources'])} sources | "
              f"Retrieval: {last_result['timings'].get('retrieval_seconds', 0):.2f}s | "
              f"Generation: {last_result['timings'].get('generation_seconds', 0):.2f}s]")


if __name__ == "__main__":
    main()
