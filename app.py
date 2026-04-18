"""
Gradio Web UI for the Healthcare RAG System
Fully self-contained: auto-ingests documents on startup.
Just run: python3 app.py
"""

import os
import sys
import logging
import time
import threading

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Frontend defaults: disable analytics noise and keep demo mode on unless explicitly disabled.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("RAG_DEMO_MODE", "1")
os.environ.setdefault("RAG_FAST_MODE", "1")
os.environ.setdefault("RAG_MAX_NEW_TOKENS", "96")

import gradio as gr

from config.config import RAGConfig, get_config_A, get_config_B, get_config_C
from pipeline.rag_pipeline import RAGPipeline
from evaluation.evaluator import RAGEvaluator, EVAL_DATASET

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ─── Globals ───
pipelines = {}
ingestion_status = {}
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample_docs")
DEMO_MODE_ENABLED = os.getenv("RAG_DEMO_MODE", "0").strip().lower() not in {"0", "false", "no", "off"}
FAST_MODE_ENABLED = os.getenv("RAG_FAST_MODE", "0").strip().lower() not in {"0", "false", "no", "off"}

CONFIG_MAP = {
    "Config A: Recursive + MiniLM-L6 + ChromaDB + Gemma-2-2B": get_config_A,
    "Config B: Fixed + MPNet + FAISS + Qwen-2.5-1.5B": get_config_B,
    "Config C: Semantic + MiniLM-L12 + ChromaDB + TinyLlama": get_config_C,
}
CONFIG_CHOICES = list(CONFIG_MAP.keys())


# ─── Core Functions ───

def get_or_create_pipeline(config_name: str) -> RAGPipeline:
    """Get existing pipeline or create + auto-ingest a new one."""
    if config_name in pipelines:
        return pipelines[config_name]

    config = CONFIG_MAP[config_name]()
    pipeline = RAGPipeline(config)
    pipelines[config_name] = pipeline
    return pipeline


def ensure_ingested(config_name: str) -> RAGPipeline:
    """Ensure a pipeline exists and has documents ingested."""
    pipeline = get_or_create_pipeline(config_name)
    if not pipeline._is_indexed:
        logger.info(f"Auto-ingesting documents for {config_name}...")
        pipeline.ingest_documents(DATA_DIR)
        ingestion_status[config_name] = True
        logger.info(f"Auto-ingestion complete for {config_name}")
    return pipeline


# ─── Auto-ingest Config A on startup (background) ───

def startup_ingest():
    """Pre-ingest Config A so the app is ready immediately."""
    try:
        logger.info("Startup: Pre-ingesting documents for Config A...")
        ensure_ingested(CONFIG_CHOICES[0])
        logger.info("Startup: Config A ready!")
    except Exception as e:
        logger.error(f"Startup ingestion failed: {e}")


# ─── Handler Functions ───

def ingest_documents(config_name):
    """Ingest documents into the selected pipeline."""
    try:
        pipeline = get_or_create_pipeline(config_name)
        config = CONFIG_MAP[config_name]()

        start_time = time.time()
        num_chunks = pipeline.ingest_documents(DATA_DIR)
        elapsed = time.time() - start_time
        ingestion_status[config_name] = True

        info = pipeline.get_pipeline_info()

        status = (
            f"### Ingestion Complete!\n\n"
            f"| Property | Value |\n|----------|-------|\n"
            f"| Documents Directory | `{DATA_DIR}` |\n"
            f"| Total Chunks Created | **{num_chunks}** |\n"
            f"| Time Taken | **{elapsed:.2f}s** |\n"
            f"| Chunking Strategy | {info['chunking']['strategy']} (size={info['chunking']['chunk_size']}, overlap={info['chunking']['chunk_overlap']}) |\n"
            f"| Embedding Model | `{info['embedding']['model_name']}` |\n"
            f"| Embedding Dimension | {info['embedding']['dimension']} |\n"
            f"| Vector Store | {info['vector_store']['type']} ({info['vector_store']['document_count']} chunks stored) |\n"
        )
        return status

    except Exception as e:
        logger.exception("Ingestion error")
        return f"### Error\n\n`{str(e)}`"


def ask_question(question, config_name):
    """Answer a question using the RAG pipeline."""
    if not question or not question.strip():
        return "Please enter a question.", "", ""

    try:
        pipeline = ensure_ingested(config_name)

        result = pipeline.query(question)

        answer = result["answer"]

        # Format sources
        sources_md = "### Retrieved Sources\n\n"
        if result["sources"]:
            for src in result["sources"]:
                sources_md += (
                    f"**[Rank {src['rank']}] {src['source']}** "
                    f"(relevance score: {src['score']:.4f})\n\n"
                    f"> {src['preview']}\n\n---\n\n"
                )
        else:
            sources_md += "No sources retrieved.\n"

        # Format timings
        timings = result["timings"]
        timing_text = (
            f"Retrieval: {timings.get('retrieval_seconds', 0):.3f}s | "
            f"Generation: {timings.get('generation_seconds', 0):.3f}s | "
            f"Total: {sum(timings.values()):.3f}s"
        )

        return answer, sources_md, timing_text

    except Exception as e:
        logger.exception("Query error")
        return f"Error: {str(e)}", "", ""


def run_evaluation(config_name):
    """Run evaluation on the selected pipeline."""
    try:
        pipeline = ensure_ingested(config_name)

        evaluator = RAGEvaluator(pipeline)
        results = evaluator.evaluate(verbose=False)

        agg = results["aggregated"]
        metrics_md = (
            f"### Evaluation Results for {config_name.split(':')[0]}\n\n"
            f"**{agg['num_questions']} benchmark questions evaluated**\n\n"
            f"| Metric | Score |\n|--------|-------|\n"
            f"| Retrieval Precision | **{agg['avg_retrieval_precision']:.4f}** |\n"
            f"| Context Relevance | **{agg['avg_context_relevance']:.4f}** |\n"
            f"| Answer Similarity (F1) | **{agg['avg_answer_similarity']:.4f}** |\n"
            f"| Faithfulness | **{agg['avg_faithfulness']:.4f}** |\n"
            f"| ROUGE-L | **{agg['avg_rouge_l']:.4f}** |\n"
            f"| Avg Retrieval Time | {agg['avg_retrieval_time']:.3f}s |\n"
            f"| Avg Generation Time | {agg['avg_generation_time']:.3f}s |\n"
            f"| Total Evaluation Time | {agg['total_time']:.1f}s |\n"
        )

        detail_md = "\n### Per-Question Breakdown\n\n"
        for i, r in enumerate(results["per_question"], 1):
            detail_md += (
                f"**Q{i}: {r['question']}**\n\n"
                f"| Metric | Value |\n|--------|-------|\n"
                f"| Answer Similarity | {r['answer_similarity']:.4f} |\n"
                f"| ROUGE-L | {r['rouge_l']:.4f} |\n"
                f"| Faithfulness | {r['faithfulness']:.4f} |\n"
                f"| Retrieval Precision | {r['retrieval_precision']:.4f} |\n"
                f"| Context Relevance | {r['context_relevance']:.4f} |\n\n"
                f"**Generated Answer:** {r['answer'][:300]}{'...' if len(r['answer']) > 300 else ''}\n\n"
                f"**Ground Truth:** {r['ground_truth']}\n\n---\n\n"
            )

        return metrics_md, detail_md

    except Exception as e:
        logger.exception("Evaluation error")
        return f"### Error\n\n`{str(e)}`", ""


def _resolve_compare_dataset():
    """Return an optional truncated eval dataset in fast mode."""
    limit_env = os.getenv("RAG_COMPARE_NUM_QUESTIONS", "").strip()
    if limit_env:
        try:
            limit = max(1, min(int(limit_env), len(EVAL_DATASET)))
            return EVAL_DATASET[:limit]
        except ValueError:
            pass
    if FAST_MODE_ENABLED:
        return EVAL_DATASET[:4]
    return None


def compare_configurations(config_a_name, config_b_name, progress=gr.Progress()):
    """Compare two RAG configurations side by side."""
    if config_a_name == config_b_name:
        return "Please select two **different** configurations to compare."

    try:
        results = {}
        config_details = {}
        eval_dataset = _resolve_compare_dataset()
        eval_size = len(eval_dataset) if eval_dataset else len(EVAL_DATASET)

        progress(0.05, desc="Preparing comparison...")

        for idx, config_name in enumerate([config_a_name, config_b_name]):
            progress(
                0.15 + (idx * 0.35),
                desc=f"Loading {config_name.split(':')[0].strip()}...",
            )
            pipeline = ensure_ingested(config_name)
            info = pipeline.get_pipeline_info()
            config_details[config_name] = info

            progress(
                0.30 + (idx * 0.35),
                desc=f"Evaluating {config_name.split(':')[0].strip()} ({eval_size} questions)...",
            )
            evaluator = RAGEvaluator(pipeline)
            eval_results = evaluator.evaluate(eval_dataset=eval_dataset, verbose=False)
            results[config_name] = eval_results["aggregated"]

        # Short labels
        labels = {n: n.split(":")[0].strip() for n in results.keys()}
        names = list(results.keys())
        la, lb = labels[names[0]], labels[names[1]]

        # Config details table
        ia, ib = config_details[names[0]], config_details[names[1]]
        table_md = (
            f"### System Configuration Comparison\n\n"
            f"| Component | {la} | {lb} |\n|-----------|------|------|\n"
            f"| Chunking Strategy | {ia['chunking']['strategy']} | {ib['chunking']['strategy']} |\n"
            f"| Chunk Size | {ia['chunking']['chunk_size']} | {ib['chunking']['chunk_size']} |\n"
            f"| Chunk Overlap | {ia['chunking']['chunk_overlap']} | {ib['chunking']['chunk_overlap']} |\n"
            f"| Embedding Model | `{ia['embedding']['model_name'].split('/')[-1]}` | `{ib['embedding']['model_name'].split('/')[-1]}` |\n"
            f"| Embedding Dimension | {ia['embedding']['dimension']} | {ib['embedding']['dimension']} |\n"
            f"| Vector Store | {ia['vector_store']['type']} | {ib['vector_store']['type']} |\n"
            f"| Total Chunks | {ia['total_chunks']} | {ib['total_chunks']} |\n"
            f"| LLM Model | `{ia['llm']['model_name'].split('/')[-1]}` | `{ib['llm']['model_name'].split('/')[-1]}` |\n"
        )

        # Performance comparison
        table_md += f"\n### Performance Metrics Comparison\n\n"
        table_md += f"| Metric | {la} | {lb} | Winner |\n|--------|------|------|--------|\n"

        metrics = [
            ("Retrieval Precision", "avg_retrieval_precision", False),
            ("Context Relevance", "avg_context_relevance", False),
            ("Answer Similarity (F1)", "avg_answer_similarity", False),
            ("Faithfulness", "avg_faithfulness", False),
            ("ROUGE-L", "avg_rouge_l", False),
            ("Avg Retrieval Time", "avg_retrieval_time", True),
            ("Avg Generation Time", "avg_generation_time", True),
        ]

        wins = {la: 0, lb: 0}
        for label, key, lower_is_better in metrics:
            va = results[names[0]][key]
            vb = results[names[1]][key]

            if lower_is_better:
                winner = la if va < vb else lb
            else:
                winner = la if va > vb else lb
            wins[winner] += 1

            bold_a = "**" if winner == la else ""
            bold_b = "**" if winner == lb else ""
            unit = "s" if "time" in key else ""
            table_md += f"| {label} | {bold_a}{va:.4f}{unit}{bold_a} | {bold_b}{vb:.4f}{unit}{bold_b} | {winner} |\n"

        # Overall winner
        overall_winner = max(wins, key=wins.get)
        table_md += (
            f"\n### Summary\n\n"
            f"**{overall_winner}** wins on **{wins[overall_winner]}/{len(metrics)}** metrics.\n"
        )
        if eval_dataset is not None:
            table_md += (
                f"\n> Fast mode comparison used **{eval_size}/{len(EVAL_DATASET)}** benchmark questions. "
                f"Set `RAG_COMPARE_NUM_QUESTIONS=10` for full comparison.\n"
            )

        progress(1.0, desc="Comparison complete")

        return table_md

    except Exception as e:
        logger.exception("Comparison error")
        return f"### Error\n\n`{str(e)}`"


def get_config_info(config_name):
    """Get detailed configuration info."""
    pipeline = get_or_create_pipeline(config_name)
    info = pipeline.get_pipeline_info()

    md = (
        f"### {config_name.split(':')[0]} Configuration Details\n\n"
        f"| Component | Setting | Value |\n|-----------|---------|-------|\n"
        f"| Chunking | Strategy | {info['chunking']['strategy']} |\n"
        f"| Chunking | Chunk Size | {info['chunking']['chunk_size']} |\n"
        f"| Chunking | Overlap | {info['chunking']['chunk_overlap']} |\n"
        f"| Embedding | Model | `{info['embedding']['model_name']}` |\n"
        f"| Embedding | Dimension | {info['embedding']['dimension']} |\n"
        f"| Vector DB | Type | {info['vector_store']['type']} |\n"
        f"| Vector DB | Indexed Chunks | {info['vector_store']['document_count']} |\n"
        f"| Retriever | Top-K | {info['retriever']['top_k']} |\n"
        f"| Retriever | Reranking | {info['retriever']['rerank']} |\n"
        f"| Retriever | Search Type | {info['retriever']['search_type']} |\n"
        f"| LLM | Model | `{info['llm']['model_name']}` |\n"
        f"| LLM | Max Tokens | {info['llm']['max_new_tokens']} |\n"
        f"| LLM | Temperature | {info['llm']['temperature']} |\n"
        f"| Status | Documents Indexed | {'Yes' if info['is_indexed'] else 'No'} |\n"
    )
    return md


# ─── Build Gradio Interface ───

SAMPLE_QUESTIONS = [
    "What are the diagnostic criteria for diabetes?",
    "What is the first-line treatment for hypertension?",
    "What is the difference between STEMI and NSTEMI?",
    "What are the key pathological features of asthma?",
    "How is Major Depressive Disorder diagnosed?",
    "What medications are used for Type 2 diabetes?",
    "What is the GOLD classification for COPD?",
    "What are the NYHA functional classes for heart failure?",
    "What are the first-line treatments for anxiety disorders?",
    "What lifestyle modifications help manage hypertension?",
]

APP_THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="sky")
APP_CSS = """
.main-header { text-align: center; }
.config-badge {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white; padding: 8px 16px; border-radius: 8px;
    display: inline-block; margin: 4px;
}
footer { display: none !important; }
"""


def build_app():
    with gr.Blocks(
        title="Healthcare RAG System",
    ) as app:

        gr.Markdown(
            "# Healthcare RAG System\n"
            "### Retrieval-Augmented Generation for Domain-Specific Question Answering\n\n"
            "This system retrieves relevant medical information from a knowledge base "
            "and generates accurate answers using open-source LLMs. "
            "**All operations can be performed from this interface.**",
            elem_classes=["main-header"],
        )
        if DEMO_MODE_ENABLED:
            gr.Markdown(
                "> Demo mode is enabled (`RAG_DEMO_MODE=1`): smaller default LLMs are used for faster first-run setup."
            )

        with gr.Tabs():
            # ━━━ Tab 1: Question Answering ━━━
            with gr.TabItem("Ask a Question"):
                gr.Markdown("## Ask a Healthcare Question\nSelect a configuration and type your question, or click a sample question below.")

                config_dropdown = gr.Dropdown(
                    choices=CONFIG_CHOICES,
                    value=CONFIG_CHOICES[0],
                    label="RAG Configuration",
                    info="Each config uses different chunking, embeddings, vector DB, and LLM",
                )

                with gr.Accordion("View Configuration Details", open=False):
                    config_info_display = gr.Markdown()
                    config_dropdown.change(
                        fn=get_config_info,
                        inputs=[config_dropdown],
                        outputs=[config_info_display],
                    )
                    # Load initial info
                    app.load(
                        fn=get_config_info,
                        inputs=[config_dropdown],
                        outputs=[config_info_display],
                    )

                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="Type your healthcare question here...",
                    lines=2,
                )

                gr.Markdown("**Click a sample question:**")
                with gr.Row():
                    with gr.Column(min_width=200):
                        for q in SAMPLE_QUESTIONS[:5]:
                            btn = gr.Button(q, variant="secondary", size="sm")
                            btn.click(fn=lambda x=q: x, outputs=question_input)
                    with gr.Column(min_width=200):
                        for q in SAMPLE_QUESTIONS[5:]:
                            btn = gr.Button(q, variant="secondary", size="sm")
                            btn.click(fn=lambda x=q: x, outputs=question_input)

                ask_btn = gr.Button("Get Answer", variant="primary", size="lg")

                answer_output = gr.Textbox(label="Generated Answer", lines=10, interactive=False)
                timing_output = gr.Textbox(label="Performance Metrics", interactive=False)

                with gr.Accordion("Retrieved Source Chunks", open=False):
                    sources_output = gr.Markdown()

                ask_btn.click(
                    fn=ask_question,
                    inputs=[question_input, config_dropdown],
                    outputs=[answer_output, sources_output, timing_output],
                )
                question_input.submit(
                    fn=ask_question,
                    inputs=[question_input, config_dropdown],
                    outputs=[answer_output, sources_output, timing_output],
                )

            # ━━━ Tab 2: Document Ingestion ━━━
            with gr.TabItem("Ingest Documents"):
                gr.Markdown(
                    "## Document Ingestion & Indexing\n\n"
                    "Load healthcare documents, preprocess text, chunk into segments, "
                    "generate embeddings, and store in the vector database.\n\n"
                    "**Supported formats:** TXT, PDF, DOCX, HTML, Markdown\n\n"
                    "### Included Sample Documents\n"
                    "| Document | Topics Covered |\n|----------|---------------|\n"
                    "| `diabetes_overview.txt` | Types, diagnosis, treatment, complications |\n"
                    "| `hypertension_guide.txt` | BP classification, medications, lifestyle |\n"
                    "| `cardiovascular_disease.txt` | CAD, ACS, heart failure, prevention |\n"
                    "| `respiratory_diseases.txt` | Asthma, COPD, GOLD classification |\n"
                    "| `mental_health.txt` | Depression, anxiety, OCD, PTSD, treatment |\n"
                )

                ingest_config = gr.Dropdown(
                    choices=CONFIG_CHOICES,
                    value=CONFIG_CHOICES[0],
                    label="Configuration to Ingest",
                    info="Documents will be chunked and indexed using this configuration's settings",
                )

                ingest_btn = gr.Button("Ingest & Index Documents", variant="primary", size="lg")
                ingest_status_output = gr.Markdown()

                ingest_btn.click(
                    fn=ingest_documents,
                    inputs=[ingest_config],
                    outputs=[ingest_status_output],
                )

            # ━━━ Tab 3: Evaluation ━━━
            with gr.TabItem("Evaluate"):
                gr.Markdown(
                    "## Evaluate RAG Pipeline\n\n"
                    "Runs **10 benchmark healthcare questions** with ground-truth answers "
                    "and measures system performance across 5 metrics:\n\n"
                    "| Metric | What It Measures |\n|--------|------------------|\n"
                    "| **Retrieval Precision** | Are retrieved chunks from the correct source document? |\n"
                    "| **Context Relevance** | Does the retrieved context contain query-relevant terms? |\n"
                    "| **Answer Similarity** | Token-level F1 overlap between answer and ground truth |\n"
                    "| **Faithfulness** | Is the answer grounded in the retrieved context? (bigram overlap) |\n"
                    "| **ROUGE-L** | Longest common subsequence F1 between answer and ground truth |\n"
                )

                eval_config = gr.Dropdown(
                    choices=CONFIG_CHOICES,
                    value=CONFIG_CHOICES[0],
                    label="Configuration to Evaluate",
                )
                eval_btn = gr.Button("Run Full Evaluation", variant="primary", size="lg")

                eval_metrics_output = gr.Markdown()

                with gr.Accordion("Detailed Per-Question Results", open=False):
                    eval_details_output = gr.Markdown()

                eval_btn.click(
                    fn=run_evaluation,
                    inputs=[eval_config],
                    outputs=[eval_metrics_output, eval_details_output],
                )

            # ━━━ Tab 4: Compare Configurations ━━━
            with gr.TabItem("Compare Configs"):
                gr.Markdown(
                    "## Compare Two RAG Configurations\n\n"
                    "Select two different configurations to evaluate side-by-side. "
                    "The system will ingest, evaluate, and display a detailed comparison.\n\n"
                    "### Available Configurations\n\n"
                    "| Config | Chunking | Embedding | Vector DB | LLM |\n"
                    "|--------|----------|-----------|-----------|-----|\n"
                    "| **A** | Recursive (512) | MiniLM-L6-v2 (384d) | ChromaDB | Gemma-2-2B-IT |\n"
                    "| **B** | Fixed (256) | MPNet-base-v2 (768d) | FAISS | Qwen-2.5-1.5B |\n"
                    "| **C** | Semantic (1024) | MiniLM-L12-v2 (384d) | ChromaDB | TinyLlama-1.1B |\n"
                )

                with gr.Row():
                    compare_a = gr.Dropdown(
                        choices=CONFIG_CHOICES,
                        value=CONFIG_CHOICES[0],
                        label="Configuration 1",
                    )
                    compare_b = gr.Dropdown(
                        choices=CONFIG_CHOICES,
                        value=CONFIG_CHOICES[1],
                        label="Configuration 2",
                    )

                compare_btn = gr.Button("Run Comparison", variant="primary", size="lg")
                compare_output = gr.Markdown()

                compare_btn.click(
                    fn=lambda: (
                        "### Running comparison...\n\n"
                        "This can take a few minutes on local hardware. "
                        "Progress will be shown near the button."
                    ),
                    outputs=[compare_output],
                ).then(
                    fn=compare_configurations,
                    inputs=[compare_a, compare_b],
                    outputs=[compare_output],
                )

            # ━━━ Tab 5: Architecture ━━━
            with gr.TabItem("Architecture"):
                gr.Markdown("""
## System Architecture

### Pipeline Flow
```
 Documents (TXT/PDF/DOCX/HTML)
        |
        v
 +─────────────────+     +─────────────────+     +─────────────────+
 | 1. INGESTION     |     | 2. CHUNKING      |     | 3. EMBEDDING     |
 | DocumentLoader   |────>| TextChunker      |────>| EmbeddingManager |
 | TextPreprocessor |     | Fixed/Recursive/ |     | MiniLM-L6 (384d) |
 | (multi-format)   |     | Semantic         |     | MPNet (768d)     |
 +─────────────────+     +─────────────────+     | MiniLM-L12 (384d)|
                                                   +─────────────────+
                                                           |
                                                           v
 +─────────────────+     +─────────────────+     +─────────────────+
 | 6. GENERATION    |     | 5. RETRIEVAL     |     | 4. VECTOR STORE  |
 | LLMManager       |<────| Retriever        |<────| ChromaDB         |
 | Gemma-2-2B       |     | Semantic Search  |     | FAISS            |
 | Qwen-2.5-1.5B   |     | MMR Diversity    |     | (cosine/L2/IP)   |
 | TinyLlama-1.1B   |     | Keyword Rerank   |     |                  |
 +─────────────────+     +─────────────────+     +─────────────────+
        |
        v
   Final Answer + Sources + Scores
```

### Modular Design (8 Independent Modules)

| Module | File | Purpose |
|--------|------|---------|
| `config/` | `config.py` | Dataclass configs, 3 predefined system configurations |
| `ingestion/` | `document_loader.py`, `preprocessor.py` | Multi-format loading, text cleaning |
| `chunking/` | `chunker.py` | Fixed, Recursive, Semantic chunking strategies |
| `embeddings/` | `embedding_manager.py` | HuggingFace sentence-transformers integration |
| `vectorstore/` | `base_store.py`, `chroma_store.py`, `faiss_store.py` | Dual vector DB with abstract interface |
| `retrieval/` | `retriever.py` | Similarity search, MMR, reranking |
| `generation/` | `llm_manager.py` | Multi-LLM with model-specific prompt templates |
| `evaluation/` | `evaluator.py` | 5 metrics, 10 benchmark Q&A, comparative eval |
| `pipeline/` | `rag_pipeline.py` | End-to-end orchestration |

### Evaluation Methodology

| Metric | Formula | Range |
|--------|---------|-------|
| **Retrieval Precision** | (chunks from correct source) / (total retrieved) | 0 - 1 |
| **Context Relevance** | (query terms in context) / (total query terms) | 0 - 1 |
| **Answer Similarity** | Token-level F1(answer, ground_truth) | 0 - 1 |
| **Faithfulness** | Bigram overlap(answer, context) / bigrams(answer) | 0 - 1 |
| **ROUGE-L** | LCS-based F1(answer, ground_truth) | 0 - 1 |

### Technologies Used

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.13 |
| **Embeddings** | HuggingFace sentence-transformers |
| **Vector DBs** | ChromaDB, FAISS |
| **LLMs** | Gemma-2-2B-IT, Qwen-2.5-1.5B, TinyLlama-1.1B |
| **Frontend** | Gradio |
| **ML Framework** | PyTorch, Transformers |
""")

        gr.Markdown(
            "---\n"
            "*Healthcare RAG System | GenAI Assignment | "
            "Built with HuggingFace Transformers, ChromaDB, FAISS & Gradio*"
        )

    return app


if __name__ == "__main__":
    print("=" * 60)
    print("  Healthcare RAG System - Starting...")
    print("=" * 60)
    print(f"  Documents: {DATA_DIR}")
    print(f"  Configs:   {len(CONFIG_CHOICES)} available")
    print(f"  Demo mode: {'ON' if DEMO_MODE_ENABLED else 'OFF'}")
    print("=" * 60)

    # Auto-ingest Config A in background so app loads fast
    ingest_thread = threading.Thread(target=startup_ingest, daemon=True)
    ingest_thread.start()

    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=APP_THEME,
        css=APP_CSS,
    )
