"""
Evaluation Module
Evaluates RAG system performance using multiple metrics:
- Retrieval quality (context relevance)
- Answer quality (ROUGE, semantic similarity)
- Faithfulness (answer grounded in context)
"""

import logging
import time
from typing import List, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


# Ground-truth Q&A pairs for the healthcare domain
EVAL_DATASET = [
    {
        "question": "What are the diagnostic criteria for diabetes?",
        "ground_truth": "Diabetes can be diagnosed using: Fasting Plasma Glucose >= 126 mg/dL, "
                        "2-hour OGTT >= 200 mg/dL, HbA1c >= 6.5%, or Random Plasma Glucose >= 200 mg/dL "
                        "with classic symptoms of hyperglycemia.",
        "expected_source": "diabetes_overview.txt",
    },
    {
        "question": "What is the first-line treatment for Type 2 diabetes?",
        "ground_truth": "Metformin is the preferred initial pharmacological agent for Type 2 diabetes. "
                        "It reduces hepatic glucose production and improves insulin sensitivity.",
        "expected_source": "diabetes_overview.txt",
    },
    {
        "question": "What are the blood pressure classification stages according to ACC/AHA guidelines?",
        "ground_truth": "Normal: <120/80, Elevated: 120-129/<80, Stage 1: 130-139/80-89, "
                        "Stage 2: >=140/>=90, Hypertensive Crisis: >180/>120 mmHg.",
        "expected_source": "hypertension_guide.txt",
    },
    {
        "question": "What are the first-line antihypertensive medications?",
        "ground_truth": "First-line agents include ACE Inhibitors (lisinopril, enalapril), "
                        "ARBs (losartan, valsartan), Calcium Channel Blockers (amlodipine), "
                        "and Thiazide Diuretics (hydrochlorothiazide, chlorthalidone).",
        "expected_source": "hypertension_guide.txt",
    },
    {
        "question": "What is the difference between STEMI and NSTEMI?",
        "ground_truth": "STEMI involves complete coronary artery occlusion with ST-segment elevation on ECG "
                        "and requires emergent reperfusion. NSTEMI involves partial occlusion with "
                        "ST-depression or T-wave inversion and elevated troponin.",
        "expected_source": "cardiovascular_disease.txt",
    },
    {
        "question": "What are the NYHA functional classifications for heart failure?",
        "ground_truth": "Class I: No limitation. Class II: Slight limitation, symptoms with ordinary activity. "
                        "Class III: Marked limitation, symptoms with less than ordinary activity. "
                        "Class IV: Symptoms at rest.",
        "expected_source": "cardiovascular_disease.txt",
    },
    {
        "question": "What are the key pathological features of asthma?",
        "ground_truth": "Key features include airway inflammation (eosinophils, mast cells), "
                        "airway hyperresponsiveness, airway remodeling (subepithelial fibrosis, "
                        "smooth muscle hypertrophy), and mucus hypersecretion.",
        "expected_source": "respiratory_diseases.txt",
    },
    {
        "question": "What is the GOLD classification for COPD severity?",
        "ground_truth": "GOLD 1 (Mild): FEV1 >= 80% predicted, GOLD 2 (Moderate): 50-80%, "
                        "GOLD 3 (Severe): 30-50%, GOLD 4 (Very Severe): < 30% predicted.",
        "expected_source": "respiratory_diseases.txt",
    },
    {
        "question": "What are the DSM-5 criteria for Major Depressive Disorder?",
        "ground_truth": "At least 5 symptoms over 2 weeks including depressed mood or anhedonia, "
                        "plus weight changes, sleep disturbance, psychomotor changes, fatigue, "
                        "worthlessness, concentration difficulty, or suicidal ideation.",
        "expected_source": "mental_health.txt",
    },
    {
        "question": "What are the first-line pharmacological treatments for anxiety disorders?",
        "ground_truth": "SSRIs (sertraline, escitalopram, paroxetine) are first-line for most anxiety disorders. "
                        "SNRIs (venlafaxine, duloxetine) are also effective, especially for GAD.",
        "expected_source": "mental_health.txt",
    },
]


class RAGEvaluator:
    """
    Evaluates RAG system performance with multiple metrics.

    Metrics:
    - Retrieval Precision: How many retrieved chunks are from the expected source
    - Context Relevance: Keyword overlap between query and retrieved context
    - Answer Similarity: ROUGE-L and keyword overlap between answer and ground truth
    - Faithfulness: How well the answer is grounded in the retrieved context
    - Latency: Response time for retrieval and generation
    """

    def __init__(self, pipeline):
        """
        Args:
            pipeline: A RAGPipeline instance to evaluate.
        """
        self.pipeline = pipeline

    def evaluate(
        self,
        eval_dataset: Optional[List[Dict]] = None,
        verbose: bool = True,
    ) -> Dict:
        """
        Run full evaluation on the pipeline.

        Args:
            eval_dataset: List of dicts with 'question', 'ground_truth', 'expected_source'.
                         Uses built-in dataset if None.
            verbose: Print detailed results.

        Returns:
            Dict with aggregated and per-question metrics.
        """
        dataset = eval_dataset or EVAL_DATASET

        all_results = []
        total_retrieval_time = 0
        total_generation_time = 0

        for i, item in enumerate(dataset):
            question = item["question"]
            ground_truth = item["ground_truth"]
            expected_source = item.get("expected_source", "")

            if verbose:
                print(f"\n{'='*60}")
                print(f"Question {i+1}/{len(dataset)}: {question}")
                print(f"{'='*60}")

            # Get RAG response
            response = self.pipeline.query(question)

            answer = response["answer"]
            sources = response["sources"]
            context = response["context"]
            timings = response["timings"]

            total_retrieval_time += timings.get("retrieval_seconds", 0)
            total_generation_time += timings.get("generation_seconds", 0)

            # Calculate metrics
            retrieval_precision = self._retrieval_precision(sources, expected_source)
            context_relevance = self._context_relevance(question, context)
            answer_similarity = self._answer_similarity(answer, ground_truth)
            faithfulness = self._faithfulness(answer, context)
            rouge_l = self._rouge_l_score(answer, ground_truth)

            result = {
                "question": question,
                "ground_truth": ground_truth,
                "answer": answer,
                "retrieval_precision": retrieval_precision,
                "context_relevance": context_relevance,
                "answer_similarity": answer_similarity,
                "faithfulness": faithfulness,
                "rouge_l": rouge_l,
                "retrieval_time": timings.get("retrieval_seconds", 0),
                "generation_time": timings.get("generation_seconds", 0),
                "num_sources": len(sources),
            }
            all_results.append(result)

            if verbose:
                print(f"Answer: {answer[:200]}...")
                print(f"Retrieval Precision: {retrieval_precision:.3f}")
                print(f"Context Relevance:   {context_relevance:.3f}")
                print(f"Answer Similarity:   {answer_similarity:.3f}")
                print(f"Faithfulness:        {faithfulness:.3f}")
                print(f"ROUGE-L:             {rouge_l:.3f}")

        # Aggregate metrics
        n = len(all_results)
        aggregated = {
            "num_questions": n,
            "avg_retrieval_precision": np.mean([r["retrieval_precision"] for r in all_results]),
            "avg_context_relevance": np.mean([r["context_relevance"] for r in all_results]),
            "avg_answer_similarity": np.mean([r["answer_similarity"] for r in all_results]),
            "avg_faithfulness": np.mean([r["faithfulness"] for r in all_results]),
            "avg_rouge_l": np.mean([r["rouge_l"] for r in all_results]),
            "avg_retrieval_time": total_retrieval_time / n if n else 0,
            "avg_generation_time": total_generation_time / n if n else 0,
            "total_time": total_retrieval_time + total_generation_time,
        }

        if verbose:
            print(f"\n{'='*60}")
            print("AGGREGATED RESULTS")
            print(f"{'='*60}")
            for key, value in aggregated.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")

        return {
            "aggregated": aggregated,
            "per_question": all_results,
        }

    @staticmethod
    def _retrieval_precision(sources: List[Dict], expected_source: str) -> float:
        """Calculate what fraction of retrieved sources match the expected source."""
        if not sources or not expected_source:
            return 0.0
        matches = sum(1 for s in sources if expected_source in s.get("source", ""))
        return matches / len(sources)

    @staticmethod
    def _context_relevance(question: str, context: str) -> float:
        """Measure relevance of context to the question using keyword overlap."""
        if not context:
            return 0.0
        q_terms = set(question.lower().split())
        # Remove stop words
        stop_words = {"what", "are", "the", "is", "a", "an", "of", "for", "in", "to", "and", "or", "how", "does", "do"}
        q_terms -= stop_words

        c_terms = set(context.lower().split())
        if not q_terms:
            return 0.0
        overlap = len(q_terms & c_terms)
        return overlap / len(q_terms)

    @staticmethod
    def _answer_similarity(answer: str, ground_truth: str) -> float:
        """Measure similarity between answer and ground truth using token overlap (F1)."""
        if not answer or not ground_truth:
            return 0.0

        answer_tokens = set(answer.lower().split())
        truth_tokens = set(ground_truth.lower().split())

        if not answer_tokens or not truth_tokens:
            return 0.0

        common = answer_tokens & truth_tokens
        precision = len(common) / len(answer_tokens) if answer_tokens else 0
        recall = len(common) / len(truth_tokens) if truth_tokens else 0

        if precision + recall == 0:
            return 0.0
        f1 = 2 * precision * recall / (precision + recall)
        return f1

    @staticmethod
    def _faithfulness(answer: str, context: str) -> float:
        """
        Measure how well the answer is grounded in the context.
        Uses n-gram overlap between answer and context.
        """
        if not answer or not context:
            return 0.0

        # Use bigram overlap for better faithfulness measurement
        def get_ngrams(text, n=2):
            tokens = text.lower().split()
            return set(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

        answer_bigrams = get_ngrams(answer, 2)
        context_bigrams = get_ngrams(context, 2)

        if not answer_bigrams:
            return 0.0

        overlap = len(answer_bigrams & context_bigrams)
        return overlap / len(answer_bigrams)

    @staticmethod
    def _rouge_l_score(answer: str, ground_truth: str) -> float:
        """Calculate ROUGE-L score (Longest Common Subsequence based)."""
        if not answer or not ground_truth:
            return 0.0

        answer_tokens = answer.lower().split()
        truth_tokens = ground_truth.lower().split()

        # LCS using dynamic programming
        m, n = len(answer_tokens), len(truth_tokens)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if answer_tokens[i-1] == truth_tokens[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])

        lcs_length = dp[m][n]

        if lcs_length == 0:
            return 0.0

        precision = lcs_length / m
        recall = lcs_length / n
        f1 = 2 * precision * recall / (precision + recall)
        return f1
