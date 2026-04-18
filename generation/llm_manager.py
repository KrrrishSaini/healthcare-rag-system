"""
LLM-based Answer Generation Module
Supports multiple LLMs via HuggingFace transformers for local inference.

Supported models:
- google/gemma-2-2b-it (Gemma 2 - 2B Instruct)
- Qwen/Qwen2.5-1.5B-Instruct (Qwen 2.5 - 1.5B)
- TinyLlama/TinyLlama-1.1B-Chat-v1.0 (TinyLlama 1.1B Chat)
- meta-llama/Llama-3.2-1B-Instruct (LLaMA 3.2 - 1B, requires access)
"""

import os
import logging
from typing import List

from config.config import LLMConfig

logger = logging.getLogger(__name__)

DEMO_FALLBACK_MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
]

# Prompt templates for different model families
PROMPT_TEMPLATES = {
    "gemma": (
        "<start_of_turn>user\n"
        "You are a knowledgeable healthcare assistant. Answer the question accurately "
        "based ONLY on the provided context. If the context doesn't contain enough "
        "information, say so honestly.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
    ),
    "qwen": (
        "<|im_start|>system\n"
        "You are a knowledgeable healthcare assistant. Answer the question accurately "
        "based ONLY on the provided context. If the context doesn't contain enough "
        "information, say so honestly.<|im_end|>\n"
        "<|im_start|>user\n"
        "Context:\n{context}\n\n"
        "Question: {question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    "tinyllama": (
        "<|system|>\n"
        "You are a knowledgeable healthcare assistant. Answer the question accurately "
        "based ONLY on the provided context. If the context doesn't contain enough "
        "information, say so honestly.</s>\n"
        "<|user|>\n"
        "Context:\n{context}\n\n"
        "Question: {question}</s>\n"
        "<|assistant|>\n"
    ),
    "llama": (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "You are a knowledgeable healthcare assistant. Answer the question accurately "
        "based ONLY on the provided context. If the context doesn't contain enough "
        "information, say so honestly.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    ),
    "default": (
        "### System:\n"
        "You are a knowledgeable healthcare assistant. Answer the question accurately "
        "based ONLY on the provided context. If the context doesn't contain enough "
        "information, say so honestly.\n\n"
        "### Context:\n{context}\n\n"
        "### Question:\n{question}\n\n"
        "### Answer:\n"
    ),
}


class LLMManager:
    """
    Manages LLM loading and text generation.
    Supports multiple open-source models via HuggingFace transformers.
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.model_name = config.model_name
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self.runtime_device = None
        self._prompt_template = self._select_template()

    def _select_template(self) -> str:
        """Select the appropriate prompt template based on model name."""
        name_lower = self.model_name.lower()
        if "gemma" in name_lower:
            return PROMPT_TEMPLATES["gemma"]
        elif "qwen" in name_lower:
            return PROMPT_TEMPLATES["qwen"]
        elif "tinyllama" in name_lower:
            return PROMPT_TEMPLATES["tinyllama"]
        elif "llama" in name_lower:
            return PROMPT_TEMPLATES["llama"]
        else:
            return PROMPT_TEMPLATES["default"]

    @staticmethod
    def _is_truthy_env(value: str) -> bool:
        return value.strip().lower() not in {"0", "false", "no", "off", ""}

    def _resolve_device(self) -> str:
        """Resolve execution device from config and runtime availability."""
        import torch

        if self.config.device != "auto":
            return self.config.device

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _build_model_candidates(self) -> List[str]:
        """Build ordered candidate model list: configured model then optional fallbacks."""
        candidates = [self.model_name]

        env_fallbacks = os.getenv("RAG_LLM_FALLBACKS", "")
        if env_fallbacks:
            candidates.extend([m.strip() for m in env_fallbacks.split(",") if m.strip()])

        if self._is_truthy_env(os.getenv("RAG_DEMO_MODE", "")):
            candidates.extend(DEMO_FALLBACK_MODELS)

        # Preserve order while removing duplicates.
        unique = []
        seen = set()
        for model in candidates:
            if model not in seen:
                seen.add(model)
                unique.append(model)
        return unique

    def _is_fast_mode(self) -> bool:
        """Fast mode targets lower latency for interactive demos."""
        fast_env = os.getenv("RAG_FAST_MODE")
        if fast_env is not None:
            return self._is_truthy_env(fast_env)
        return self._is_truthy_env(os.getenv("RAG_DEMO_MODE", ""))

    def _load_single_model(self, model_name: str, device: str):
        """Load tokenizer + model for one candidate model name."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading LLM candidate: {model_name} on {device}")

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        model_kwargs = {
            "torch_dtype": dtype,
            "device_map": "auto" if device == "cuda" else None,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )

        if device in ("cpu", "mps"):
            model = model.to(device)

        model.eval()
        return tokenizer, model

    def load_model(self):
        """Load tokenizer/model, trying fallbacks when configured model fails."""
        device = self._resolve_device()
        candidates = self._build_model_candidates()
        last_error = None

        for candidate_model in candidates:
            try:
                tokenizer, model = self._load_single_model(candidate_model, device)
                self.tokenizer = tokenizer
                self.model = model
                self.model_name = candidate_model
                self.config.model_name = candidate_model
                self.runtime_device = device
                self._prompt_template = self._select_template()
                logger.info(f"LLM loaded successfully: {candidate_model} on {device}")
                return
            except Exception as e:
                last_error = e
                logger.warning(f"Failed to load model '{candidate_model}': {e}")

        tried = ", ".join(candidates)
        raise RuntimeError(f"Unable to load any LLM model. Tried: {tried}. Last error: {last_error}")

    def _prepare_inputs(self, prompt: str):
        """Tokenize and move inputs to a compatible device when possible."""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )

        target_device = self.runtime_device or getattr(self.model, "device", None)
        if target_device is None:
            return inputs

        try:
            return {k: v.to(target_device) for k, v in inputs.items()}
        except Exception:
            # With some auto device-map configurations, CPU inputs are valid.
            return inputs

    def generate(self, question: str, context: str) -> str:
        """
        Generate an answer given a question and retrieved context.

        Args:
            question: User's question.
            context: Retrieved context from the knowledge base.

        Returns:
            Generated answer string.
        """
        if self.model is None:
            self.load_model()

        import torch

        # Build prompt
        prompt = self._prompt_template.format(context=context, question=question)

        inputs = self._prepare_inputs(prompt)

        # Generate
        gen_kwargs = {
            "max_new_tokens": self.config.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }

        if self._is_fast_mode():
            # Greedy decoding is much faster than sampling-heavy decode on small local devices.
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.config.temperature
            gen_kwargs["top_p"] = self.config.top_p

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **gen_kwargs,
            )

        # Decode only the new tokens
        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return answer.strip()

    def generate_without_context(self, question: str) -> str:
        """
        Generate an answer without any context (baseline for comparison).
        """
        if self.model is None:
            self.load_model()

        import torch

        prompt = (
            f"You are a healthcare assistant. Answer the following question:\n\n"
            f"Question: {question}\n\nAnswer:"
        )

        inputs = self._prepare_inputs(prompt)

        with torch.no_grad():
            gen_kwargs = {
                "max_new_tokens": self.config.max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if self._is_fast_mode():
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = self.config.temperature
                gen_kwargs["top_p"] = self.config.top_p
            outputs = self.model.generate(
                **inputs,
                **gen_kwargs,
            )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return answer.strip()

    def get_model_info(self) -> dict:
        """Return information about the current LLM."""
        return {
            "model_name": self.model_name,
            "max_new_tokens": self.config.max_new_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "device": self.runtime_device or self.config.device,
            "loaded": self.model is not None,
        }
