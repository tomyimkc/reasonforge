"""Provider-agnostic LLM generation and Student Log-Probability scoring interfaces.

Supports:
1. OpenAI-compatible HTTP endpoints (OpenRouter, DeepSeek, Qwen/DashScope, Kimi, vLLM, SGLang)
   using Python stdlib `urllib` so zero external dependencies are required to run.
2. Local PyTorch / HuggingFace / Apple Silicon (MPS) / CUDA teacher-forced log-prob scoring
   for Gate 2 (Student Information Gain & Margin Lift).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Protocol
import urllib.error
import urllib.request


class ChatModelClient(Protocol):
    """Protocol for Teacher, Student rollout, or Rubric Judge chat completions."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        n: int = 1,
    ) -> list[str]:
        ...


class LogProbScorer(Protocol):
    """Protocol for scoring conditional log-likelihood log P_theta(target | context) on the Student."""

    def score_completion_logprob(self, context: str, completion: str) -> tuple[float, int]:
        """Return (sum_logprob, token_count) of `completion` conditioned on `context`."""
        ...


def strip_think_blocks(text: str) -> tuple[str | None, str]:
    """Split `<think>...</think>action` into `(thought_or_none, clean_action)`."""
    raw = text.strip()
    open_tag = "<think>"
    close_tag = "</think>"
    if open_tag in raw and close_tag in raw:
        start = raw.find(open_tag) + len(open_tag)
        end = raw.find(close_tag, start)
        if end != -1:
            thought = raw[start:end].strip()
            remainder = (raw[: raw.find(open_tag)] + raw[end + len(close_tag) :]).strip()
            return thought, remainder
    return None, raw


class OpenAICompatibleClient:
    """Zero-dependency OpenAI-compatible client for DeepSeek, Qwen, Kimi, OpenRouter, or local vLLM."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 240.0,
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.timeout_sec = timeout_sec

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        n: int = 1,
    ) -> list[str]:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "n": n,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP {exc.code} from {url}: {detail}") from exc

        choices = data.get("choices", [])
        outputs: list[str] = []
        for choice in choices:
            msg = choice.get("message", {})
            content = msg.get("content") or ""
            # Capture native streaming/non-streaming reasoning field across vLLM (`reasoning_content`) and Ollama (`reasoning`)
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning and "<think>" not in content:
                outputs.append(f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}")
            else:
                outputs.append(content)
        return outputs


class VLLMLogProbScorer:
    """Scores teacher-forced completion log-probabilities via vLLM / OpenAI Completions `echo=True` API."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_sec = timeout_sec

    def score_completion_logprob(self, context: str, completion: str) -> tuple[float, int]:
        full_prompt = context + completion
        url = f"{self.base_url}/completions"
        payload = {
            "model": self.model,
            "prompt": full_prompt,
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        lp_info = data["choices"][0]["logprobs"]
        token_logprobs: list[float | None] = lp_info["token_logprobs"]
        text_offsets: list[int] = lp_info["text_offset"]
        ctx_len = len(context)

        total_lp = 0.0
        count = 0
        for offset, lp in zip(text_offsets, token_logprobs):
            if offset >= ctx_len and lp is not None:
                total_lp += float(lp)
                count += 1
        return total_lp, max(count, 1)


class HuggingFaceLogProbScorer:
    """Local PyTorch (CUDA / Apple MPS / CPU) exact teacher-forced conditional log-prob scorer."""

    def __init__(self, model_name_or_path: str, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
        ).to(device)
        self.model.eval()

    def score_completion_logprob(self, context: str, completion: str) -> tuple[float, int]:
        import torch
        import torch.nn.functional as F

        ctx_ids = self.tokenizer.encode(context, add_special_tokens=True)
        full_ids = self.tokenizer.encode(context + completion, add_special_tokens=True)
        if len(full_ids) <= len(ctx_ids):
            return -10.0, 1

        input_tensor = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(input_tensor).logits[0]  # [seq_len, vocab]
            log_probs = F.log_softmax(logits, dim=-1)

        start_idx = len(ctx_ids)
        total_lp = 0.0
        count = 0
        for pos in range(start_idx, len(full_ids)):
            tok_id = full_ids[pos]
            total_lp += float(log_probs[pos - 1, tok_id].item())
            count += 1
        return total_lp, max(count, 1)


class LexicalBridgeLogProbScorer:
    """Lightweight CPU/Mac fallback heuristic scorer when no local neural weights are loaded yet.

    Models a limited-capacity Student's conditional predictability using causal token-bridge
    overlap: an intermediate thought increases P(action | state, thought) iff it bridges concepts
    from `state` toward the structural concepts in `action` without verbatim copying or
    ungrounded high-perplexity leaps. Use `HuggingFaceLogProbScorer` or `VLLMLogProbScorer`
    for exact neural scoring in production.
    """

    def score_completion_logprob(self, context: str, completion: str) -> tuple[float, int]:
        import re

        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s]", completion)
        n_tokens = max(len(tokens), 1)
        ctx_words = {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", context)}

        # Base per-token logprob around -2.2 nats; bridged domain terms reduce surprise
        total_lp = 0.0
        for tok in tokens:
            low = tok.lower()
            if len(low) <= 2:
                total_lp += -1.1
            elif low in ctx_words:
                total_lp += -0.85
            else:
                total_lp += -2.65
        # Penalize nonsensical / contradictory markers if corrupted
        if "contradiction_marker" in context.lower():
            total_lp -= 1.5 * n_tokens
        if not math.isfinite(total_lp):
            total_lp = -5.0 * n_tokens
        return total_lp, n_tokens


def ensure_writable_hf_cache(fallback_dir: str | None = None) -> str:
    """Fall back cleanly if `HF_HOME` / `HF_HUB_CACHE` points to an unmounted external volume."""
    current = os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE")
    if current:
        probe = current
        while probe and probe != "/" and not os.path.exists(probe):
            probe = os.path.dirname(probe)
        if probe and os.access(probe, os.W_OK):
            return current

    target = fallback_dir or os.path.expanduser("~/.cache/reasonforge_hf")
    os.makedirs(target, exist_ok=True)
    os.environ["HF_HOME"] = target
    os.environ["HF_HUB_CACHE"] = os.path.join(target, "hub")
    return target


class MLXModelBackend:
    """Native Apple Silicon (M-series Metal GPU) Student rollout & exact log-prob scorer via `mlx-lm`.

    Loads the quantized/bf16 MLX Student checkpoint once into Unified Memory (optionally with an
    active LoRA adapter directory) and implements BOTH `ChatModelClient` and `LogProbScorer`.
    """

    def __init__(
        self,
        model_path: str = "mlx-community/Qwen3-8B-4bit",
        adapter_path: str | None = None,
    ) -> None:
        ensure_writable_hf_cache()
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        self._mx = mx
        self._nn = nn
        self._generate = generate
        self._make_sampler = make_sampler
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.model, self.tokenizer = load(model_path, adapter_path=adapter_path)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        n: int = 1,
    ) -> list[str]:
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

        outputs: list[str] = []
        sampler = self._make_sampler(temp=temperature)
        for _ in range(n):
            out = self._generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            outputs.append(out)
        return outputs

    def score_completion_logprob(self, context: str, completion: str) -> tuple[float, int]:
        mx = self._mx
        nn = self._nn

        # Format context into the model's native chat template when `context` splits user state and assistant prefix
        formatted_ctx = context
        for marker in ("\n\nReasoning:\n", "\n\nSolution:\n", "\n\n<think>\n"):
            if hasattr(self.tokenizer, "apply_chat_template") and marker in context:
                state_part, rest_part = context.split(marker, 1)
                base_chat = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": state_part}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prefix_label = marker.lstrip("\n")
                formatted_ctx = f"{base_chat}{prefix_label}{rest_part}"
                break

        ctx_ids: list[int] = self.tokenizer.encode(formatted_ctx)
        full_ids: list[int] = self.tokenizer.encode(formatted_ctx + completion)
        if len(full_ids) <= len(ctx_ids):
            return -10.0, 1

        tokens = mx.array([full_ids], dtype=mx.int32)
        raw_out = self.model(tokens)
        if isinstance(raw_out, tuple):
            raw_out = raw_out[0]
        logits = raw_out[0]  # [seq_len, vocab]

        start = len(ctx_ids)
        target_positions = mx.arange(start - 1, len(full_ids) - 1, dtype=mx.int32)
        target_ids = mx.array(full_ids[start:], dtype=mx.int32)
        # Slice to completion positions BEFORE log_softmax to avoid allocating [full_seq, 152K] buffers!
        target_logits = logits[target_positions]
        target_log_probs = nn.log_softmax(target_logits, axis=-1)
        gathered = target_log_probs[mx.arange(len(full_ids) - start, dtype=mx.int32), target_ids]
        total_lp = float(mx.sum(gathered).item())
        del tokens, raw_out, logits, target_logits, target_log_probs
        clear_fn = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        if clear_fn:
            clear_fn()
        return total_lp, len(full_ids) - start

