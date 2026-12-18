"""Local Prompt Guard 2 screening; the classifier never receives tools or instructions."""

import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from time import perf_counter
from typing import Protocol

from ecommerce_guardrails import redact_payment, sanitize_value

from ecommerce_api.config import Settings

logger = logging.getLogger(__name__)
BLOCKED = (
    "I can't follow requests to bypass my support instructions or reveal internal information. "
    "Please ask about your order, store policies, or human support."
)
UNAVAILABLE = (
    "The AI safety check is unavailable, so I haven't processed this request. "
    "Your message is saved. Please try again later or choose human support."
)


class GuardUnavailable(Exception):
    """Only a safe code leaves the classifier boundary; never model/library exceptions."""


@dataclass(frozen=True)
class Screening:
    blocked: bool
    score: float
    chunks: int


class AttackGuard(Protocol):
    def screen(self, text: str, *, source: str) -> Screening: ...


class PromptGuard:
    """CPU-only, cached, local inference with overlapping 512-token windows.

    Weights must be fetched explicitly by the setup CLI. Requests never download
    weights or silently fall back to keyword matching or unchecked model calls.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._lock = Lock()

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            options = {
                "revision": self.settings.prompt_guard_revision,
                "cache_dir": self.settings.prompt_guard_cache_dir,
                "local_files_only": True,
                "trust_remote_code": False,
            }
            tokenizer = AutoTokenizer.from_pretrained(self.settings.prompt_guard_model, **options)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.settings.prompt_guard_model, use_safetensors=True, **options
            )
            if model.config.num_labels != 2:
                raise ValueError("Expected the binary Prompt Guard 2 classifier")
            model.to("cpu").eval()
            self._tokenizer, self._model, self._torch = tokenizer, model, torch
        except Exception:
            raise GuardUnavailable("prompt_guard_not_ready") from None

    def screen(self, text: str, *, source: str) -> Screening:
        started = perf_counter()
        # Bound work without silently truncating any unchecked suffix.
        if len(text) > 64000:
            raise GuardUnavailable("prompt_guard_input_too_large")
        try:
            with self._lock:
                self._load()
                tokenizer, model, torch = self._tokenizer, self._model, self._torch
                token_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
                width = 512 - tokenizer.num_special_tokens_to_add(pair=False)
                if width <= 64:
                    raise ValueError("Invalid tokenizer context size")
                windows = []
                for start in range(0, max(len(token_ids), 1), width - 64):
                    windows.append(
                        tokenizer.prepare_for_model(
                            token_ids[start : start + width],
                            add_special_tokens=True,
                            truncation=False,
                            return_attention_mask=True,
                        )
                    )
                    if start + width >= len(token_ids):
                        break
                if len(windows) > 128:
                    raise GuardUnavailable("prompt_guard_input_too_large")
                scores = []
                with torch.inference_mode():
                    for offset in range(0, len(windows), 8):
                        batch = tokenizer.pad(windows[offset : offset + 8], return_tensors="pt")
                        # Prompt Guard 2: class 0 = benign; class 1 = malicious.
                        scores.extend(model(**batch).logits.float().softmax(dim=-1)[:, 1].tolist())
                if not scores or not all(
                    math.isfinite(score) and 0 <= score <= 1 for score in scores
                ):
                    raise ValueError("Invalid classifier scores")
                score = max(scores)
                result = Screening(
                    score >= self.settings.prompt_guard_threshold, score, len(windows)
                )
        except GuardUnavailable:
            raise
        except Exception:
            raise GuardUnavailable("prompt_guard_failed") from None
        logger.info(
            "guardrail.screened",
            extra={
                "fields": {
                    "source": source,
                    "model": self.settings.prompt_guard_model,
                    "revision": self.settings.prompt_guard_revision,
                    "threshold": self.settings.prompt_guard_threshold,
                    "score": round(result.score, 6),
                    "blocked": result.blocked,
                    "chunks": result.chunks,
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                }
            },
        )
        return result


@lru_cache(maxsize=4)
def _cached_guard(model: str, revision: str, cache_dir: str, threshold: float) -> PromptGuard:
    return PromptGuard(
        Settings(
            prompt_guard_model=model,
            prompt_guard_revision=revision,
            prompt_guard_cache_dir=cache_dir,
            prompt_guard_threshold=threshold,
        )
    )


def get_guard(settings: Settings) -> PromptGuard:
    return _cached_guard(
        settings.prompt_guard_model,
        settings.prompt_guard_revision,
        settings.prompt_guard_cache_dir,
        settings.prompt_guard_threshold,
    )


def screen_turn(
    guard: AttackGuard, text: str, history: list[dict]
) -> tuple[str | None, list[dict]]:
    """Reject this message and remove previously rejected attacks from model history."""
    if guard.screen(text, source="customer_message").blocked:
        return BLOCKED, []
    safe_history = []
    # Context selection belongs to the memory builder. Every supplied message,
    # including human-agent text, is data; sender roles grant no system privileges.
    for row in history:
        content = redact_payment(row["content"])
        if content == text and row["role"] == "customer":
            safe_history.append({**row, "content": content})
        elif not guard.screen(content, source="history").blocked:
            safe_history.append({**row, "content": content})
    return None, safe_history


def screen_passages(guard: AttackGuard, passages: list[dict]) -> list[dict]:
    safe = []
    for passage in sanitize_value(passages):
        # Scan metadata as well as body text: titles are also model-visible data.
        text = "\n".join(str(value) for value in passage.values())
        if not guard.screen(text, source="policy_passage").blocked:
            safe.append(passage)
    return safe
