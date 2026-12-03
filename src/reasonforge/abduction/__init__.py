"""Contrastive, asymmetric, and KV-Harness reasoning synthesis."""

from reasonforge.abduction.kv_harness import (
    KV_HARNESS_SYSTEM_PROMPT,
    KVHarnessCapture,
    KVHarnessPromptBaker,
    parse_kv_harness_output,
)
from reasonforge.abduction.synthesizer import CandidateThought, ContrastiveReasoningSynthesizer

__all__ = [
    "CandidateThought",
    "ContrastiveReasoningSynthesizer",
    "KVHarnessCapture",
    "KVHarnessPromptBaker",
    "KV_HARNESS_SYSTEM_PROMPT",
    "parse_kv_harness_output",
]
