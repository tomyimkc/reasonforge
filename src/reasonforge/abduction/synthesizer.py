"""Two-Tier Asymmetric & Contrastive Behavioral Abduction Synthesizer.

Reconstructs missing reasoning chains `<think> z_t </think>` from observable moves
without hindsight leakage:
- Mode 1 (`blind_forward`): Synthesizes candidate reasoning seeing ONLY `state` (zero
  exposure to target action). Used when a blind hypothesis already aligns with the move.
- Mode 2 (`abstracted_abduction`): Uses surface-stripped behavioral intent hints from
  `MultiDomainForensicsAnalyzer` when no Student failure trace exists yet.
- Mode 3 (`contrastive_abduction`): Highest-signal self-learning mode. Diffs the
  Student's failed move `a_S` against the Teacher's winning move `a_T` on the exact
  same state `s_t`, synthesizing a capacity-aligned corrective bridge thought `z*`
  without verbatim code copying or ungrounded symbol smuggling.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from reasonforge.core.llm_client import ChatModelClient, strip_think_blocks
from reasonforge.core.schema import ActionType, BehavioralForensics, DomainType
from reasonforge.forensics.analyzer import MultiDomainForensicsAnalyzer, extract_technical_identifiers


BLIND_PROPOSAL_SYSTEM_PROMPT = """You are generating an explicit, concise analytical reasoning chain BEFORE taking an action.
Rules:
1. Derive your plan strictly from evidence and constraints present in the task state.
2. Identify potential edge cases, invariants, or tool schema constraints first.
3. Output ONLY the internal reasoning prose (no `<think>` tags, no final code block or JSON tool payload).
4. Keep reasoning compact (60-220 words) so a smaller student model can learn every logical transition."""


ABSTRACTED_ABDUCTION_SYSTEM_PROMPT = """You are reconstructing the latent analytical reasoning that leads from a task state to an expert move.
CRITICAL ANTI-HINDSIGHT RULES:
1. You are given the [TASK STATE] and an [ABSTRACTED BEHAVIORAL INTENT HINT]—NOT the raw final answer.
2. Every premise, file path, variable name, or constraint you cite as existing fact MUST already appear in [TASK STATE].
3. NEVER pre-write verbatim code blocks or raw JSON payloads inside the reasoning. Explain the causal *why* (invariants, edge cases, complexity, eliminated alternatives).
4. Output ONLY the internal reasoning prose (no `<think>` tags, 70-240 words)."""


CONTRASTIVE_ABDUCTION_SYSTEM_PROMPT = """You are a Contrastive Reasoning Bridge Synthesizer training a compact Student model from a stronger Teacher model.
You observe:
- [TASK STATE]: What the agent sees at decision time.
- [STUDENT FAILED ATTEMPT]: What the smaller model tried (and why it failed or fell short).
- [STRUCTURAL BEHAVIORAL DELTAS]: How the stronger Teacher's move differs structurally.
- [ABSTRACTED TEACHER INTENT]: High-level category of the Teacher's winning strategy (with unseen novel symbols masked).

YOUR GOAL:
Write the ideal internal `<think>` monologue that a Student facing ONLY [TASK STATE] at test time could naturally execute to avoid the naive pitfall and arrive at the winning strategy.

STRICT ANTI-LEAKAGE RULES:
1. NEVER mention "the teacher", "the student", "looking at the solution", or hindsight phrases. Write strictly in first-person prospective deliberation ("Let's analyze the constraints...", "A naive approach might..., however...").
2. NEVER smuggle identifiers, magic constants, or file paths that do not exist in [TASK STATE] unless framed explicitly as a hypothesis or new local name being designed.
3. NEVER copy-paste raw code blocks or JSON payloads into the thought.
4. Explicitly consider and rule out the naive trap (represented by the failed attempt) using logic grounded ONLY in [TASK STATE].
5. Keep length between 80 and 250 words for optimal Student token-efficiency. Output ONLY the thought text."""


def _clean_synthesized_thought(raw_text: str) -> str:
    """Strip `<think>` wrappers, accidental fenced code blocks, and placeholder tags."""
    extracted, body = strip_think_blocks(raw_text)
    text = (extracted or body).strip()
    # Remove any closed or unclosed trailing fenced code blocks if synthesizer included one
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"```.*$", "", text, flags=re.DOTALL)
    text = re.sub(r"<DESIGNED_SYM_\d+>", "target_value", text)
    # Neutralize accidental meta references to student/teacher/failed attempt
    text = re.sub(r"\b(?:the\s+)?student(?:'s)?\s+failed\b", "a naive", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:the\s+)?student(?:'s)?\b", "a naive", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:the\s+)?teacher(?:'s)?\b", "a robust", text, flags=re.IGNORECASE)
    text = re.sub(r"\blooking at the (?:provided |target )?(?:answer|patch|solution)\b", "analyzing the problem", text, flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _mask_unseen_identifiers_in_action_preview(action_text: str, unseen_ids: list[str]) -> str:
    """Mask novel identifiers not grounded in state so the synthesizer cannot smuggle them."""
    masked = action_text
    for idx, sym in enumerate(sorted(unseen_ids, key=len, reverse=True)[:25]):
        if len(sym) >= 4:
            masked = re.sub(rf"\b{re.escape(sym)}\b", f"<DESIGNED_SYM_{idx + 1}>", masked)
    # Strip fenced code / long payloads to avoid verbatim code copying into thought
    lines = masked.splitlines()
    if len(lines) > 12:
        masked = "\n".join(lines[:6] + ["  ... [implementation body omitted to prevent verbatim copy] ..."] + lines[-3:])
    return masked


@dataclass
class CandidateThought:
    thought: str
    synthesis_mode: str  # "blind_forward" | "abstracted_abduction" | "contrastive_abduction"
    forensics: BehavioralForensics


class ContrastiveReasoningSynthesizer:
    """Generates hindsight-safe candidate thoughts from behavioral traces."""

    def __init__(
        self,
        synthesizer_client: ChatModelClient,
        forensics_analyzer: MultiDomainForensicsAnalyzer | None = None,
    ) -> None:
        self.client = synthesizer_client
        self.analyzer = forensics_analyzer or MultiDomainForensicsAnalyzer()

    def synthesize_candidates(
        self,
        *,
        domain: DomainType,
        action_type: ActionType,
        state_text: str,
        teacher_action: str,
        student_failed_thought: str | None = None,
        student_failed_action: str | None = None,
        student_failure_feedback: str | None = None,
        prior_observation: str | None = None,
        try_blind_first: bool = True,
        num_abductive_candidates: int = 2,
    ) -> list[CandidateThought]:
        # Strip any accidental <think> block if teacher_action came with partial thoughts
        _, clean_teacher_action = strip_think_blocks(teacher_action)

        forensics = self.analyzer.analyze(
            domain=domain,
            action_type=action_type,
            state_text=state_text,
            target_action=clean_teacher_action,
            student_failed_action=student_failed_action,
            prior_observation=prior_observation,
        )

        candidates: list[CandidateThought] = []

        # Tier A: Blind Forward Proposal (100% immune to hindsight leakage!)
        if try_blind_first:
            blind_msgs = [
                {"role": "system", "content": BLIND_PROPOSAL_SYSTEM_PROMPT},
                {"role": "user", "content": f"[TASK STATE]\n{state_text}"},
            ]
            blind_raw_list = self.client.generate(blind_msgs, temperature=0.3, max_tokens=512, n=1)
            for raw in blind_raw_list:
                extracted, body = strip_think_blocks(raw)
                thought_text = (extracted or body).strip()
                if thought_text and self._blind_thought_aligns_with_forensics(
                    thought_text, clean_teacher_action, state_text
                ):
                    candidates.append(
                        CandidateThought(
                            thought=thought_text,
                            synthesis_mode="blind_forward",
                            forensics=forensics,
                        )
                    )

        # Tier B: Contrastive Behavioral Abduction (when Student failed move is available)
        if student_failed_action:
            masked_preview = _mask_unseen_identifiers_in_action_preview(
                clean_teacher_action, forensics.novel_identifiers_in_action
            )
            deltas_bullet = "\n".join(f"- {d}" for d in forensics.contrastive_deltas) or "- Refined edge-case handling."
            signals_bullet = "\n".join(f"- {s}" for s in forensics.structural_signals) or "- Direct structured execution."
            user_prompt = (
                f"[TASK STATE]\n{state_text}\n\n"
                f"[STUDENT FAILED ATTEMPT]\n"
                f"Naive Thought: {student_failed_thought or '(none)'}\n"
                f"Failed Move:\n{student_failed_action[:1200]}\n"
                f"Failure Signal: {student_failure_feedback or 'Failed verification check.'}\n\n"
                f"[STRUCTURAL BEHAVIORAL DELTAS]\n{deltas_bullet}\n\n"
                f"[ABSTRACTED TEACHER INTENT]\n{forensics.abstracted_intent_hint}\n"
                f"Key Structural Signals:\n{signals_bullet}\n"
                f"Masked Structural Skeleton:\n{masked_preview}"
            )
            msgs = [
                {"role": "system", "content": CONTRASTIVE_ABDUCTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            abducted = self.client.generate(
                msgs,
                temperature=0.4 if num_abductive_candidates > 1 else 0.2,
                max_tokens=340,
                n=num_abductive_candidates,
            )
            for raw in abducted:
                thought_text = _clean_synthesized_thought(raw)
                if thought_text:
                    candidates.append(
                        CandidateThought(
                            thought=thought_text,
                            synthesis_mode="contrastive_abduction",
                            forensics=forensics,
                        )
                    )
        else:
            # Tier B Fallback: Abstracted-Hint Abduction (single teacher trace, no student trace yet)
            signals_bullet = "\n".join(f"- {s}" for s in forensics.structural_signals) or "- Structured target execution."
            user_prompt = (
                f"[TASK STATE]\n{state_text}\n\n"
                f"[ABSTRACTED BEHAVIORAL INTENT HINT]\n{forensics.abstracted_intent_hint}\n"
                f"Structural Properties:\n{signals_bullet}"
            )
            msgs = [
                {"role": "system", "content": ABSTRACTED_ABDUCTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            abducted = self.client.generate(
                msgs,
                temperature=0.35 if num_abductive_candidates > 1 else 0.2,
                max_tokens=600,
                n=num_abductive_candidates,
            )
            for raw in abducted:
                thought_text = _clean_synthesized_thought(raw)
                if thought_text:
                    candidates.append(
                        CandidateThought(
                            thought=thought_text,
                            synthesis_mode="abstracted_abduction",
                            forensics=forensics,
                        )
                    )

        return candidates

    @staticmethod
    def _blind_thought_aligns_with_forensics(
        thought_text: str, teacher_action: str, state_text: str
    ) -> bool:
        """Check if a blind thought already anticipates grounded concepts used in `teacher_action`."""
        state_ids = set(extract_technical_identifiers(state_text))
        action_grounded_ids = set(extract_technical_identifiers(teacher_action)) & state_ids
        if not action_grounded_ids:
            # Fall back to checking if the blind thought discusses edge cases / constraints
            return len(thought_text.split()) >= 35
        thought_ids = set(extract_technical_identifiers(thought_text))
        overlap = len(action_grounded_ids & thought_ids) / max(len(action_grounded_ids), 1)
        return overlap >= 0.4
