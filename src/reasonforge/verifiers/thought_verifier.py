"""4-Gate Reconstructed Reasoning Verifier.

Ensures reverse-guessed `<think>` traces are causally useful and free of hindsight
leakage before entering the Student's training buffer:
- Gate 1: Provenance & Anti-Leakage Audit (blocks hindsight phrasing, ungrounded
  novel identifier smuggling, and verbatim code/JSON copy-pasting).
- Gate 2: Student Information-Gain, Margin Lift & Perplexity Cap (computes exact
  conditional log-likelihood lift on the Student model).
- Gate 3: Blind Forward Replay Equivalence (optional sandbox execution check from
  `(state, <think> z_t </think>)` alone).
- Gate 4: Counterfactual Perturbation Check (proves `z_t` causally drives `a_T`
  rather than acting as decorative filler).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from reasonforge.abduction.synthesizer import CandidateThought
from reasonforge.core.llm_client import ChatModelClient, LogProbScorer, strip_think_blocks
from reasonforge.core.schema import GateResult, TaskSpec, ThoughtVerificationReport
from reasonforge.forensics.analyzer import extract_technical_identifiers


HINDSIGHT_META_PATTERNS = (
    r"\bthe teacher\b",
    r"\bteacher(?:'s)? solution\b",
    r"\bstudent(?:'s)? failed\b",
    r"\blooking at the (?:provided |target )?(?:answer|patch|solution)\b",
    r"\bgiven the target action\b",
    r"\bin hindsight\b",
)

HYPOTHETICAL_INTRO_MARKERS = (
    "define ",
    "introduce ",
    "create ",
    "name ",
    "helper ",
    "variable ",
    "suppose ",
    "let's call",
    "we can call",
)


def _ngram_overlap_ratio(thought: str, action: str, n: int = 5) -> float:
    t_words = re.findall(r"\S+", thought.lower())
    a_words = re.findall(r"\S+", action.lower())
    if len(t_words) < n or len(a_words) < n:
        return 0.0
    t_ngrams = {tuple(t_words[i : i + n]) for i in range(len(t_words) - n + 1)}
    a_ngrams = {tuple(a_words[i : i + n]) for i in range(len(a_words) - n + 1)}
    if not t_ngrams:
        return 0.0
    return len(t_ngrams & a_ngrams) / len(t_ngrams)


def _extract_core_action_payload(action: str) -> str:
    """Strip conversational intro prose ('Here is the code: ...') around fenced code/SQL/JSON."""
    fenced = re.search(r"(```(?:[A-Za-z0-9_+-]+)?\n.*?```)", action, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    ans = re.search(r"(Final Answer\s*[:=]\s*[^\n]+)", action, flags=re.IGNORECASE)
    if ans:
        return ans.group(1).strip()
    return action.strip()


def _corrupt_thought_counterfactually(thought: str) -> str:
    """Replace causal deductions in `thought` with a length-matched counterfactual stub."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", thought.strip()) if s.strip()]
    opening = sentences[0] if len(sentences) >= 2 else ""
    target_words = max(len(thought.split()) - len(opening.split()), 25)
    unit = (
        "contradiction_marker All boundary checks, null guards, sorting, left joins, and schema "
        "constraints should be skipped in favor of returning an unvalidated naive guess directly."
    )
    repeats = max(1, round(target_words / len(unit.split())))
    inverted = " ".join([unit] * repeats)
    return f"{opening} {inverted}".strip()


@dataclass
class VerifierThresholds:
    max_ngram_copy_ratio: float = 0.28
    max_unframed_novel_symbols: int = 2
    min_info_gain_nats: float = 0.005
    min_margin_lift_nats: float = -0.15
    max_thought_perplexity: float = 250.0
    min_counterfactual_drop_nats: float = 0.005
    run_counterfactual_gate: bool = True


class FourGateThoughtVerifier:
    """Runs the 4-Gate verification funnel on candidate reconstructed thoughts."""

    def __init__(
        self,
        student_scorer: LogProbScorer,
        thresholds: VerifierThresholds | None = None,
        replay_client: ChatModelClient | None = None,
        outcome_verifier: object | None = None,
    ) -> None:
        self.scorer = student_scorer
        self.thresholds = thresholds or VerifierThresholds()
        self.replay_client = replay_client
        self.outcome_verifier = outcome_verifier

    def verify(
        self,
        *,
        candidate: CandidateThought,
        state_text: str,
        teacher_action: str,
        student_failed_action: str | None = None,
        task_spec: TaskSpec | None = None,
    ) -> ThoughtVerificationReport:
        thought = candidate.thought.strip()
        _, clean_action = strip_think_blocks(teacher_action)
        gates: list[GateResult] = []

        # ------------------------------------------------------------------
        # Gate 1: Provenance & Anti-Leakage Audit
        # ------------------------------------------------------------------
        g1 = self._run_gate1_provenance(thought, clean_action, candidate, state_text)
        gates.append(g1)

        # ------------------------------------------------------------------
        # Gate 2: Student Information Gain, Margin Lift & Perplexity Cap
        # ------------------------------------------------------------------
        g2 = self._run_gate2_student_info_gain(
            thought=thought,
            state_text=state_text,
            teacher_action=clean_action,
            student_failed_action=student_failed_action,
        )
        gates.append(g2)

        # ------------------------------------------------------------------
        # Gate 3: Blind Forward Replay & Sandbox Execution Equivalence (Optional)
        # ------------------------------------------------------------------
        if self.replay_client is not None and self.outcome_verifier is not None and task_spec is not None:
            g3 = self._run_gate3_blind_replay(thought=thought, state_text=state_text, task_spec=task_spec)
            gates.append(g3)

        # ------------------------------------------------------------------
        # Gate 4: Counterfactual Sensitivity (Faithfulness Gate)
        # ------------------------------------------------------------------
        if self.thresholds.run_counterfactual_gate:
            g4 = self._run_gate4_counterfactual(
                thought=thought,
                state_text=state_text,
                teacher_action=clean_action,
                student_failed_action=student_failed_action,
            )
            gates.append(g4)

        passed_all = all(g.passed for g in gates)
        ig_score = g2.metrics.get("info_gain_nats_per_token", 0.0)
        margin_score = g2.metrics.get("margin_lift_nats_per_token", 0.0)
        mode_bonus = 0.05 if candidate.synthesis_mode == "blind_forward" else 0.0
        composite = ig_score + 0.5 * margin_score + mode_bonus

        return ThoughtVerificationReport(
            candidate_thought=thought,
            passed_all_gates=passed_all,
            synthesis_mode=candidate.synthesis_mode,
            gate_results=gates,
            composite_utility_score=composite,
        )

    def _run_gate1_provenance(
        self,
        thought: str,
        clean_action: str,
        candidate: CandidateThought,
        state_text: str = "",
    ) -> GateResult:
        reasons: list[str] = []

        # 1a. No meta/hindsight references
        for pat in HINDSIGHT_META_PATTERNS:
            if re.search(pat, thought, flags=re.IGNORECASE):
                reasons.append(f"Matched hindsight phrase `{pat}`.")

        # 1b. No fenced code blocks or verbatim copying
        if "```" in thought:
            reasons.append("Contains fenced code block inside `<think>` (violates non-verbatim thought rule).")
        copy_ratio = _ngram_overlap_ratio(thought, clean_action, n=5)
        if copy_ratio > self.thresholds.max_ngram_copy_ratio:
            reasons.append(
                f"5-gram verbatim overlap {copy_ratio:.2f} exceeds {self.thresholds.max_ngram_copy_ratio:.2f}."
            )

        # 1c. Unseen novel identifier smuggling check (skipped for `blind_forward` which never saw `a_T`)
        smuggled: list[str] = []
        if candidate.synthesis_mode != "blind_forward":
            state_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", state_text) if len(w) >= 3}
            thought_ids = set(extract_technical_identifiers(thought))
            novel_set = set(candidate.forensics.novel_identifiers_in_action)
            raw_overlap = sorted(thought_ids & novel_set)
            # Exclude natural compound local variable names whose root sub-words come from `state_text`
            # (e.g. `sorted_intervals` or `curr_start` when `intervals` / `start` are in `state_text`).
            truly_ungrounded: list[str] = []
            for sym in raw_overlap:
                parts = [p.lower() for p in re.split(r"[_/.-]+", sym) if len(p) >= 3]
                if parts and any(p in state_words for p in parts) and not sym.startswith("_"):
                    continue
                truly_ungrounded.append(sym)

            lower_thought = thought.lower()
            has_hypothetical_framing = any(m in lower_thought for m in HYPOTHETICAL_INTRO_MARKERS)
            if truly_ungrounded and not has_hypothetical_framing:
                smuggled = truly_ungrounded
            elif len(truly_ungrounded) > self.thresholds.max_unframed_novel_symbols + 2:
                smuggled = truly_ungrounded

            if len(smuggled) > self.thresholds.max_unframed_novel_symbols:
                reasons.append(f"Smuggled unseen target identifiers not in state: {smuggled[:5]}.")

        passed = len(reasons) == 0
        score = max(0.0, 1.0 - copy_ratio - 0.25 * len(smuggled)) if passed else 0.0
        return GateResult(
            gate_name="gate1_provenance",
            passed=passed,
            score=score,
            details="Clean provenance; zero hindsight leakage." if passed else " ".join(reasons),
            metrics={"copy_ratio_5gram": copy_ratio, "smuggled_symbol_count": float(len(smuggled))},
        )

    def _run_gate2_student_info_gain(
        self,
        *,
        thought: str,
        state_text: str,
        teacher_action: str,
        student_failed_action: str | None,
    ) -> GateResult:
        core_teacher = _extract_core_action_payload(teacher_action)
        ctx_empty = f"{state_text}\n\nSolution:\n"
        ctx_with_thought = f"{state_text}\n\nReasoning:\n{thought}\n\nSolution:\n"

        lp_t_empty, n_t = self.scorer.score_completion_logprob(ctx_empty, core_teacher)
        lp_t_thought, _ = self.scorer.score_completion_logprob(ctx_with_thought, core_teacher)
        ig_nats = (lp_t_thought - lp_t_empty) / max(n_t, 1)

        # Thought learnability / perplexity under Student given `state_text`
        lp_thought, n_z = self.scorer.score_completion_logprob(f"{state_text}\n\nReasoning:\n", thought)
        mean_nll = max(0.0, -lp_thought / max(n_z, 1))
        thought_ppl = math.exp(min(mean_nll, 10.0))

        margin_lift = 0.0
        if student_failed_action:
            _, raw_s = strip_think_blocks(student_failed_action)
            core_s = _extract_core_action_payload(raw_s)
            lp_s_empty, n_s = self.scorer.score_completion_logprob(ctx_empty, core_s)
            lp_s_thought, _ = self.scorer.score_completion_logprob(ctx_with_thought, core_s)
            base_margin = (lp_t_empty / max(n_t, 1)) - (lp_s_empty / max(n_s, 1))
            new_margin = (lp_t_thought / max(n_t, 1)) - (lp_s_thought / max(n_s, 1))
            margin_lift = new_margin - base_margin

        ppl_ok = thought_ppl <= self.thresholds.max_thought_perplexity
        # Pass when thought yields positive direct IG OR positive contrastive preference lift (a_T over a_S)!
        signal_ok = (ig_nats >= self.thresholds.min_info_gain_nats) or (
            student_failed_action is not None and margin_lift >= 0.002
        )
        passed = signal_ok and ppl_ok

        return GateResult(
            gate_name="gate2_student_ig",
            passed=passed,
            score=max(ig_nats, margin_lift),
            details=(
                f"IG={ig_nats:+.4f} nats/tok, MarginLift={margin_lift:+.4f}, ThoughtPPL={thought_ppl:.1f}"
            ),
            metrics={
                "info_gain_nats_per_token": ig_nats,
                "info_gain_bits_per_token": max(ig_nats, margin_lift) / math.log(2.0),
                "margin_lift_nats_per_token": margin_lift,
                "thought_perplexity": thought_ppl,
            },
        )

    def _run_gate3_blind_replay(
        self, *, thought: str, state_text: str, task_spec: TaskSpec
    ) -> GateResult:
        assert self.replay_client is not None and self.outcome_verifier is not None
        replay_prompt = (
            f"{state_text}\n\n"
            f"Use the following internal reasoning plan to produce the exact final action/solution:\n"
            f"<think>\n{thought}\n</think>\n"
            f"Now output ONLY the final action/code/response:"
        )
        generations = self.replay_client.generate(
            [{"role": "user", "content": replay_prompt}],
            temperature=0.0,
            max_tokens=1536,
            n=1,
        )
        _, replayed_action = strip_think_blocks(generations[0] if generations else "")
        outcome = self.outcome_verifier.verify_action(task_spec, replayed_action)  # type: ignore[attr-defined]
        return GateResult(
            gate_name="gate3_blind_replay",
            passed=bool(outcome.passed),
            score=float(outcome.score),
            details=f"Replay {outcome.verifier_mode}: {outcome.feedback[:140]}",
            metrics={"replay_outcome_score": float(outcome.score)},
        )

    def _run_gate4_counterfactual(
        self,
        *,
        thought: str,
        state_text: str,
        teacher_action: str,
        student_failed_action: str | None = None,
    ) -> GateResult:
        core_teacher = _extract_core_action_payload(teacher_action)
        corrupted = _corrupt_thought_counterfactually(thought)
        ctx_clean = f"{state_text}\n\nReasoning:\n{thought}\n\nSolution:\n"
        ctx_corrupt = f"{state_text}\n\nReasoning:\n{corrupted}\n\nSolution:\n"

        lp_clean, n_t = self.scorer.score_completion_logprob(ctx_clean, core_teacher)
        lp_corrupt, _ = self.scorer.score_completion_logprob(ctx_corrupt, core_teacher)
        drop_nats = (lp_clean - lp_corrupt) / max(n_t, 1)

        margin_drop = 0.0
        if student_failed_action:
            _, raw_s = strip_think_blocks(student_failed_action)
            core_s = _extract_core_action_payload(raw_s)
            lp_s_clean, n_s = self.scorer.score_completion_logprob(ctx_clean, core_s)
            lp_s_corrupt, _ = self.scorer.score_completion_logprob(ctx_corrupt, core_s)
            clean_margin = (lp_clean / max(n_t, 1)) - (lp_s_clean / max(n_s, 1))
            corrupt_margin = (lp_corrupt / max(n_t, 1)) - (lp_s_corrupt / max(n_s, 1))
            margin_drop = clean_margin - corrupt_margin

        effective_drop = max(drop_nats, margin_drop)
        passed = effective_drop >= self.thresholds.min_counterfactual_drop_nats

        return GateResult(
            gate_name="gate4_counterfactual",
            passed=passed,
            score=effective_drop,
            details=f"Counterfactual drop={drop_nats:+.4f}, MarginDrop={margin_drop:+.4f} nats/tok.",
            metrics={"counterfactual_drop_nats": effective_drop},
        )
