"""Universal multi-domain trajectory, behavioral delta, and verification schemas.

Supports code/repo edits, CLI commands, structured MCP/JSON tool calls,
math/SQL/logic derivations, and open-ended research/planning outputs under a
single unified representation without external heavy dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from typing import Any


class DomainType(str, Enum):
    """Supported task domains across deterministic and open-ended tasks."""

    CODE = "code"
    TOOL_MCP = "tool_mcp"
    SHELL = "shell"
    MATH_LOGIC = "math_logic"
    SQL_DATA = "sql_data"
    OPEN_ENDED = "open_ended"


class ActionType(str, Enum):
    """Normalized observable move types."""

    CODE_EDIT = "code_edit"
    SHELL_CMD = "shell_cmd"
    TOOL_CALL = "tool_call"
    QUERY_SEARCH = "query_search"
    FINAL_ANSWER = "final_answer"


class CurriculumRoute(str, Enum):
    """Routing decision from on-policy student rollout outcomes."""

    SKIP_MASTERED = "skip_mastered"        # e.g., 4/4 student rollouts pass
    SELF_GRPO = "self_grpo"                # e.g., 1..3/4 pass (on-support boundary)
    TEACHER_ABDUCTION = "teacher_abduction"  # 0/4 pass (hard blind spot -> query teacher)


@dataclass
class TaskSpec:
    """A unit task in the active self-learning stream."""

    task_id: str
    domain: DomainType
    prompt: str
    context_files: dict[str, str] = field(default_factory=dict)
    tool_schemas: list[dict[str, Any]] = field(default_factory=list)
    # Deterministic verification metadata (unit tests, expected answer, JSON schema, SQL result)
    test_command: str | None = None
    test_code: str | None = None
    expected_answer: str | None = None
    expected_schema: dict[str, Any] | None = None
    reference_solution: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["domain"] = self.domain.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskSpec:
        payload = dict(data)
        payload["domain"] = DomainType(payload["domain"])
        return cls(**payload)


@dataclass
class TrajectoryTurn:
    """Single step (s_t, <think> z_t </think>, a_t, o_t) in any domain."""

    turn_index: int
    state_summary: str
    action_type: ActionType
    action_payload: str
    thought: str | None = None
    observation: str | None = None
    actor: str = "unknown"  # "student" | "teacher" | "human" | "reconstructed"
    metadata: dict[str, Any] = field(default_factory=dict)

    def format_assistant_completion(self, think_open: str = "<think>", think_close: str = "</think>") -> str:
        """Render assistant completion with explicit reasoning block + observable action."""
        clean_thought = (self.thought or "").strip()
        return f"{think_open}\n{clean_thought}\n{think_close}\n{self.action_payload.strip()}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action_type"] = self.action_type.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrajectoryTurn:
        payload = dict(data)
        payload["action_type"] = ActionType(payload["action_type"])
        return cls(**payload)


@dataclass
class Trajectory:
    """Multi-turn interaction trace on a TaskSpec."""

    trajectory_id: str
    task_id: str
    domain: DomainType
    prompt: str
    turns: list[TrajectoryTurn] = field(default_factory=list)
    outcome_passed: bool | None = None
    outcome_score: float = 0.0
    outcome_feedback: str = ""
    actor: str = "student"

    def to_chat_messages(self, include_thoughts: bool = True) -> list[dict[str, Any]]:
        """Export trajectory to ChatML messages with assistant-only loss masks for SFT/OPD."""
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": self.prompt, "trainable": False}
        ]
        for turn in self.turns:
            if include_thoughts and turn.thought is not None:
                content = turn.format_assistant_completion()
            else:
                content = turn.action_payload
            messages.append({"role": "assistant", "content": content, "trainable": True})
            if turn.observation:
                messages.append(
                    {
                        "role": "tool",
                        "content": turn.observation,
                        "trainable": False,  # Mask loss on environment observations!
                    }
                )
        return messages

    def to_json(self) -> str:
        data = asdict(self)
        data["domain"] = self.domain.value
        for idx, t in enumerate(self.turns):
            data["turns"][idx]["action_type"] = t.action_type.value
        return json.dumps(data, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> Trajectory:
        data = json.loads(raw)
        data["domain"] = DomainType(data["domain"])
        data["turns"] = [TrajectoryTurn.from_dict(t) for t in data.get("turns", [])]
        return cls(**data)


@dataclass
class BehavioralForensics:
    """Deterministic structural footprint extracted from a move or (Student vs Teacher) move pair."""

    move_category: str  # "epistemic_exploration" | "constructive_edit" | "corrective_recovery" | "synthesis"
    abstracted_intent_hint: str
    extracted_identifiers: list[str] = field(default_factory=list)
    novel_identifiers_in_action: list[str] = field(default_factory=list)
    structural_signals: list[str] = field(default_factory=list)
    contrastive_deltas: list[str] = field(default_factory=list)
    unified_diff: str = ""


@dataclass
class GateResult:
    """Result of an individual verification gate on a candidate thought."""

    gate_name: str
    passed: bool
    score: float
    details: str
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class ThoughtVerificationReport:
    """Full 4-gate verification report for a reconstructed thought z_t."""

    candidate_thought: str
    passed_all_gates: bool
    synthesis_mode: str  # "blind_forward" | "abstracted_abduction" | "contrastive_abduction"
    gate_results: list[GateResult] = field(default_factory=list)
    composite_utility_score: float = 0.0

    def summary(self) -> str:
        parts = []
        for g in self.gate_results:
            tag = f"{g.gate_name}={'PASS' if g.passed else 'FAIL'}({g.score:.3f})"
            if not g.passed:
                tag += f"[{g.details}]"
            parts.append(tag)
        return f"[{'VERIFIED' if self.passed_all_gates else 'REJECTED'} | mode={self.synthesis_mode}] " + ", ".join(parts)


@dataclass
class RubricCriterion:
    """Atomic, binary checkable criterion for non-verifiable / open-ended domains (POW3R / RaR style)."""

    criterion_id: str
    description: str
    weight: float = 1.0
    is_anti_gaming: bool = False


@dataclass
class OutcomeVerificationResult:
    """Unified task outcome score from either deterministic sandbox or dynamic binary rubric."""

    passed: bool
    score: float  # Normalized in [0.0, 1.0]
    verifier_mode: str  # "code_execution" | "schema_check" | "exact_equivalence" | "dynamic_rubric"
    feedback: str
    rubric_breakdown: dict[str, bool] = field(default_factory=dict)


@dataclass
class ContrastiveTrainingRecord:
    """Verified training example ready for Cold-Start SFT, Contrastive OPD/DPO, or GRPO."""

    record_id: str
    task_id: str
    domain: str
    state_prompt: str
    verified_thought: str
    teacher_action: str
    student_failed_thought: str | None
    student_failed_action: str | None
    synthesis_mode: str
    info_gain_bits: float
    margin_gain: float
    verification_summary: str

    def to_sft_example(self) -> dict[str, Any]:
        """ChatML dictionary with explicit loss-masking metadata for SFT / On-Policy Distillation."""
        completion = f"<think>\n{self.verified_thought.strip()}\n</think>\n{self.teacher_action.strip()}"
        return {
            "id": self.record_id,
            "task_id": self.task_id,
            "domain": self.domain,
            "messages": [
                {"role": "user", "content": self.state_prompt, "trainable": False},
                {"role": "assistant", "content": completion, "trainable": True},
            ],
            "info_gain_bits": self.info_gain_bits,
            "synthesis_mode": self.synthesis_mode,
        }

    def to_dpo_pair(self) -> dict[str, Any] | None:
        """Preference pair (Teacher + Verified Bridge Thought) > (Student Failed Attempt)."""
        if not self.student_failed_action:
            return None
        chosen = f"<think>\n{self.verified_thought.strip()}\n</think>\n{self.teacher_action.strip()}"
        rej_thought = (self.student_failed_thought or "").strip()
        rejected = (
            f"<think>\n{rej_thought}\n</think>\n{self.student_failed_action.strip()}"
            if rej_thought
            else self.student_failed_action.strip()
        )
        return {
            "id": self.record_id,
            "task_id": self.task_id,
            "domain": self.domain,
            "prompt": [{"role": "user", "content": self.state_prompt}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "margin_gain": self.margin_gain,
        }
