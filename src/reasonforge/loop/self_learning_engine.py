"""Active Contrastive Self-Learning Orchestrator (Student Mac <-> Teacher PRO 6000 / DGX Spark).

Implements the full closed-loop apprenticeship cycle:
1. Student attempts `k` on-policy rollouts on each task.
2. Dual-Mode Verifier evaluates every Student rollout:
   - `k/k` pass -> `SKIP_MASTERED` (saves Mac training time!)
   - `1..k-1` pass -> `SELF_GRPO` (on-support boundary: stores winning Student rollout & GRPO prompt)
   - `0/k` pass -> `TEACHER_ABDUCTION` (queries the large Teacher on RTX PRO 6000 / DGX Spark,
     validates Teacher's move, runs Contrastive Behavioral Abduction against Student's failed move,
     verifies candidate `<think>` chains through all 4 Gates, and keeps the highest-IG bridge thought).
3. Exports ready-to-train datasets:
   - `mlx_data/{train,valid}.jsonl` (prompt-masked ChatML for immediate `mlx_lm.lora` on Mac)
   - `sft_opd_verified.jsonl` (verified contrastive On-Policy Distillation traces)
   - `dpo_contrastive_pairs.jsonl` (Chosen Teacher+BridgeThought vs Rejected Student attempt)
   - `grpo_boundary_tasks.jsonl` (boundary tasks for self-RL polish)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import subprocess
import sys
import uuid

from reasonforge.abduction.synthesizer import ContrastiveReasoningSynthesizer
from reasonforge.core.llm_client import ChatModelClient, LogProbScorer, strip_think_blocks
from reasonforge.core.schema import (
    ActionType,
    ContrastiveTrainingRecord,
    CurriculumRoute,
    DomainType,
    TaskSpec,
    ThoughtVerificationReport,
)
from reasonforge.verifiers.outcome_verifier import DualModeOutcomeVerifier
from reasonforge.verifiers.thought_verifier import FourGateThoughtVerifier


DOMAIN_TO_DEFAULT_ACTION: dict[DomainType, ActionType] = {
    DomainType.CODE: ActionType.CODE_EDIT,
    DomainType.SHELL: ActionType.SHELL_CMD,
    DomainType.TOOL_MCP: ActionType.TOOL_CALL,
    DomainType.SQL_DATA: ActionType.QUERY_SEARCH,
    DomainType.MATH_LOGIC: ActionType.FINAL_ANSWER,
    DomainType.OPEN_ENDED: ActionType.FINAL_ANSWER,
}

STUDENT_ROLLOUT_SYSTEM_PROMPT = (
    "First reason step-by-step inside `<think>...</think>`, checking edge cases and constraints, "
    "then output your final solution or structured tool call."
)

TEACHER_SOLVE_SYSTEM_PROMPT = (
    "Solve the task accurately and completely. Adhere strictly to any requested code signature, "
    "SQL query requirement, or JSON tool-call schema."
)


@dataclass
class TaskLoopOutcome:
    task_id: str
    domain: str
    route: CurriculumRoute
    student_pass_count: int
    rollout_count: int
    teacher_invoked: bool = False
    teacher_passed_verifier: bool = False
    thought_verified: bool = False
    selected_report: ThoughtVerificationReport | None = None
    training_record: ContrastiveTrainingRecord | None = None


@dataclass
class RoundSummary:
    total_tasks: int = 0
    skipped_mastered: int = 0
    routed_self_grpo: int = 0
    routed_teacher_abduction: int = 0
    verified_contrastive_records: int = 0
    rejected_unverified_thoughts: int = 0
    outcomes: list[TaskLoopOutcome] = field(default_factory=list)
    exported_files: dict[str, str] = field(default_factory=dict)


class SelfLearningOrchestrator:
    """Coordinates Student rollouts, Teacher interventions, 4-Gate verification, and MLX export."""

    def __init__(
        self,
        *,
        student_client: ChatModelClient,
        teacher_client: ChatModelClient,
        student_scorer: LogProbScorer,
        synthesizer: ContrastiveReasoningSynthesizer | None = None,
        outcome_verifier: DualModeOutcomeVerifier | None = None,
        thought_verifier: FourGateThoughtVerifier | None = None,
        rollouts_per_task: int = 4,
        mastered_replay_ratio: float = 0.25,
    ) -> None:
        self.student = student_client
        self.teacher = teacher_client
        self.scorer = student_scorer
        self.synthesizer = synthesizer or ContrastiveReasoningSynthesizer(teacher_client)
        self.outcome_verifier = outcome_verifier or DualModeOutcomeVerifier(rubric_judge_client=teacher_client)
        self.thought_verifier = thought_verifier or FourGateThoughtVerifier(student_scorer=student_scorer)
        self.rollouts_per_task = max(1, rollouts_per_task)
        self.mastered_replay_ratio = max(0.0, min(1.0, mastered_replay_ratio))

    def run_round(self, tasks: list[TaskSpec], output_dir: str) -> RoundSummary:
        summary = RoundSummary(total_tasks=len(tasks))
        opd_records: list[ContrastiveTrainingRecord] = []
        self_positive_mlx_rows: list[dict[str, object]] = []
        grpo_boundary_rows: list[dict[str, object]] = []

        for idx, task in enumerate(tasks, start=1):
            print(f"[{idx}/{len(tasks)}] Processing {task.task_id} ({task.domain.value})...", flush=True)
            outcome = self._process_single_task(task, self_positive_mlx_rows, grpo_boundary_rows)
            print(
                f"    -> route={outcome.route.value}, student_pass={outcome.student_pass_count}/{outcome.rollout_count}, "
                f"thought_verified={outcome.thought_verified}",
                flush=True,
            )
            summary.outcomes.append(outcome)
            if outcome.route == CurriculumRoute.SKIP_MASTERED:
                summary.skipped_mastered += 1
            elif outcome.route == CurriculumRoute.SELF_GRPO:
                summary.routed_self_grpo += 1
            elif outcome.route == CurriculumRoute.TEACHER_ABDUCTION:
                summary.routed_teacher_abduction += 1
                if outcome.thought_verified and outcome.training_record is not None:
                    summary.verified_contrastive_records += 1
                    opd_records.append(outcome.training_record)
                elif outcome.teacher_passed_verifier:
                    summary.rejected_unverified_thoughts += 1

        summary.exported_files = self._export_round_datasets(
            output_dir=output_dir,
            opd_records=opd_records,
            self_positive_mlx_rows=self_positive_mlx_rows,
            grpo_boundary_rows=grpo_boundary_rows,
        )
        return summary

    def _process_single_task(
        self,
        task: TaskSpec,
        self_positive_mlx_rows: list[dict[str, object]],
        grpo_boundary_rows: list[dict[str, object]],
    ) -> TaskLoopOutcome:
        state_prompt = self._build_state_prompt(task)
        student_msgs = [
            {"role": "system", "content": STUDENT_ROLLOUT_SYSTEM_PROMPT},
            {"role": "user", "content": state_prompt},
        ]
        student_raw_rollouts = self.student.generate(
            student_msgs,
            temperature=0.6 if self.rollouts_per_task > 1 else 0.0,
            max_tokens=1536,
            n=self.rollouts_per_task,
        )

        # For open-ended tasks without a static reference, lazily fetch Teacher reference only if needed
        passed_rollouts: list[tuple[str | None, str]] = []
        failed_rollouts: list[tuple[str | None, str, str]] = []

        # Quick check if open-ended needs a reference first
        cached_teacher_ref: str | None = task.reference_solution
        if task.domain == DomainType.OPEN_ENDED and not cached_teacher_ref and not task.metadata.get("rubric_criteria"):
            t_resp = self.teacher.generate(
                [
                    {"role": "system", "content": TEACHER_SOLVE_SYSTEM_PROMPT},
                    {"role": "user", "content": state_prompt},
                ],
                temperature=0.1,
                max_tokens=1536,
                n=1,
            )
            _, cached_teacher_ref = strip_think_blocks(t_resp[0] if t_resp else "")

        for raw in student_raw_rollouts:
            s_thought, s_action = strip_think_blocks(raw)
            ver = self.outcome_verifier.verify_action(
                task, s_action, teacher_reference=cached_teacher_ref
            )
            if ver.passed:
                passed_rollouts.append((s_thought, s_action))
            else:
                failed_rollouts.append((s_thought, s_action, ver.feedback))

        pass_count = len(passed_rollouts)

        # Route 1: Already mastered (all rollouts pass) -> keep lightweight replay sample to prevent forgetting!
        if pass_count == len(student_raw_rollouts):
            if passed_rollouts and self.mastered_replay_ratio > 0.0:
                # Deterministic sub-sampling by task hash so mastered schemas never regress during LoRA updates
                keep = (hash(task.task_id) % 100) < int(self.mastered_replay_ratio * 100)
                if keep:
                    m_thought, m_action = passed_rollouts[0]
                    m_comp = f"<think>\n{m_thought}\n</think>\n{m_action}" if m_thought else m_action
                    self_positive_mlx_rows.append(
                        {
                            "messages": [
                                {"role": "user", "content": state_prompt},
                                {"role": "assistant", "content": m_comp},
                            ]
                        }
                    )
            return TaskLoopOutcome(
                task_id=task.task_id,
                domain=task.domain.value,
                route=CurriculumRoute.SKIP_MASTERED,
                student_pass_count=pass_count,
                rollout_count=len(student_raw_rollouts),
            )

        # Route 2: Boundary task (1..k-1 pass) -> Student already has winning path on-support!
        if pass_count > 0:
            win_thought, win_action = passed_rollouts[0]
            completion = (
                f"<think>\n{win_thought}\n</think>\n{win_action}"
                if win_thought
                else win_action
            )
            self_positive_mlx_rows.append(
                {
                    "messages": [
                        {"role": "user", "content": state_prompt},
                        {"role": "assistant", "content": completion},
                    ]
                }
            )
            grpo_boundary_rows.append(
                {
                    "task_id": task.task_id,
                    "domain": task.domain.value,
                    "prompt": [{"role": "user", "content": state_prompt}],
                }
            )
            return TaskLoopOutcome(
                task_id=task.task_id,
                domain=task.domain.value,
                route=CurriculumRoute.SELF_GRPO,
                student_pass_count=pass_count,
                rollout_count=len(student_raw_rollouts),
            )

        # Route 3: Hard failure (0/k pass) -> Query Teacher + Contrastive Behavioral Abduction!
        s_fail_thought, s_fail_action, s_fail_feedback = failed_rollouts[0]
        if cached_teacher_ref:
            clean_teacher_action = cached_teacher_ref
        else:
            teacher_generations = self.teacher.generate(
                [
                    {"role": "system", "content": TEACHER_SOLVE_SYSTEM_PROMPT},
                    {"role": "user", "content": state_prompt},
                ],
                temperature=0.1,
                max_tokens=550,
                n=1,
            )
            _, clean_teacher_action = strip_think_blocks(
                teacher_generations[0] if teacher_generations else ""
            )

        # Verify that the Teacher's move itself passes the Dual-Mode Outcome Verifier!
        teacher_ver = self.outcome_verifier.verify_action(
            task, clean_teacher_action, teacher_reference=clean_teacher_action
        )
        if not teacher_ver.passed:
            print(f"      [warn] Teacher move failed verifier: {teacher_ver.feedback[:120]}", flush=True)
            return TaskLoopOutcome(
                task_id=task.task_id,
                domain=task.domain.value,
                route=CurriculumRoute.TEACHER_ABDUCTION,
                student_pass_count=0,
                rollout_count=len(student_raw_rollouts),
                teacher_invoked=True,
                teacher_passed_verifier=False,
            )

        # Reverse-guess reasoning via Contrastive Behavioral Abduction (skip redundant blind call when s_fail_action exists)
        candidates = self.synthesizer.synthesize_candidates(
            domain=task.domain,
            action_type=DOMAIN_TO_DEFAULT_ACTION[task.domain],
            state_text=state_prompt,
            teacher_action=clean_teacher_action,
            student_failed_thought=s_fail_thought,
            student_failed_action=s_fail_action,
            student_failure_feedback=s_fail_feedback,
            try_blind_first=(s_fail_action is None),
            num_abductive_candidates=1,
        )

        verified_reports: list[ThoughtVerificationReport] = []
        all_reports: list[ThoughtVerificationReport] = []
        for cand in candidates:
            rep = self.thought_verifier.verify(
                candidate=cand,
                state_text=state_prompt,
                teacher_action=clean_teacher_action,
                student_failed_action=s_fail_action,
                task_spec=task,
            )
            all_reports.append(rep)
            if rep.passed_all_gates:
                verified_reports.append(rep)

        if not verified_reports:
            best_failed = max(all_reports, key=lambda r: r.composite_utility_score) if all_reports else None
            return TaskLoopOutcome(
                task_id=task.task_id,
                domain=task.domain.value,
                route=CurriculumRoute.TEACHER_ABDUCTION,
                student_pass_count=0,
                rollout_count=len(student_raw_rollouts),
                teacher_invoked=True,
                teacher_passed_verifier=True,
                thought_verified=False,
                selected_report=best_failed,
            )

        best_report = max(verified_reports, key=lambda r: r.composite_utility_score)
        g2_metrics = next(
            (g.metrics for g in best_report.gate_results if g.gate_name == "gate2_student_ig"),
            {},
        )
        record = ContrastiveTrainingRecord(
            record_id=f"rf_{uuid.uuid4().hex[:10]}",
            task_id=task.task_id,
            domain=task.domain.value,
            state_prompt=state_prompt,
            verified_thought=best_report.candidate_thought,
            teacher_action=clean_teacher_action,
            student_failed_thought=s_fail_thought,
            student_failed_action=s_fail_action,
            synthesis_mode=best_report.synthesis_mode,
            info_gain_bits=float(g2_metrics.get("info_gain_bits_per_token", 0.0)),
            margin_gain=float(g2_metrics.get("margin_lift_nats_per_token", 0.0)),
            verification_summary=best_report.summary(),
        )
        return TaskLoopOutcome(
            task_id=task.task_id,
            domain=task.domain.value,
            route=CurriculumRoute.TEACHER_ABDUCTION,
            student_pass_count=0,
            rollout_count=len(student_raw_rollouts),
            teacher_invoked=True,
            teacher_passed_verifier=True,
            thought_verified=True,
            selected_report=best_report,
            training_record=record,
        )

    @staticmethod
    def _build_state_prompt(task: TaskSpec) -> str:
        sections = [task.prompt.strip()]
        if task.context_files:
            file_blobs = [f"### File: {p}\n```\n{c.strip()}\n```" for p, c in task.context_files.items()]
            sections.append("Context Files:\n" + "\n\n".join(file_blobs))
        if task.tool_schemas:
            sections.append("Available Tool Schemas:\n" + json.dumps(task.tool_schemas, indent=2))
        return "\n\n".join(sections)

    @staticmethod
    def _export_round_datasets(
        *,
        output_dir: str,
        opd_records: list[ContrastiveTrainingRecord],
        self_positive_mlx_rows: list[dict[str, object]],
        grpo_boundary_rows: list[dict[str, object]],
    ) -> dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)
        mlx_dir = os.path.join(output_dir, "mlx_data")
        os.makedirs(mlx_dir, exist_ok=True)

        sft_path = os.path.join(output_dir, "sft_opd_verified.jsonl")
        dpo_path = os.path.join(output_dir, "dpo_contrastive_pairs.jsonl")
        grpo_path = os.path.join(output_dir, "grpo_boundary_tasks.jsonl")
        mlx_train_path = os.path.join(mlx_dir, "train.jsonl")
        mlx_valid_path = os.path.join(mlx_dir, "valid.jsonl")

        mlx_all_rows: list[dict[str, object]] = list(self_positive_mlx_rows)

        with open(sft_path, "w", encoding="utf-8") as fsft, open(dpo_path, "w", encoding="utf-8") as fdpo:
            for rec in opd_records:
                sft_obj = rec.to_sft_example()
                fsft.write(json.dumps(sft_obj, ensure_ascii=False) + "\n")
                # Strip custom `trainable` flag for native `mlx_lm.lora` (`mask_prompt: true` handles it!)
                mlx_all_rows.append(
                    {
                        "messages": [
                            {"role": m["role"], "content": m["content"]}
                            for m in sft_obj["messages"]
                        ]
                    }
                )
                dpo_obj = rec.to_dpo_pair()
                if dpo_obj is not None:
                    fdpo.write(json.dumps(dpo_obj, ensure_ascii=False) + "\n")

        with open(grpo_path, "w", encoding="utf-8") as fgrpo:
            for row in grpo_boundary_rows:
                fgrpo.write(json.dumps(row, ensure_ascii=False) + "\n")

        # Split train / valid for `mlx_lm.lora` (at least 1 row in valid when non-empty)
        if mlx_all_rows:
            if len(mlx_all_rows) == 1:
                train_rows, valid_rows = mlx_all_rows, mlx_all_rows
            else:
                split_idx = max(1, int(len(mlx_all_rows) * 0.9))
                if split_idx == len(mlx_all_rows):
                    split_idx = len(mlx_all_rows) - 1
                train_rows = mlx_all_rows[:split_idx]
                valid_rows = mlx_all_rows[split_idx:]
        else:
            train_rows, valid_rows = [], []

        with open(mlx_train_path, "w", encoding="utf-8") as ftr:
            for row in train_rows:
                ftr.write(json.dumps(row, ensure_ascii=False) + "\n")
        with open(mlx_valid_path, "w", encoding="utf-8") as fva:
            for row in valid_rows:
                fva.write(json.dumps(row, ensure_ascii=False) + "\n")

        return {
            "sft_opd_verified": sft_path,
            "dpo_contrastive_pairs": dpo_path,
            "grpo_boundary_tasks": grpo_path,
            "mlx_train": mlx_train_path,
            "mlx_valid": mlx_valid_path,
        }


def run_mac_mlx_lora_training(mlx_config_yaml: str) -> int:
    """Invoke Apple Silicon Metal `mlx_lm lora` using the generated LoRA-Without-Regret config."""
    from reasonforge.core.llm_client import ensure_writable_hf_cache

    ensure_writable_hf_cache()
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--config", mlx_config_yaml]
    proc = subprocess.run(cmd, check=False, env=os.environ.copy())
    return proc.returncode
