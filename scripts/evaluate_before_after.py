#!/usr/bin/env python3
"""Evaluate the Mac MLX Student BEFORE vs AFTER ReasonForge Self-Learning LoRA."""

from __future__ import annotations

import argparse
import json

from reasonforge.core.llm_client import MLXModelBackend, strip_think_blocks
from reasonforge.core.schema import TaskSpec
from reasonforge.loop.self_learning_engine import STUDENT_ROLLOUT_SYSTEM_PROMPT, SelfLearningOrchestrator
from reasonforge.verifiers.outcome_verifier import DualModeOutcomeVerifier


def evaluate_model(
    tasks: list[TaskSpec],
    model_path: str,
    adapter_path: str | None = None,
) -> tuple[int, int, int, list[dict[str, object]]]:
    backend = MLXModelBackend(model_path=model_path, adapter_path=adapter_path)
    verifier = DualModeOutcomeVerifier()
    passed_count = 0
    think_tag_count = 0
    details: list[dict[str, object]] = []

    for task in tasks:
        state_prompt = SelfLearningOrchestrator._build_state_prompt(task)
        msgs = [
            {"role": "system", "content": STUDENT_ROLLOUT_SYSTEM_PROMPT},
            {"role": "user", "content": state_prompt},
        ]
        raw = backend.generate(msgs, temperature=0.0, max_tokens=1024, n=1)[0]
        has_explicit_think = "<think>" in raw and "</think>" in raw
        if has_explicit_think:
            think_tag_count += 1
        thought, action = strip_think_blocks(raw)
        res = verifier.verify_action(task, action, teacher_reference=task.reference_solution)
        if res.passed:
            passed_count += 1
        details.append(
            {
                "task_id": task.task_id,
                "domain": task.domain.value,
                "passed": res.passed,
                "score": res.score,
                "has_think_chain": has_explicit_think,
                "thought_words": len((thought or "").split()),
                "feedback": res.feedback[:120],
            }
        )
    return passed_count, think_tag_count, len(tasks), details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-file", required=True)
    parser.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--output-json", default="./runs/live_round_01/eval_comparison.json")
    args = parser.parse_args()

    tasks = [
        TaskSpec.from_dict(json.loads(line))
        for line in open(args.tasks_file, encoding="utf-8")
        if line.strip()
    ]

    print(f"Evaluating BASE Student ({args.model}) without adapter...")
    base_pass, base_think, total, base_details = evaluate_model(tasks, args.model, adapter_path=None)

    print(f"Evaluating SELF-TUNED Student ({args.model} + {args.adapter_path})...")
    tuned_pass, tuned_think, _, tuned_details = evaluate_model(
        tasks, args.model, adapter_path=args.adapter_path
    )

    print("\n=== BEFORE vs AFTER ReasonForge Self-Learning (Greedy Pass@1) ===")
    print(f"Base Student      : {base_pass}/{total} tasks passed ({100*base_pass/total:.1f}%), explicit `<think>` chains: {base_think}/{total}")
    print(f"Self-Tuned Student: {tuned_pass}/{total} tasks passed ({100*tuned_pass/total:.1f}%), explicit `<think>` chains: {tuned_think}/{total}")
    print("\nPer-Task Delta:")
    for b, t in zip(base_details, tuned_details):
        b_str = "PASS" if b["passed"] else "FAIL"
        t_str = "PASS" if t["passed"] else "FAIL"
        print(
            f"  - {b['task_id']:<26} [{b['domain']:<10}]: {b_str} -> {t_str} "
            f"(think: {b['has_think_chain']} -> {t['has_think_chain']}, {t['thought_words']} words)"
        )

    report = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "total_tasks": total,
        "base": {"passed": base_pass, "explicit_think_count": base_think, "details": base_details},
        "tuned": {"passed": tuned_pass, "explicit_think_count": tuned_think, "details": tuned_details},
    }
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
