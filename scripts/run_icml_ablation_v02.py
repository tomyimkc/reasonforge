#!/usr/bin/env python3
"""Controlled 4-Arm ICML-2026 Ablation Runner (`Ablation v0.2`).

Compares 4 strictly controlled arms under identical base weights, task exposure,
LoRA rank/LR/layers, and best-validation-loss checkpoint selection:
  - Arm 0 (`base`)                 : Untuned Student model
  - Arm 1 (`action_only_sft`)      : Teacher winning action `a_T` WITHOUT `<think>`
  - Arm 2 (`naive_unfiltered_cot`) : Unmasked hindsight rationalization WITHOUT 4-Gate filter
  - Arm 3 (`reasonforge_4gate`)    : Contrastive Abduction + 4-Gate Neural Verification (Ours)

Evaluates all 4 arms greedily (`temperature=0.0`) on the strictly disjoint 40-task
Held-Out Benchmark (`10` Python, `10` SQL, `10` MCP Tools, `10` Math) and outputs
exact 95% Wilson CIs + 4,000-resample paired bootstrap CIs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any

from reasonforge.abduction.synthesizer import ContrastiveReasoningSynthesizer
from reasonforge.core.llm_client import (
    MLXModelBackend,
    OpenAICompatibleClient,
    ensure_writable_hf_cache,
    strip_think_blocks,
)
from reasonforge.core.schema import DomainType, TaskSpec
from reasonforge.icml_recorder import paired_bootstrap_diff_ci_95, sha256_file, wilson_ci_95
from reasonforge.loop.hardware_profiles import MacStudentProfile
from reasonforge.loop.self_learning_engine import (
    DOMAIN_TO_DEFAULT_ACTION,
    STUDENT_ROLLOUT_SYSTEM_PROMPT,
    TEACHER_SOLVE_SYSTEM_PROMPT,
    SelfLearningOrchestrator,
)
from reasonforge.verifiers.outcome_verifier import DualModeOutcomeVerifier
from reasonforge.verifiers.thought_verifier import FourGateThoughtVerifier

NAIVE_RATIONALIZATION_PROMPT = (
    "Given the user task and the exact solution below, write a short step-by-step "
    "reasoning paragraph (80-180 words, plain prose, no `<think>` tags) explaining how to "
    "get that exact solution."
)

ACTION_ONLY_SYSTEM_PROMPT = (
    "Solve the task accurately and output your final code block, SQL query, JSON tool call, or answer."
)


def write_mlx_split(rows: list[dict[str, Any]], mlx_dir: str) -> None:
    os.makedirs(mlx_dir, exist_ok=True)
    if len(rows) <= 2:
        tr, va = rows, rows
    else:
        cut = max(1, int(len(rows) * 0.85))
        if cut >= len(rows):
            cut = len(rows) - 1
        tr, va = rows[:cut], rows[cut:]
    with open(os.path.join(mlx_dir, "train.jsonl"), "w", encoding="utf-8") as ft:
        for r in tr:
            ft.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(mlx_dir, "valid.jsonl"), "w", encoding="utf-8") as fv:
        for r in va:
            fv.write(json.dumps(r, ensure_ascii=False) + "\n")


def train_mlx_arm_with_best_val(
    *,
    arm_name: str,
    student_model: str,
    rows: list[dict[str, Any]],
    arm_dir: str,
    iters: int = 45,
) -> dict[str, Any]:
    ensure_writable_hf_cache()
    mlx_data_dir = os.path.join(arm_dir, "mlx_data")
    adapter_dir = os.path.join(arm_dir, "adapters")
    os.makedirs(adapter_dir, exist_ok=True)
    write_mlx_split(rows, mlx_data_dir)

    profile = MacStudentProfile(
        profile_id=arm_name,
        mac_tier=f"ICML Ablation Arm: {arm_name}",
        mlx_model=student_model,
        is_moe=("A3B" in student_model or "MoE" in student_model),
        batch_size=1,
        lora_rank=32,
        lora_scale=2.0,
        learning_rate=3.0e-5,
        max_seq_length=4096,
        notes="Controlled ICML v0.2 ablation arm with best-val-loss checkpoint selection.",
    )
    yaml_text = profile.render_mlx_lora_yaml(
        data_dir=mlx_data_dir,
        adapter_dir=adapter_dir,
        iters=iters,
    )
    # Evaluate & checkpoint every 15 steps for clean early-stopping selection
    yaml_text = yaml_text.replace("steps_per_eval: 25", "steps_per_eval: 15").replace(
        "save_every: 25", "save_every: 15"
    )
    cfg_path = os.path.join(arm_dir, "mlx_lora_config.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    print(f"\n[Train {arm_name}] Launching MLX LoRA ({len(rows)} rows, {iters} iters)...", flush=True)
    proc = subprocess.run(
        [sys.executable, "-m", "mlx_lm", "lora", "--config", cfg_path],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    log_text = proc.stdout + "\n" + proc.stderr
    with open(os.path.join(arm_dir, "train.log"), "w", encoding="utf-8") as flog:
        flog.write(log_text)
    if proc.returncode != 0:
        raise RuntimeError(f"MLX LoRA failed on {arm_name}:\n{log_text[-1200:]}")

    # Strip ANSI escape codes emitted by Rich before parsing train/val loss curves!
    clean_log = re.sub(r"\x1b\[[0-9;]*m", "", log_text)
    curve: list[dict[str, float]] = []
    best_step = iters
    best_val = float("inf")
    for line in clean_log.splitlines():
        m_val = re.search(r"^\s*(\d+)\s+val\s+([0-9.]+)", line)
        if m_val:
            step_i = int(m_val.group(1))
            val_f = float(m_val.group(2))
            curve.append({"iter": step_i, "val_loss": val_f})
            ckpt_candidate = os.path.join(adapter_dir, f"{step_i:07d}_adapters.safetensors")
            if step_i >= 15 and os.path.isfile(ckpt_candidate) and val_f <= best_val:
                best_val = val_f
                best_step = step_i
        m_tr = re.search(r"^\s*(\d+)\s+([0-9.]+)\s+[▼▲]", line)
        if m_tr:
            curve.append({"iter": int(m_tr.group(1)), "train_loss": float(m_tr.group(2))})

    chosen_ckpt = os.path.join(adapter_dir, f"{best_step:07d}_adapters.safetensors")
    final_ckpt = os.path.join(adapter_dir, "adapters.safetensors")
    if os.path.isfile(chosen_ckpt):
        shutil.copyfile(chosen_ckpt, final_ckpt)
    print(
        f"[Train {arm_name}] Selected best-val checkpoint step={best_step} (val_loss={best_val:.4f})",
        flush=True,
    )
    return {
        "arm": arm_name,
        "selected_step": best_step,
        "best_val_loss": round(best_val, 4) if best_val < 1e9 else None,
        "curve": curve,
        "adapter_dir": adapter_dir,
        "adapter_sha256": sha256_file(final_ckpt),
    }


def evaluate_arm_on_heldout(
    *,
    arm_name: str,
    tasks: list[TaskSpec],
    student_model: str,
    adapter_dir: str | None,
    use_think_prompt: bool,
) -> dict[str, Any]:
    print(f"[Eval {arm_name}] Running greedy Pass@1 across {len(tasks)} unseen tasks...", flush=True)
    backend = MLXModelBackend(model_path=student_model, adapter_path=adapter_dir)
    verifier = DualModeOutcomeVerifier()
    sys_prompt = STUDENT_ROLLOUT_SYSTEM_PROMPT if use_think_prompt else ACTION_ONLY_SYSTEM_PROMPT

    passed_flags: list[bool] = []
    think_count = 0
    by_domain: dict[str, list[bool]] = {}
    task_rows: list[dict[str, Any]] = []

    for task in tasks:
        state_prompt = SelfLearningOrchestrator._build_state_prompt(task)
        raw = backend.generate(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": state_prompt}],
            temperature=0.0,
            max_tokens=900,
            n=1,
        )[0]
        has_think = "<think>" in raw and "</think>" in raw
        if has_think:
            think_count += 1
        thought, action = strip_think_blocks(raw)
        res = verifier.verify_action(task, action, teacher_reference=task.reference_solution)
        ok = bool(res.passed)
        passed_flags.append(ok)
        by_domain.setdefault(task.domain.value, []).append(ok)
        task_rows.append(
            {
                "task_id": task.task_id,
                "domain": task.domain.value,
                "passed": ok,
                "has_think": has_think,
                "thought_words": len((thought or "").split()),
            }
        )

    total = len(tasks)
    passed = sum(1 for x in passed_flags if x)
    ci = wilson_ci_95(passed, total)
    domain_summary = {
        dom: {
            "passed": sum(1 for v in vals if v),
            "total": len(vals),
            "pass_rate": round(sum(1 for v in vals if v) / max(len(vals), 1), 4),
        }
        for dom, vals in sorted(by_domain.items())
    }
    print(
        f"    -> {arm_name}: {passed}/{total} ({100*passed/total:.1f}%) "
        f"95% CI [{100*ci[0]:.1f}%, {100*ci[1]:.1f}%], <think>={think_count}/{total}",
        flush=True,
    )
    return {
        "arm": arm_name,
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / max(total, 1), 4),
        "wilson_95_ci": list(ci),
        "explicit_think_count": think_count,
        "domain_breakdown": domain_summary,
        "passed_flags": passed_flags,
        "tasks": task_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="examples/ablation_v02_train_24.jsonl")
    parser.add_argument("--heldout-file", default="examples/ablation_v02_heldout_40.jsonl")
    parser.add_argument("--student-model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    parser.add_argument("--teacher-url", required=True)
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--output-dir", default="./runs/ablation_v02")
    parser.add_argument("--iters", type=int, default=45)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    train_tasks = [
        TaskSpec.from_dict(json.loads(ln))
        for ln in open(args.train_file, encoding="utf-8")
        if ln.strip()
    ]
    heldout_tasks = [
        TaskSpec.from_dict(json.loads(ln))
        for ln in open(args.heldout_file, encoding="utf-8")
        if ln.strip()
    ]

    student_backend = MLXModelBackend(model_path=args.student_model)
    teacher_client = OpenAICompatibleClient(
        model=args.teacher_model,
        base_url=args.teacher_url,
        api_key="EMPTY",
        timeout_sec=240.0,
    )
    outcome_verifier = DualModeOutcomeVerifier(rubric_judge_client=teacher_client)
    synthesizer = ContrastiveReasoningSynthesizer(teacher_client)
    thought_verifier = FourGateThoughtVerifier(student_scorer=student_backend)

    arm1_rows: list[dict[str, Any]] = []
    arm2_rows: list[dict[str, Any]] = []
    arm3_rows: list[dict[str, Any]] = []
    verified_traces_manifest: list[dict[str, Any]] = []

    mastered_cnt = 0
    boundary_cnt = 0
    blindspot_cnt = 0
    verified_4gate_cnt = 0

    print(f"=== Stage 1: On-Policy Triage & Teacher Capture ({len(train_tasks)} tasks) ===", flush=True)
    for idx, task in enumerate(train_tasks, start=1):
        state_prompt = SelfLearningOrchestrator._build_state_prompt(task)
        rollouts = student_backend.generate(
            [
                {"role": "system", "content": STUDENT_ROLLOUT_SYSTEM_PROMPT},
                {"role": "user", "content": state_prompt},
            ],
            temperature=0.6,
            max_tokens=900,
            n=2,
        )
        passed_r: list[tuple[str | None, str]] = []
        failed_r: list[tuple[str | None, str, str]] = []
        for r in rollouts:
            st, sa = strip_think_blocks(r)
            v = outcome_verifier.verify_action(task, sa, teacher_reference=task.reference_solution)
            if v.passed:
                passed_r.append((st, sa))
            else:
                failed_r.append((st, sa, v.feedback))

        if len(passed_r) == 2:
            mastered_cnt += 1
            print(f"  [{idx:02d}/24] {task.task_id:<28} -> MASTERED (2/2, skipped)", flush=True)
            continue

        if len(passed_r) == 1:
            boundary_cnt += 1
        else:
            blindspot_cnt += 1

        # Both 0/2 blindspots AND 1/2 unstable boundary tasks have at least 1 failed rollout `failed_r[0]`!
        # Using Contrastive Abduction across BOTH ensures 100% consistent `<think>...</think>` formatting
        # (eliminating mixed no-think/think format conflict) with matching train/eval system prompts.
        s_fail_t, s_fail_a, s_fail_fb = failed_r[0]
        if task.reference_solution and task.domain == DomainType.SQL_DATA:
            clean_t_action = f"```sql\n{task.reference_solution}\n```"
        elif len(passed_r) == 1 and passed_r[0][1]:
            # Still query the 32B Teacher for canonical clean formatting across all 3 arms
            t_out = teacher_client.generate(
                [
                    {"role": "system", "content": TEACHER_SOLVE_SYSTEM_PROMPT},
                    {"role": "user", "content": state_prompt},
                ],
                temperature=0.1,
                max_tokens=600,
                n=1,
            )
            _, clean_t_action = strip_think_blocks(t_out[0] if t_out else "")
            t_check = outcome_verifier.verify_action(task, clean_t_action, teacher_reference=task.reference_solution or clean_t_action)
            if not t_check.passed:
                clean_t_action = passed_r[0][1]
        else:
            t_out = teacher_client.generate(
                [
                    {"role": "system", "content": TEACHER_SOLVE_SYSTEM_PROMPT},
                    {"role": "user", "content": state_prompt},
                ],
                temperature=0.1,
                max_tokens=600,
                n=1,
            )
            _, clean_t_action = strip_think_blocks(t_out[0] if t_out else "")

        t_ver = outcome_verifier.verify_action(task, clean_t_action, teacher_reference=task.reference_solution or clean_t_action)
        if not t_ver.passed:
            print(f"  [{idx:02d}/24] {task.task_id:<28} -> TEACHER_SKIP ({t_ver.feedback[:60]})", flush=True)
            continue

        # Arm 1: Action-Only SFT (exact matching ACTION_ONLY_SYSTEM_PROMPT, no <think>)
        arm1_rows.append(
            {
                "messages": [
                    {"role": "system", "content": ACTION_ONLY_SYSTEM_PROMPT},
                    {"role": "user", "content": state_prompt},
                    {"role": "assistant", "content": clean_t_action},
                ]
            }
        )

        # Arm 2: Unfiltered Naive Hindsight Rationalization (sees raw unmasked a_T, zero gates!)
        naive_resp = teacher_client.generate(
            [
                {"role": "system", "content": NAIVE_RATIONALIZATION_PROMPT},
                {"role": "user", "content": f"[TASK]\n{state_prompt}\n\n[EXACT SOLUTION]\n{clean_t_action}"},
            ],
            temperature=0.3,
            max_tokens=280,
            n=1,
        )
        _, naive_thought = strip_think_blocks(naive_resp[0] if naive_resp else "")
        arm2_rows.append(
            {
                "messages": [
                    {"role": "system", "content": STUDENT_ROLLOUT_SYSTEM_PROMPT},
                    {"role": "user", "content": state_prompt},
                    {"role": "assistant", "content": f"<think>\n{naive_thought.strip()}\n</think>\n{clean_t_action}"},
                ]
            }
        )

        # Arm 3: ReasonForge Contrastive Abduction + 4-Gate Neural Verification (up to 2 tries)
        cands = synthesizer.synthesize_candidates(
            domain=task.domain,
            action_type=DOMAIN_TO_DEFAULT_ACTION[task.domain],
            state_text=state_prompt,
            teacher_action=clean_t_action,
            student_failed_thought=s_fail_t,
            student_failed_action=s_fail_a,
            student_failure_feedback=s_fail_fb,
            try_blind_first=False,
            num_abductive_candidates=2,
        )
        verified_reps = []
        for c in cands:
            rep = thought_verifier.verify(
                candidate=c,
                state_text=state_prompt,
                teacher_action=clean_t_action,
                student_failed_action=s_fail_a,
                task_spec=task,
            )
            if rep.passed_all_gates:
                verified_reps.append(rep)

        if verified_reps:
            verified_4gate_cnt += 1
            best_rep = max(verified_reps, key=lambda r: r.composite_utility_score)
            arm3_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": STUDENT_ROLLOUT_SYSTEM_PROMPT},
                        {"role": "user", "content": state_prompt},
                        {
                            "role": "assistant",
                            "content": f"<think>\n{best_rep.candidate_thought}\n</think>\n{clean_t_action}",
                        },
                    ]
                }
            )
            g2m = next((g.metrics for g in best_rep.gate_results if g.gate_name == "gate2_student_ig"), {})
            verified_traces_manifest.append(
                {
                    "record_id": f"v02_{task.task_id}",
                    "task_id": task.task_id,
                    "domain": task.domain.value,
                    "synthesis_mode": best_rep.synthesis_mode,
                    "info_gain_bits_per_tok": round(float(g2m.get("info_gain_bits_per_token", 0.0)), 4),
                    "margin_gain_nats_per_tok": round(float(g2m.get("margin_lift_nats_per_token", 0.0)), 4),
                    "prompt": state_prompt,
                    "student_failed_attempt": s_fail_a,
                    "reconstructed_thought": best_rep.candidate_thought,
                    "teacher_winning_action": clean_t_action,
                }
            )
            print(
                f"  [{idx:02d}/24] {task.task_id:<28} -> BLINDSPOT -> 4-GATE VERIFIED ({best_rep.summary()})",
                flush=True,
            )
        else:
            print(f"  [{idx:02d}/24] {task.task_id:<28} -> BLINDSPOT -> REJECTED BY 4-GATE FILTER", flush=True)

    # Free pre-training MLX backend reference before subprocess LoRA runs
    del student_backend

    # Stage 2: Train all 3 LoRA arms cleanly
    train_meta_1 = train_mlx_arm_with_best_val(
        arm_name="arm1_action_only_sft",
        student_model=args.student_model,
        rows=arm1_rows,
        arm_dir=os.path.join(args.output_dir, "arm1_action_only_sft"),
        iters=args.iters,
    )
    train_meta_2 = train_mlx_arm_with_best_val(
        arm_name="arm2_naive_unfiltered_cot",
        student_model=args.student_model,
        rows=arm2_rows,
        arm_dir=os.path.join(args.output_dir, "arm2_naive_unfiltered_cot"),
        iters=args.iters,
    )
    train_meta_3 = train_mlx_arm_with_best_val(
        arm_name="arm3_reasonforge_4gate",
        student_model=args.student_model,
        rows=arm3_rows,
        arm_dir=os.path.join(args.output_dir, "arm3_reasonforge_4gate"),
        iters=args.iters,
    )

    # Stage 3: Evaluate all 4 arms on the 40 unseen held-out tasks!
    eval_arm0 = evaluate_arm_on_heldout(
        arm_name="arm0_base",
        tasks=heldout_tasks,
        student_model=args.student_model,
        adapter_dir=None,
        use_think_prompt=True,
    )
    eval_arm1 = evaluate_arm_on_heldout(
        arm_name="arm1_action_only_sft",
        tasks=heldout_tasks,
        student_model=args.student_model,
        adapter_dir=train_meta_1["adapter_dir"],
        use_think_prompt=False,
    )
    eval_arm2 = evaluate_arm_on_heldout(
        arm_name="arm2_naive_unfiltered_cot",
        tasks=heldout_tasks,
        student_model=args.student_model,
        adapter_dir=train_meta_2["adapter_dir"],
        use_think_prompt=True,
    )
    eval_arm3 = evaluate_arm_on_heldout(
        arm_name="arm3_reasonforge_4gate",
        tasks=heldout_tasks,
        student_model=args.student_model,
        adapter_dir=train_meta_3["adapter_dir"],
        use_think_prompt=True,
    )

    # Paired bootstrap comparisons (ReasonForge Arm 3 vs each baseline!)
    vs_base = paired_bootstrap_diff_ci_95(eval_arm0["passed_flags"], eval_arm3["passed_flags"])
    vs_action_sft = paired_bootstrap_diff_ci_95(eval_arm1["passed_flags"], eval_arm3["passed_flags"])
    vs_naive_cot = paired_bootstrap_diff_ci_95(eval_arm2["passed_flags"], eval_arm3["passed_flags"])

    ablation_summary = {
        "schema": "reasonforge.icml2026.ablation.v2",
        "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "student_model": args.student_model,
        "teacher_model": args.teacher_model,
        "train_pool_size": len(train_tasks),
        "heldout_eval_size": len(heldout_tasks),
        "triage_counts": {
            "mastered_2_of_2": mastered_cnt,
            "boundary_1_of_2": boundary_cnt,
            "blindspot_0_of_2": blindspot_cnt,
            "verified_4gate_admitted": verified_4gate_cnt,
        },
        "training_runs": {
            "arm1_action_only_sft": train_meta_1,
            "arm2_naive_unfiltered_cot": train_meta_2,
            "arm3_reasonforge_4gate": train_meta_3,
        },
        "arms": {
            k: {ek: ev for ek, ev in e.items() if ek != "passed_flags"}
            for k, e in [
                ("arm0_base", eval_arm0),
                ("arm1_action_only_sft", eval_arm1),
                ("arm2_naive_unfiltered_cot", eval_arm2),
                ("arm3_reasonforge_4gate", eval_arm3),
            ]
        },
        "paired_significance_vs_reasonforge": {
            "vs_base": {"mean_lift": vs_base[0], "bootstrap_95_ci": [vs_base[1], vs_base[2]]},
            "vs_action_only_sft": {
                "mean_lift": vs_action_sft[0],
                "bootstrap_95_ci": [vs_action_sft[1], vs_action_sft[2]],
            },
            "vs_naive_unfiltered_cot": {
                "mean_lift": vs_naive_cot[0],
                "bootstrap_95_ci": [vs_naive_cot[1], vs_naive_cot[2]],
            },
        },
        "verified_abduction_traces": verified_traces_manifest,
    }

    out_json = os.path.join(args.output_dir, "ablation_v02_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(ablation_summary, f, indent=2, ensure_ascii=False)

    print("\n================ ICML 4-ARM ABLATION SUMMARY (N=40 UNSEEN) ================")
    for label, ev in [
        ("Arm 0: Base Student", eval_arm0),
        ("Arm 1: Action-Only SFT (No <think>)", eval_arm1),
        ("Arm 2: Naive Unfiltered CoT", eval_arm2),
        ("Arm 3: ReasonForge 4-Gate (Ours)", eval_arm3),
    ]:
        ci = ev["wilson_95_ci"]
        print(
            f"  {label:<36}: {ev['passed']:2d}/{ev['total']} ({100*ev['pass_rate']:5.1f}%) "
            f"95% CI [{100*ci[0]:4.1f}%, {100*ci[1]:4.1f}%] | <think>={ev['explicit_think_count']}/{ev['total']}"
        )
    print(f"  Paired Lift vs Base            : {100*vs_base[0]:+.1f}% (95% CI [{100*vs_base[1]:+.1f}%, {100*vs_base[2]:+.1f}%])")
    print(f"  Paired Lift vs Action-Only SFT : {100*vs_action_sft[0]:+.1f}% (95% CI [{100*vs_action_sft[1]:+.1f}%, {100*vs_action_sft[2]:+.1f}%])")
    print(f"  Paired Lift vs Naive CoT       : {100*vs_naive_cot[0]:+.1f}% (95% CI [{100*vs_naive_cot[1]:+.1f}%, {100*vs_naive_cot[2]:+.1f}%])")


if __name__ == "__main__":
    main()
