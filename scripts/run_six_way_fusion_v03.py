#!/usr/bin/env python3
"""6-Way Unified Study: Hidden Abduction vs. Raw Teacher CoT vs. KV-Harness Baking vs. All-In Fusion (`v0.3`).

Compares ALL 6 paradigms head-to-head on modern Qwen3 weights
(`Qwen3-32B-AWQ` Teacher on RTX PRO 6000 -> `Qwen3-1.7B-4bit` Student on M4 Max):
  - Way 0 (`way0_base`)                 : Off-the-shelf `Qwen3-1.7B-4bit`
  - Way 1 (`way1_action_only`)          : Teacher `<think>` stripped (`<think>\\n\\n</think>` fast action only)
  - Way 2 (`way2_hidden_cot_abduction`) : Post-Hoc Behavioral Abduction (Teacher `<think>` HIDDEN; 4-Gate filtered)
  - Way 3 (`way3_raw_teacher_cot`)      : Direct Raw Unedited Teacher `<think>` Stream
  - Way 4 (`way4_kv_harness_baked`)     : Visible Input/Output KV-Cache Harness (`[MODE]->[INVARIANTS]->[TRACE_CALC]->[PITFALL_GUARD]->[ACTION]`, `/no_think` on Teacher) + Prompt Baking!
  - Way 5 (`way5_combined_all_fusion`)  : Combined 4-Gate Neural Tournament selecting `argmax(Utility)` per task
                                          across `{Raw Teacher CoT, Post-Hoc Abduction, KV-Harness Readout, Compressed Fusion}`!
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any

import mlx.core as mx


def free_mlx_memory() -> None:
    gc.collect()
    set_lim = getattr(mx, "set_cache_limit", None) or getattr(getattr(mx, "metal", None), "set_cache_limit", None)
    if set_lim:
        set_lim(512 * 1024 * 1024)
    clear_fn = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if clear_fn:
        clear_fn()

from reasonforge.abduction.kv_harness import KVHarnessPromptBaker
from reasonforge.abduction.synthesizer import CandidateThought, ContrastiveReasoningSynthesizer
from reasonforge.core.llm_client import (
    MLXModelBackend,
    OpenAICompatibleClient,
    ensure_writable_hf_cache,
    strip_think_blocks,
)
from reasonforge.core.schema import DomainType, TaskSpec
from reasonforge.forensics.analyzer import MultiDomainForensicsAnalyzer
from reasonforge.icml_recorder import paired_bootstrap_diff_ci_95, sha256_file, wilson_ci_95
from reasonforge.loop.hardware_profiles import MacStudentProfile
from reasonforge.loop.self_learning_engine import (
    DOMAIN_TO_DEFAULT_ACTION,
    SelfLearningOrchestrator,
)
from reasonforge.verifiers.outcome_verifier import DualModeOutcomeVerifier
from reasonforge.verifiers.thought_verifier import FourGateThoughtVerifier

QWEN3_THINK_SYS = (
    "Reason concisely through every constraint and edge case inside `<think>...</think>`, "
    "then output your exact final code block, SQL query, raw JSON tool call, or `Final Answer:`."
)

QWEN3_NOTHINK_SYS = (
    "Output your exact final code block, SQL query, raw JSON tool call, or `Final Answer:` directly. /no_think"
)

FUSION_COMPRESS_SYS = """You are a Capacity-Aligned Reasoning Distiller combining a 32B Teacher's internal thought and KV-Harness state with a compact Student's failure trace.
Distill a crisp 90-170 word `<think>` chain that preserves every exact arithmetic/join/boundary calculation while explicitly preventing the mistake in [STUDENT FAILED MOVE] (never mention "student" or "teacher").
Output ONLY plain reasoning prose (no `<think>` tags, no code fences)."""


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


def train_mlx_way(
    *,
    way_name: str,
    student_model: str,
    rows: list[dict[str, Any]],
    way_dir: str,
    iters: int = 45,
) -> dict[str, Any]:
    ensure_writable_hf_cache()
    mlx_data_dir = os.path.join(way_dir, "mlx_data")
    adapter_dir = os.path.join(way_dir, "adapters")
    os.makedirs(adapter_dir, exist_ok=True)
    write_mlx_split(rows, mlx_data_dir)

    profile = MacStudentProfile(
        profile_id=way_name,
        mac_tier=f"v0.3 6-Way Study: {way_name}",
        mlx_model=student_model,
        is_moe=False,
        batch_size=1,
        lora_rank=32,
        lora_scale=2.0,
        learning_rate=3.0e-5,
        max_seq_length=4096,
        notes="Controlled 6-Way Qwen3 study with ANSI-parsed best-val checkpointing.",
    )
    yaml_text = (
        profile.render_mlx_lora_yaml(data_dir=mlx_data_dir, adapter_dir=adapter_dir, iters=iters)
        .replace("steps_per_eval: 25", "steps_per_eval: 15")
        .replace("save_every: 25", "save_every: 15")
    )
    cfg_path = os.path.join(way_dir, "mlx_lora_config.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    print(f"\n[Train {way_name}] MLX LoRA ({len(rows)} rows, {iters} iters)...", flush=True)
    proc = subprocess.run(
        [sys.executable, "-m", "mlx_lm", "lora", "--config", cfg_path],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    log_text = proc.stdout + "\n" + proc.stderr
    with open(os.path.join(way_dir, "train.log"), "w", encoding="utf-8") as flog:
        flog.write(log_text)
    if proc.returncode != 0:
        raise RuntimeError(f"MLX LoRA failed on {way_name}:\n{log_text[-1200:]}")

    clean_log = re.sub(r"\x1b\[[0-9;]*m", "", log_text)
    curve: list[dict[str, float]] = []
    best_step = iters
    best_val = float("inf")
    for line in clean_log.splitlines():
        m_val = re.search(r"^\s*(\d+)\s+val\s+([0-9.]+)", line)
        if m_val:
            st_i = int(m_val.group(1))
            vf = float(m_val.group(2))
            curve.append({"iter": st_i, "val_loss": vf})
            ckpt = os.path.join(adapter_dir, f"{st_i:07d}_adapters.safetensors")
            if st_i >= 15 and os.path.isfile(ckpt) and vf <= best_val:
                best_val = vf
                best_step = st_i
        m_tr = re.search(r"^\s*(\d+)\s+([0-9.]+)\s+[▼▲]", line)
        if m_tr:
            curve.append({"iter": int(m_tr.group(1)), "train_loss": float(m_tr.group(2))})

    chosen_ckpt = os.path.join(adapter_dir, f"{best_step:07d}_adapters.safetensors")
    final_ckpt = os.path.join(adapter_dir, "adapters.safetensors")
    if os.path.isfile(chosen_ckpt):
        shutil.copyfile(chosen_ckpt, final_ckpt)
    for fn in os.listdir(adapter_dir):
        if fn.endswith("_adapters.safetensors"):
            os.remove(os.path.join(adapter_dir, fn))
    print(f"[Train {way_name}] Best-val step={best_step} (val_loss={best_val:.4f})", flush=True)
    return {
        "way": way_name,
        "selected_step": best_step,
        "best_val_loss": round(best_val, 4) if best_val < 1e9 else None,
        "curve": curve,
        "adapter_dir": adapter_dir,
        "adapter_sha256": sha256_file(final_ckpt),
    }


def evaluate_way(
    *,
    way_name: str,
    tasks: list[TaskSpec],
    student_model: str,
    adapter_dir: str | None,
    no_think_mode: bool = False,
) -> dict[str, Any]:
    print(f"[Eval {way_name}] Running greedy Pass@1 on {len(tasks)} unseen multi-hop tasks...", flush=True)
    backend = MLXModelBackend(model_path=student_model, adapter_path=adapter_dir)
    verifier = DualModeOutcomeVerifier()
    sys_prompt = QWEN3_NOTHINK_SYS if no_think_mode else QWEN3_THINK_SYS

    passed_flags: list[bool] = []
    think_count = 0
    total_thought_words = 0
    by_domain: dict[str, list[bool]] = {}
    task_rows: list[dict[str, Any]] = []

    for t_idx, task in enumerate(tasks, start=1):
        if t_idx % 8 == 0:
            free_mlx_memory()
        state_prompt = SelfLearningOrchestrator._build_state_prompt(task)
        user_content = f"{state_prompt}\n/no_think" if no_think_mode else state_prompt
        raw = backend.generate(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_content}],
            temperature=0.0,
            max_tokens=1600,
            n=1,
        )[0]
        thought, action = strip_think_blocks(raw)
        unclosed_think = ("<think>" in raw) and ("</think>" not in raw)
        t_words = len((thought or "").split())
        has_nonempty_think = t_words >= 5
        if has_nonempty_think:
            think_count += 1
            total_thought_words += t_words
        res = verifier.verify_action(task, action, teacher_reference=task.reference_solution)
        ok = bool(res.passed)
        passed_flags.append(ok)
        by_domain.setdefault(task.domain.value, []).append(ok)
        task_rows.append(
            {
                "task_id": task.task_id,
                "domain": task.domain.value,
                "passed": ok,
                "has_think": has_nonempty_think,
                "unclosed_think": unclosed_think,
                "thought_words": t_words,
            }
        )

    total = len(tasks)
    passed = sum(1 for x in passed_flags if x)
    ci = wilson_ci_95(passed, total)
    avg_think_w = round(total_thought_words / max(think_count, 1), 1)
    domain_summary = {
        dom: {
            "passed": sum(1 for v in vals if v),
            "total": len(vals),
            "pass_rate": round(sum(1 for v in vals if v) / max(len(vals), 1), 4),
        }
        for dom, vals in sorted(by_domain.items())
    }
    print(
        f"    -> {way_name:<28}: {passed:2d}/{total} ({100*passed/total:5.1f}%) "
        f"95% CI [{100*ci[0]:4.1f}%, {100*ci[1]:4.1f}%] | <think>={think_count}/{total} (avg {avg_think_w}w)",
        flush=True,
    )
    del backend
    free_mlx_memory()
    return {
        "arm": way_name,
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / max(total, 1), 4),
        "wilson_95_ci": list(ci),
        "explicit_think_count": think_count,
        "avg_thought_words": avg_think_w,
        "domain_breakdown": domain_summary,
        "passed_flags": passed_flags,
        "tasks": task_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="examples/fusion_v03_train_16.jsonl")
    parser.add_argument("--heldout-file", default="examples/fusion_v03_heldout_32.jsonl")
    parser.add_argument("--student-model", default="mlx-community/Qwen3-1.7B-4bit")
    parser.add_argument("--teacher-url", required=True)
    parser.add_argument("--teacher-model", default="qwen3-32b-teacher")
    parser.add_argument("--output-dir", default="./runs/fusion_v03")
    parser.add_argument("--iters", type=int, default=45)
    parser.add_argument("--cache-only", action="store_true", help="Use cached Stage-1 Teacher captures without network calls")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    train_tasks = [TaskSpec.from_dict(json.loads(l)) for l in open(args.train_file) if l.strip()]
    heldout_tasks = [TaskSpec.from_dict(json.loads(l)) for l in open(args.heldout_file) if l.strip()]

    # Per-task resume cache so Stage 1 never repeats completed remote Teacher captures!
    cache_path = os.path.join(args.output_dir, "stage1_cache.jsonl")
    cached_by_id: dict[str, dict[str, Any]] = {}
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fc:
            for ln in fc:
                if ln.strip():
                    obj = json.loads(ln)
                    cached_by_id[obj["task_id"]] = obj

    student_backend = MLXModelBackend(model_path=args.student_model)
    raw_teacher = OpenAICompatibleClient(
        model=args.teacher_model, base_url=args.teacher_url, api_key="EMPTY", timeout_sec=360.0
    )
    kv_baker = KVHarnessPromptBaker(raw_teacher, force_visible_only=True)
    fast_local_distiller = MLXModelBackend(model_path="mlx-community/Qwen2.5-1.5B-Instruct-4bit")

    outcome_verifier = DualModeOutcomeVerifier()
    analyzer = MultiDomainForensicsAnalyzer()
    synthesizer = ContrastiveReasoningSynthesizer(fast_local_distiller, analyzer)
    thought_verifier = FourGateThoughtVerifier(student_scorer=student_backend)

    way1_rows: list[dict[str, Any]] = []
    way2_rows: list[dict[str, Any]] = []
    way3_rows: list[dict[str, Any]] = []
    way4_rows: list[dict[str, Any]] = []
    way5_rows: list[dict[str, Any]] = []
    traces_manifest: list[dict[str, Any]] = []

    tournament_picks = {
        "raw_teacher_cot": 0,
        "hidden_abduction": 0,
        "kv_harness_baked": 0,
        "fused_compressed": 0,
    }

    print(f"=== Stage 1: 6-Way Capture + KV-Harness Baking + Tournament ({len(train_tasks)} tasks) ===", flush=True)
    # Phase 1A: Synthesize Post-Hoc Abduction + Fused Candidates using ONLY `fast_local_distiller` in VRAM
    del student_backend
    free_mlx_memory()
    synthesized_items: list[dict[str, Any]] = []

    for idx, task in enumerate(train_tasks, start=1):
        state_prompt = SelfLearningOrchestrator._build_state_prompt(task)
        if task.task_id in cached_by_id:
            cap = cached_by_id[task.task_id]
            s_thought = cap["s_thought"]
            s_action = cap["s_action"]
            s_passed = cap["s_passed"]
            s_feedback = cap["s_feedback"]
            real_t_thought = cap["real_t_thought"]
            clean_t_action = cap["clean_t_action"]
            kv_thought = cap["kv_thought"]
            kv_mode = cap["kv_mode"]
        elif args.cache_only:
            print(f"  [{idx:02d}/16] {task.task_id:<28} -> SKIP (not in verified teacher cache)", flush=True)
            continue
        else:
            tmp_stu = MLXModelBackend(model_path=args.student_model)
            s_raw = tmp_stu.generate(
                [{"role": "system", "content": QWEN3_THINK_SYS}, {"role": "user", "content": state_prompt}],
                temperature=0.0,
                max_tokens=1400,
                n=1,
            )[0]
            del tmp_stu
            free_mlx_memory()
            s_thought, s_action = strip_think_blocks(s_raw)
            s_ver = outcome_verifier.verify_action(task, s_action, teacher_reference=task.reference_solution)
            s_passed, s_feedback = s_ver.passed, s_ver.feedback

            # A. Native `<think>` Teacher call (`Way 3`)
            t_raw = raw_teacher.generate(
                [
                    {
                        "role": "system",
                        "content": "Think concisely (under 220 words), then output the exact requested code block, SQL query, raw JSON object, or `Final Answer:`.",
                    },
                    {"role": "user", "content": state_prompt},
                ],
                temperature=0.1,
                max_tokens=1500,
                n=1,
            )[0]
            real_t_thought, clean_t_action = strip_think_blocks(t_raw)
            if real_t_thought and not clean_t_action and "." in real_t_thought:
                real_t_thought = real_t_thought.rsplit(".", 1)[0].strip() + "."

            # B. Visible Input/Output KV-Harness call (`Way 4` — `/no_think` forces 100% visible KV state!)
            kv_cap = kv_baker.capture(
                state_prompt,
                student_failure_hint=(s_action if not s_passed else None),
                max_tokens=1200,
            )
            kv_thought = kv_cap.compiled_thought
            kv_mode = kv_cap.mode

            # Ensure action passes verifier (fallback to kv_cap.clean_action or SQL ref if needed)
            t_ver = outcome_verifier.verify_action(
                task, clean_t_action, teacher_reference=task.reference_solution or clean_t_action
            )
            if not t_ver.passed:
                kv_ver = outcome_verifier.verify_action(
                    task, kv_cap.clean_action, teacher_reference=task.reference_solution or kv_cap.clean_action
                )
                if kv_ver.passed:
                    clean_t_action = kv_cap.clean_action
                    t_ver = kv_ver
                elif task.reference_solution:
                    clean_t_action = f"```sql\n{task.reference_solution}\n```"
                    t_ver = outcome_verifier.verify_action(task, clean_t_action, teacher_reference=task.reference_solution)

            if not t_ver.passed:
                print(f"  [{idx:02d}/16] {task.task_id:<28} -> TEACHER_SKIP ({t_ver.feedback[:50]})", flush=True)
                continue

            row_cache = {
                "task_id": task.task_id,
                "s_thought": s_thought,
                "s_action": s_action,
                "s_passed": s_passed,
                "s_feedback": s_feedback,
                "real_t_thought": real_t_thought,
                "clean_t_action": clean_t_action,
                "kv_thought": kv_thought,
                "kv_mode": kv_mode,
            }
            with open(cache_path, "a", encoding="utf-8") as fc:
                fc.write(json.dumps(row_cache, ensure_ascii=False) + "\n")

        raw_z = (real_t_thought or kv_thought or "Analyze constraints step by step.").strip()
        kv_z = (kv_thought or raw_z).strip()
        fail_ref = s_action if not s_passed else None

        abduct_cands = synthesizer.synthesize_candidates(
            domain=task.domain,
            action_type=DOMAIN_TO_DEFAULT_ACTION[task.domain],
            state_text=state_prompt,
            teacher_action=clean_t_action,
            student_failed_thought=s_thought if not s_passed else None,
            student_failed_action=fail_ref,
            student_failure_feedback=s_feedback if not s_passed else None,
            try_blind_first=(fail_ref is None),
            num_abductive_candidates=1,
        )
        if abduct_cands:
            abduct_cand = abduct_cands[0]
        else:
            f_rep = analyzer.analyze(
                domain=task.domain,
                action_type=DOMAIN_TO_DEFAULT_ACTION[task.domain],
                state_text=state_prompt,
                target_action=clean_t_action,
            )
            abduct_cand = CandidateThought(
                thought=s_thought or "Verify schema constraints and compute each parameter step by step.",
                synthesis_mode="blind_forward",
                forensics=f_rep,
            )

        fused_text = fast_local_distiller.generate(
            [
                {"role": "system", "content": FUSION_COMPRESS_SYS},
                {
                    "role": "user",
                    "content": (
                        f"[TASK]\n{state_prompt}\n\n"
                        f"[STUDENT FAILED MOVE]\n{fail_ref or '(passed)'}\n\n"
                        f"[KV-HARNESS STRUCTURED STATE]\n{kv_z[:1000]}\n\n"
                        f"[TEACHER RAW THOUGHT]\n{raw_z[:1200]}"
                    ),
                },
            ],
            temperature=0.2,
            max_tokens=300,
            n=1,
        )[0]
        fused_text = re.sub(r"```.*$", "", fused_text, flags=re.DOTALL).strip()
        free_mlx_memory()

        synthesized_items.append(
            {
                "idx": idx,
                "task": task,
                "state_prompt": state_prompt,
                "s_action": s_action,
                "s_passed": s_passed,
                "clean_t_action": clean_t_action,
                "raw_z": raw_z,
                "kv_z": kv_z,
                "kv_mode": kv_mode,
                "fail_ref": fail_ref,
                "abduct_cand": abduct_cand,
                "fused_text": fused_text,
            }
        )

    del fast_local_distiller
    del synthesizer
    free_mlx_memory()

    # Phase 1B: Score 4-Gate Verification & Tournament using ONLY `student_backend` in VRAM!
    student_backend = MLXModelBackend(model_path=args.student_model)
    thought_verifier = FourGateThoughtVerifier(student_scorer=student_backend)

    for item in synthesized_items:
        idx = item["idx"]
        task = item["task"]
        state_prompt = item["state_prompt"]
        s_action = item["s_action"]
        s_passed = item["s_passed"]
        clean_t_action = item["clean_t_action"]
        raw_z = item["raw_z"]
        kv_z = item["kv_z"]
        kv_mode = item["kv_mode"]
        fail_ref = item["fail_ref"]
        abduct_cand = item["abduct_cand"]
        fused_text = item["fused_text"]

        # Way 1: Action-Only / Fast No-Think SFT
        way1_rows.append(
            {
                "messages": [
                    {"role": "system", "content": QWEN3_NOTHINK_SYS},
                    {"role": "user", "content": f"{state_prompt}\n/no_think"},
                    {"role": "assistant", "content": f"<think>\n\n</think>\n{clean_t_action}"},
                ]
            }
        )

        # Way 3: Direct Raw Teacher `<think>` Stream
        way3_rows.append(
            {
                "messages": [
                    {"role": "system", "content": QWEN3_THINK_SYS},
                    {"role": "user", "content": state_prompt},
                    {"role": "assistant", "content": f"<think>\n{raw_z}\n</think>\n{clean_t_action}"},
                ]
            }
        )

        # Way 4: KV-Harness Prompt-Baked (strips `KV_HARNESS_SYSTEM_PROMPT` completely!)
        way4_assistant = (
            f"<think>\n\n</think>\n{clean_t_action}"
            if kv_mode == "direct"
            else f"<think>\n{kv_z}\n</think>\n{clean_t_action}"
        )
        way4_rows.append(
            {
                "messages": [
                    {"role": "system", "content": QWEN3_THINK_SYS},
                    {"role": "user", "content": state_prompt},
                    {"role": "assistant", "content": way4_assistant},
                ]
            }
        )

        abduct_rep = thought_verifier.verify(
            candidate=abduct_cand,
            state_text=state_prompt,
            teacher_action=clean_t_action,
            student_failed_action=fail_ref,
            task_spec=task,
        )
        if abduct_rep.passed_all_gates:
            way2_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": QWEN3_THINK_SYS},
                        {"role": "user", "content": state_prompt},
                        {
                            "role": "assistant",
                            "content": f"<think>\n{abduct_rep.candidate_thought}\n</think>\n{clean_t_action}",
                        },
                    ]
                }
            )

        forensics = abduct_cand.forensics
        pool: list[tuple[str, CandidateThought]] = [
            ("raw_teacher_cot", CandidateThought(thought=raw_z, synthesis_mode="blind_forward", forensics=forensics)),
            ("hidden_abduction", abduct_cand),
            ("kv_harness_baked", CandidateThought(thought=kv_z, synthesis_mode="blind_forward", forensics=forensics)),
            ("fused_compressed", CandidateThought(thought=fused_text, synthesis_mode="blind_forward", forensics=forensics)),
        ]
        scored_pool: list[tuple[str, Any, float]] = []
        for src_tag, c_obj in pool:
            if not c_obj.thought:
                continue
            r_obj = thought_verifier.verify(
                candidate=c_obj,
                state_text=state_prompt,
                teacher_action=clean_t_action,
                student_failed_action=fail_ref,
                task_spec=task,
            )
            w_cnt = max(len(c_obj.thought.split()), 20)
            len_pen = 0.03 * max(0.0, (w_cnt - 220) / 100.0)
            scored_pool.append((src_tag, r_obj, r_obj.composite_utility_score - len_pen))

        passing_pool = [x for x in scored_pool if x[1].passed_all_gates] or scored_pool
        winner_src, winner_rep, _ = max(passing_pool, key=lambda x: x[2])
        tournament_picks[winner_src] += 1

        way5_rows.append(
            {
                "messages": [
                    {"role": "system", "content": QWEN3_THINK_SYS},
                    {"role": "user", "content": state_prompt},
                    {
                        "role": "assistant",
                        "content": f"<think>\n{winner_rep.candidate_thought}\n</think>\n{clean_t_action}",
                    },
                ]
            }
        )

        g2m = next((g.metrics for g in winner_rep.gate_results if g.gate_name == "gate2_student_ig"), {})
        traces_manifest.append(
            {
                "record_id": f"v03_{task.task_id}",
                "task_id": task.task_id,
                "domain": task.domain.value,
                "synthesis_mode": f"winner:{winner_src}",
                "info_gain_bits_per_tok": round(float(g2m.get("info_gain_bits_per_token", 0.0)), 4),
                "margin_gain_nats_per_tok": round(float(g2m.get("margin_lift_nats_per_token", 0.0)), 4),
                "prompt": state_prompt,
                "student_failed_attempt": s_action if not s_passed else "(passed on base)",
                "reconstructed_thought": (
                    f"=== [WAY 5 TOURNAMENT WINNER: {winner_src}] ===\n{winner_rep.candidate_thought}\n\n"
                    f"--- [Way 4 KV-Harness Prompt-Baked ({len(kv_z.split())}w)] ---\n{kv_z}\n\n"
                    f"--- [Way 2 Post-Hoc Abduction ({len(abduct_cand.thought.split())}w)] ---\n{abduct_cand.thought}\n\n"
                    f"--- [Way 3 Raw Teacher CoT ({len(raw_z.split())}w)] ---\n{raw_z[:600]}"
                ),
                "teacher_winning_action": clean_t_action,
            }
        )
        free_mlx_memory()
        print(
            f"  [{idx:02d}/16] {task.task_id:<28} | base={'PASS' if s_passed else 'FAIL'} "
            f"| way5_winner={winner_src}",
            flush=True,
        )

    del thought_verifier
    del student_backend
    free_mlx_memory()

    # Stage 2: Train ALL 5 Supervised/Distilled Arms (`Way 1`..`Way 5`) identically!
    tm1 = train_mlx_way(way_name="way1_action_only", student_model=args.student_model, rows=way1_rows, way_dir=os.path.join(args.output_dir, "way1_action_only"), iters=args.iters)
    tm2 = train_mlx_way(way_name="way2_hidden_cot_abduction", student_model=args.student_model, rows=way2_rows, way_dir=os.path.join(args.output_dir, "way2_hidden_cot_abduction"), iters=args.iters)
    tm3 = train_mlx_way(way_name="way3_raw_teacher_cot", student_model=args.student_model, rows=way3_rows, way_dir=os.path.join(args.output_dir, "way3_raw_teacher_cot"), iters=args.iters)
    tm4 = train_mlx_way(way_name="way4_kv_harness_baked", student_model=args.student_model, rows=way4_rows, way_dir=os.path.join(args.output_dir, "way4_kv_harness_baked"), iters=args.iters)
    tm5 = train_mlx_way(way_name="way5_combined_all_fusion", student_model=args.student_model, rows=way5_rows, way_dir=os.path.join(args.output_dir, "way5_combined_all_fusion"), iters=args.iters)

    # Stage 3: Evaluate ALL 6 WAYS on the 32 unseen multi-hop tasks!
    ev0 = evaluate_way(way_name="way0_base", tasks=heldout_tasks, student_model=args.student_model, adapter_dir=None)
    ev1 = evaluate_way(way_name="way1_action_only", tasks=heldout_tasks, student_model=args.student_model, adapter_dir=tm1["adapter_dir"], no_think_mode=True)
    ev2 = evaluate_way(way_name="way2_hidden_cot_abduction", tasks=heldout_tasks, student_model=args.student_model, adapter_dir=tm2["adapter_dir"])
    ev3 = evaluate_way(way_name="way3_raw_teacher_cot", tasks=heldout_tasks, student_model=args.student_model, adapter_dir=tm3["adapter_dir"])
    ev4 = evaluate_way(way_name="way4_kv_harness_baked", tasks=heldout_tasks, student_model=args.student_model, adapter_dir=tm4["adapter_dir"])
    ev5 = evaluate_way(way_name="way5_combined_all_fusion", tasks=heldout_tasks, student_model=args.student_model, adapter_dir=tm5["adapter_dir"])

    summary = {
        "schema": "reasonforge.icml2026.fusion6way.v3",
        "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "student_model": args.student_model,
        "teacher_model": args.teacher_model,
        "tournament_picks": tournament_picks,
        "training_runs": {
            "way1_action_only": tm1,
            "way2_hidden_cot_abduction": tm2,
            "way3_raw_teacher_cot": tm3,
            "way4_kv_harness_baked": tm4,
            "way5_combined_all_fusion": tm5,
        },
        "ways": {
            k: {ek: val for ek, val in ev.items() if ek != "passed_flags"}
            for k, ev in [
                ("way0_base", ev0),
                ("way1_action_only", ev1),
                ("way2_hidden_cot_abduction", ev2),
                ("way3_raw_teacher_cot", ev3),
                ("way4_kv_harness_baked", ev4),
                ("way5_combined_all_fusion", ev5),
            ]
        },
        "paired_lifts": {
            "kv_harness_vs_base": paired_bootstrap_diff_ci_95(ev0["passed_flags"], ev4["passed_flags"]),
            "kv_harness_vs_posthoc_abduction": paired_bootstrap_diff_ci_95(ev2["passed_flags"], ev4["passed_flags"]),
            "fusion_vs_base": paired_bootstrap_diff_ci_95(ev0["passed_flags"], ev5["passed_flags"]),
            "fusion_vs_action_only": paired_bootstrap_diff_ci_95(ev1["passed_flags"], ev5["passed_flags"]),
            "fusion_vs_raw_teacher": paired_bootstrap_diff_ci_95(ev3["passed_flags"], ev5["passed_flags"]),
        },
        "verified_abduction_traces": traces_manifest,
    }

    out_p = os.path.join(args.output_dir, "fusion_v03_results.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n================ 6-WAY UNIFIED STUDY (N=32 MULTI-HOP UNSEEN) ================")
    for label, ev in [
        ("Way 0: Base Qwen3-1.7B", ev0),
        ("Way 1: Action-Only (/no_think)", ev1),
        ("Way 2: Post-Hoc Abduction (Hidden CoT)", ev2),
        ("Way 3: Raw Teacher CoT (Exposed CoT)", ev3),
        ("Way 4: KV-Harness Prompt-Baked (New!)", ev4),
        ("Way 5: Combined All-In Fusion", ev5),
    ]:
        ci = ev["wilson_95_ci"]
        print(
            f"  {label:<40}: {ev['passed']:2d}/{ev['total']} ({100*ev['pass_rate']:5.1f}%) "
            f"95% CI [{100*ci[0]:4.1f}%, {100*ci[1]:4.1f}%] | avg_think={ev['avg_thought_words']}w"
        )
    print("  Way 5 Tournament Picks:", tournament_picks)


if __name__ == "__main__":
    main()
