#!/usr/bin/env python3
"""Air-Gapped Local M4 Max Stage-1 Teacher Capture (`mlx-community/Qwen3-32B-4bit` -> `v10_teacher_cache.jsonl`).

Protects user's active GPU workloads on `pro6000-cf` (currently at 73.8 GiB / 86% util) by running
`mlx-community/Qwen3-32B-4bit` (~18 GiB) directly in local Apple M4 Max 48 GB Unified Memory:
1. Reuses cached Student base rollouts (`./runs/flagship_v10/student_train_rollouts.json`).
2. Captures all 4 Teacher paradigms per task incrementally (`orca2_generic`, `kv_inoculated`,
   `raw_teacher`, `backward_trace_inv`), computing Answer-First Rate (`AFR`) and saving each row
   immediately to `./runs/flagship_v10/v10_teacher_cache.jsonl`.
3. Automatically reclaims `models--mlx-community--Qwen3-32B-4bit` disk cache upon completion.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
from typing import Any

import mlx.core as mx
from mlx_lm import stream_generate

from reasonforge.abduction.kv_harness import KV_HARNESS_SYSTEM_PROMPT, parse_kv_harness_output
from reasonforge.core.llm_client import MLXModelBackend, ensure_writable_hf_cache, strip_think_blocks
from reasonforge.core.schema import TaskSpec
from reasonforge.loop.self_learning_engine import SelfLearningOrchestrator
from reasonforge.verifiers.outcome_verifier import DualModeOutcomeVerifier, _extract_final_boxed_or_answer

BACKWARD_TRACE_INV_SYS = """You are a Trace Inversion generator.
Given a [TASK] and its known [VERIFIED FINAL SOLUTION], write a step-by-step reasoning trace (80-150 words) explaining how to arrive at this exact solution.
Output ONLY plain reasoning prose (no `<think>` tags, no code blocks)."""


def free_mlx_memory() -> None:
    gc.collect()
    set_lim = getattr(mx, "set_cache_limit", None) or getattr(getattr(mx, "metal", None), "set_cache_limit", None)
    if set_lim:
        set_lim(512 * 1024 * 1024)
    clear_fn = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if clear_fn:
        clear_fn()


def gen_mlx(backend: MLXModelBackend, messages: list[dict[str, str]], temp: float, max_tokens: int) -> str:
    prompt = backend.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    sampler = backend._make_sampler(temp=temp)
    chunks: list[str] = []
    acc_len = 0
    for resp in stream_generate(backend.model, backend.tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
        chunks.append(resp.text)
        acc_len += len(resp.text)
        if acc_len >= 260 and len(chunks) % 16 == 0:
            joined = "".join(chunks)
            if len(joined) >= 240 and joined[-170:-85] == joined[-85:]:
                break
    return "".join(chunks)


def check_answer_first_leakage(thought_text: str, task: TaskSpec, clean_action: str) -> bool:
    """Measure Answer-First Rate (`AFR`, arXiv:2607.14552): final answer leaked in first 35% of thought."""
    if not thought_text.strip():
        return False
    early_prefix = thought_text[: max(40, int(len(thought_text) * 0.35))].lower()
    if task.expected_answer:
        ans = str(task.expected_answer).strip().lower()
        if len(ans) >= 2 and ans in early_prefix:
            return True
    else:
        boxed = _extract_final_boxed_or_answer(clean_action).lower()
        if len(boxed) >= 4 and boxed in early_prefix:
            return True
    if any(p in early_prefix for p in ("the final answer is", "gives the solution", "confirmed answer")):
        return True
    return False


def main() -> None:
    hf_cache_dir = ensure_writable_hf_cache("/Users/tom/.gemini/antigravity/scratch/reasonforge/.hf_cache")
    out_dir = "./runs/flagship_v10"
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, "v10_teacher_cache.jsonl")
    stu_path = os.path.join(out_dir, "student_train_rollouts.json")

    cached: dict[str, Any] = {}
    if os.path.isfile(cache_path):
        for ln in open(cache_path, encoding="utf-8"):
            if ln.strip():
                o = json.loads(ln)
                cached[o["task_id"]] = o

    tasks = [
        TaskSpec.from_dict(json.loads(l))
        for l in open("examples/v10_train_48.jsonl", encoding="utf-8")
        if l.strip()
    ]
    todo = [t for t in tasks if t.task_id not in cached]
    print(f"Already cached: {len(cached)}/48 | Remaining: {len(todo)}", flush=True)
    if not todo:
        return

    stu_disk: dict[str, Any] = json.load(open(stu_path, encoding="utf-8"))
    verifier = DualModeOutcomeVerifier()

    teacher_id = "mlx-community/Qwen3-32B-4bit"
    print(f"Loading local Teacher {teacher_id} into Apple M4 Max 48 GB Unified Memory...", flush=True)
    teacher = MLXModelBackend(model_path=teacher_id)
    free_mlx_memory()

    saved = 0
    try:
        with open(cache_path, "a", encoding="utf-8") as fc:
            for idx, task in enumerate(todo, start=1):
                sp = SelfLearningOrchestrator._build_state_prompt(task)
                sd = stu_disk[task.task_id]
                is_1hop = task.metadata.get("hop_regime") == "direct_1hop"

                orca_raw = gen_mlx(
                    teacher,
                    [
                        {"role": "system", "content": KV_HARNESS_SYSTEM_PROMPT},
                        {"role": "user", "content": f"{sp}\n/no_think"},
                    ],
                    temp=0.0,
                    max_tokens=380 if is_1hop else 620,
                )
                orca_cap = parse_kv_harness_output(orca_raw)

                kv_user = sp
                if not sd["s_passed"] and not is_1hop:
                    kv_user += (
                        f"\n\n[HARNESS NOTE — Ensure `[PITFALL_GUARD]` explicitly guards against this failed attempt "
                        f"without mentioning this note]:\n{sd['s_action'][:300]}"
                    )
                kv_user += "\n/no_think"
                kv_raw = gen_mlx(
                    teacher,
                    [
                        {"role": "system", "content": KV_HARNESS_SYSTEM_PROMPT},
                        {"role": "user", "content": kv_user},
                    ],
                    temp=0.0,
                    max_tokens=380 if is_1hop else 620,
                )
                kv_cap = parse_kv_harness_output(kv_raw)

                if is_1hop:
                    t_raw = gen_mlx(
                        teacher,
                        [
                            {"role": "system", "content": "Output the exact requested code block, raw JSON tool call, or `Final Answer:` directly. /no_think"},
                            {"role": "user", "content": f"{sp}\n/no_think"},
                        ],
                        temp=0.0,
                        max_tokens=240,
                    )
                else:
                    t_raw = gen_mlx(
                        teacher,
                        [
                            {"role": "system", "content": "Think concisely (under 180 words), then output the exact requested code block, SQL query, raw JSON object, or `\\boxed{...}`."},
                            {"role": "user", "content": sp},
                        ],
                        temp=0.0,
                        max_tokens=720,
                    )
                raw_th, raw_act = strip_think_blocks(t_raw)
                if raw_th and not raw_act and "." in raw_th:
                    raw_th = raw_th.rsplit(".", 1)[0].strip() + "."

                clean_act = None
                for cand_act in [kv_cap.clean_action, orca_cap.clean_action, raw_act]:
                    if not cand_act:
                        continue
                    if verifier.verify_action(task, cand_act, teacher_reference=task.reference_solution or cand_act).passed:
                        clean_act = cand_act
                        break
                if clean_act is None and task.reference_solution:
                    cand_sql = f"```sql\n{task.reference_solution}\n```"
                    if verifier.verify_action(task, cand_sql, teacher_reference=task.reference_solution).passed:
                        clean_act = cand_sql
                if clean_act is None and task.expected_answer:
                    clean_act = f"The final answer is $\\boxed{{{task.expected_answer}}}$."

                if clean_act is None:
                    print(f"  [{idx:02d}/{len(todo)}] {task.task_id} -> SKIP (unverified action)", flush=True)
                    free_mlx_memory()
                    continue

                inv_raw = gen_mlx(
                    teacher,
                    [
                        {"role": "system", "content": BACKWARD_TRACE_INV_SYS},
                        {"role": "user", "content": f"[TASK]\n{sp}\n\n[VERIFIED FINAL SOLUTION]\n{clean_act[:800]}\n/no_think"},
                    ],
                    temp=0.0,
                    max_tokens=260,
                )
                _, inv_th = strip_think_blocks(inv_raw)
                inv_th = re.sub(r"```.*?```", "", inv_th, flags=re.DOTALL).strip()

                row = {
                    "task_id": task.task_id,
                    "domain": task.domain.value,
                    "hop_regime": task.metadata.get("hop_regime", "multihop"),
                    "s_thought": sd["s_thought"],
                    "s_action": sd["s_action"],
                    "s_passed": sd["s_passed"],
                    "s_feedback": sd["s_feedback"],
                    "clean_t_action": clean_act,
                    "raw_t_thought": raw_th or kv_cap.compiled_thought,
                    "orca_thought": orca_cap.compiled_thought,
                    "orca_mode": orca_cap.mode,
                    "kv_thought": kv_cap.compiled_thought,
                    "kv_mode": kv_cap.mode,
                    "backward_inv_thought": inv_th,
                    "afr_backward_inv": check_answer_first_leakage(inv_th, task, clean_act),
                    "afr_kv_inoculated": check_answer_first_leakage(kv_cap.compiled_thought, task, clean_act),
                    "afr_orca_generic": check_answer_first_leakage(orca_cap.compiled_thought, task, clean_act),
                }
                fc.write(json.dumps(row, ensure_ascii=False) + "\n")
                fc.flush()
                saved += 1
                free_mlx_memory()
                if idx % 6 == 0 or idx == len(todo):
                    print(
                        f"  [{idx:02d}/{len(todo)}] {task.task_id:<32} | AFR(inv={int(row['afr_backward_inv'])}, kv={int(row['afr_kv_inoculated'])})",
                        flush=True,
                    )
    finally:
        del teacher
        free_mlx_memory()

    # Reclaim ~18 GB Teacher cache blob so Mac SSD stays spacious for 4B/8B/14B scaling sweep!
    t_cache_sub = os.path.join(hf_cache_dir, "hub", "models--mlx-community--Qwen3-32B-4bit")
    if os.path.isdir(t_cache_sub):
        shutil.rmtree(t_cache_sub, ignore_errors=True)
    print(f"Local 32B Teacher capture complete! Saved {saved}/{len(todo)} rows & reclaimed disk cache.", flush=True)


if __name__ == "__main__":
    main()
