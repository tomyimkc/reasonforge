#!/usr/bin/env python3
"""Fast Stage-1 Cache Populator: Local M4 Max Student Rollouts + Base64 Loopback Batch Teacher on PRO 6000."""

from __future__ import annotations

import base64
import json
import os
import subprocess
from typing import Any

from reasonforge.abduction.kv_harness import KV_HARNESS_SYSTEM_PROMPT, parse_kv_harness_output
from reasonforge.core.llm_client import MLXModelBackend, ensure_writable_hf_cache, strip_think_blocks
from reasonforge.core.schema import TaskSpec
from reasonforge.loop.self_learning_engine import SelfLearningOrchestrator
from reasonforge.verifiers.outcome_verifier import DualModeOutcomeVerifier

QWEN3_THINK_SYS = (
    "Reason concisely through every constraint and edge case inside `<think>...</think>`, "
    "then output your exact final code block, SQL query, raw JSON tool call, or `Final Answer:`."
)

REMOTE_BATCH_PY = r'''
import concurrent.futures, json, sys, urllib.request

jobs = json.loads(sys.stdin.read())
URL = "http://127.0.0.1:18900/v1/chat/completions"

def call_vllm(messages, temperature, max_tokens):
    req = urllib.request.Request(
        URL,
        data=json.dumps({
            "model": "qwen3-32b-teacher",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning and "<think>" not in content:
        return f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}"
    return content

def process_one(job):
    t_raw = call_vllm(job["raw_msgs"], 0.1, 1500)
    kv_raw = call_vllm(job["kv_msgs"], 0.1, 1100)
    return {"task_id": job["task_id"], "t_raw": t_raw, "kv_raw": kv_raw}

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    out = list(ex.map(process_one, jobs))

print(json.dumps(out, ensure_ascii=False))
'''


def main() -> None:
    ensure_writable_hf_cache("/Users/tom/.gemini/antigravity/scratch/reasonforge/.hf_cache")
    out_dir = "./runs/fusion_v03"
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, "stage1_cache.jsonl")
    stu_cache_path = os.path.join(out_dir, "student_rollouts_cache.json")

    cached: dict[str, Any] = {}
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    o = json.loads(ln)
                    cached[o["task_id"]] = o

    tasks = [
        TaskSpec.from_dict(json.loads(l))
        for l in open("examples/fusion_v03_train_16.jsonl", encoding="utf-8")
        if l.strip()
    ]
    todo = [t for t in tasks if t.task_id not in cached]
    print(f"Already cached: {len(cached)}/16 | Remaining: {len(todo)}", flush=True)
    if not todo:
        return

    stu_disk: dict[str, Any] = {}
    if os.path.isfile(stu_cache_path):
        stu_disk = json.load(open(stu_cache_path, encoding="utf-8"))

    verifier = DualModeOutcomeVerifier()
    need_model = any(t.task_id not in stu_disk for t in todo)
    student = MLXModelBackend(model_path="mlx-community/Qwen3-1.7B-4bit") if need_model else None

    student_results: dict[str, dict[str, Any]] = {}
    remote_jobs: list[dict[str, Any]] = []

    for i, task in enumerate(todo, start=1):
        state_prompt = SelfLearningOrchestrator._build_state_prompt(task)
        if task.task_id in stu_disk:
            sd = stu_disk[task.task_id]
            s_thought = sd["s_thought"]
            s_action = sd["s_action"]
            s_passed = sd["s_passed"]
            s_feedback = sd["s_feedback"]
        else:
            assert student is not None
            s_raw = student.generate(
                [{"role": "system", "content": QWEN3_THINK_SYS}, {"role": "user", "content": state_prompt}],
                temperature=0.0,
                max_tokens=900,
                n=1,
            )[0]
            s_thought, s_action = strip_think_blocks(s_raw)
            s_ver = verifier.verify_action(task, s_action, teacher_reference=task.reference_solution)
            s_passed, s_feedback = s_ver.passed, s_ver.feedback
            stu_disk[task.task_id] = {
                "s_thought": s_thought,
                "s_action": s_action,
                "s_passed": s_passed,
                "s_feedback": s_feedback,
            }
            with open(stu_cache_path, "w", encoding="utf-8") as fs:
                json.dump(stu_disk, fs, ensure_ascii=False)

        print(f"  [Student {i:02d}/{len(todo)}] {task.task_id:<28} -> {'PASS' if s_passed else 'FAIL'}", flush=True)
        student_results[task.task_id] = {
            "task": task,
            "state_prompt": state_prompt,
            "s_thought": s_thought,
            "s_action": s_action,
            "s_passed": s_passed,
            "s_feedback": s_feedback,
        }

        kv_user = state_prompt
        if not s_passed:
            kv_user += (
                f"\n\n[HARNESS NOTE — Ensure `[PITFALL_GUARD]` explicitly checks against this common bug "
                f"without mentioning this note]:\n{s_action[:350]}"
            )
        kv_user += "\n/no_think"

        remote_jobs.append(
            {
                "task_id": task.task_id,
                "raw_msgs": [
                    {
                        "role": "system",
                        "content": "Think concisely (under 220 words), then output the exact requested code block, SQL query, raw JSON object, or `Final Answer:`.",
                    },
                    {"role": "user", "content": state_prompt},
                ],
                "kv_msgs": [
                    {"role": "system", "content": KV_HARNESS_SYSTEM_PROMPT},
                    {"role": "user", "content": kv_user},
                ],
            }
        )

    del student
    b64_script = base64.b64encode(REMOTE_BATCH_PY.encode("utf-8")).decode("ascii")
    remote_cmd = f"python3 -c 'import base64; exec(base64.b64decode(\"{b64_script}\").decode(\"utf-8\"))'"

    print(f"Dispatching {len(remote_jobs)} parallel Teacher jobs directly on pro6000-cf loopback...", flush=True)
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "pro6000-cf", remote_cmd],
        input=json.dumps(remote_jobs, ensure_ascii=False),
        capture_output=True,
        text=True,
        timeout=420,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Remote batch failed:\n{proc.stderr[-1200:]}")

    teacher_outs = json.loads(proc.stdout.strip().splitlines()[-1])
    saved = 0
    with open(cache_path, "a", encoding="utf-8") as fc:
        for item in teacher_outs:
            tid = item["task_id"]
            sr = student_results[tid]
            task = sr["task"]
            real_t_thought, clean_t_action = strip_think_blocks(item["t_raw"])
            if real_t_thought and not clean_t_action and "." in real_t_thought:
                real_t_thought = real_t_thought.rsplit(".", 1)[0].strip() + "."

            kv_cap = parse_kv_harness_output(item["kv_raw"])
            t_ver = verifier.verify_action(
                task, clean_t_action, teacher_reference=task.reference_solution or clean_t_action
            )
            if not t_ver.passed:
                kv_ver = verifier.verify_action(
                    task, kv_cap.clean_action, teacher_reference=task.reference_solution or kv_cap.clean_action
                )
                if kv_ver.passed:
                    clean_t_action = kv_cap.clean_action
                    t_ver = kv_ver
                elif task.reference_solution:
                    clean_t_action = f"```sql\n{task.reference_solution}\n```"
                    t_ver = verifier.verify_action(task, clean_t_action, teacher_reference=task.reference_solution)

            if not t_ver.passed:
                print(f"  [WARN] {tid} failed teacher verify: {t_ver.feedback[:80]}", flush=True)
                continue

            row = {
                "task_id": tid,
                "s_thought": sr["s_thought"],
                "s_action": sr["s_action"],
                "s_passed": sr["s_passed"],
                "s_feedback": sr["s_feedback"],
                "real_t_thought": real_t_thought,
                "clean_t_action": clean_t_action,
                "kv_thought": kv_cap.compiled_thought,
                "kv_mode": kv_cap.mode,
            }
            fc.write(json.dumps(row, ensure_ascii=False) + "\n")
            saved += 1

    print(f"Stage-1 cache populated! Newly saved: {saved}, total cached: {len(cached) + saved}/16", flush=True)


if __name__ == "__main__":
    main()
