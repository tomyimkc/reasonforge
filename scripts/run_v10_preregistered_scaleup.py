#!/usr/bin/env python3
"""Pre-Registered `v1.0` Scale-Up Runner (`P1`–`P4` on External Benchmarks & 4 Student Scales).

Executes all four frozen predictions in `PREREGISTRATION-V1-THESIS-SCALEUP.md`:
  - `P4`: 4-Gate Student-Weight Tournament scaling law across `Qwen3-1.7B`, `4B`, `8B`, `14B`
  - `P1`: Failure-Inoculated KV-Harness (`Arm C`) vs. Generic `Orca-2` Prompt Erasure (`Arm A`) on N=200
  - `P2`: Forward KV-Harness (`Arm C`) vs. Backward Answer-Conditioned Trace Inversion (`Arm B`, AFR logged) on N=200
  - `P3`: Hybrid 4-Gate Fusion + `[MODE]: direct|deliberate` (`Arm D`) on N=40 1-hop (`v0.2`) AND N=200 multi-hop (`v1.0`)
"""

from __future__ import annotations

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
from mlx_lm import stream_generate

from reasonforge.abduction.synthesizer import CandidateThought, ContrastiveReasoningSynthesizer
from reasonforge.core.llm_client import MLXModelBackend, ensure_writable_hf_cache, strip_think_blocks
from reasonforge.core.schema import TaskSpec
from reasonforge.forensics.analyzer import MultiDomainForensicsAnalyzer
from reasonforge.icml_recorder import paired_bootstrap_diff_ci_95, sha256_file, wilson_ci_95
from reasonforge.loop.hardware_profiles import MacStudentProfile
from reasonforge.loop.self_learning_engine import DOMAIN_TO_DEFAULT_ACTION, SelfLearningOrchestrator
from reasonforge.verifiers.outcome_verifier import DualModeOutcomeVerifier
from reasonforge.verifiers.thought_verifier import FourGateThoughtVerifier

QWEN3_THINK_SYS = (
    "For trivial 1-step lookups, output `<think>\n\n</think>` followed immediately by the answer. "
    "For multi-step problems, reason concisely inside `<think>...</think>`, then output your exact "
    "final code block, SQL query, raw JSON tool call, or `\\boxed{...}` / `Final Answer:`."
)

QWEN3_NOTHINK_SYS = (
    "Output your exact final code block, SQL query, raw JSON tool call, or `\\boxed{...}` / `Final Answer:` directly. /no_think"
)


def free_mlx_memory() -> None:
    gc.collect()
    set_lim = getattr(mx, "set_cache_limit", None) or getattr(getattr(mx, "metal", None), "set_cache_limit", None)
    if set_lim:
        set_lim(512 * 1024 * 1024)
    clear_fn = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if clear_fn:
        clear_fn()


def fast_greedy_generate(backend: MLXModelBackend, messages: list[dict[str, str]], max_tokens: int = 620) -> str:
    """Lossless greedy generation with deterministic verbatim limit-cycle breaker."""
    prompt = backend.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    sampler = backend._make_sampler(temp=0.0)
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


def write_mlx_split(rows: list[dict[str, Any]], mlx_dir: str) -> None:
    os.makedirs(mlx_dir, exist_ok=True)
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


def train_arm(arm_name: str, student_model: str, rows: list[dict[str, Any]], out_dir: str, iters: int = 75) -> dict[str, Any]:
    arm_dir = os.path.join(out_dir, arm_name)
    meta_file = os.path.join(arm_dir, "train_meta.json")
    if os.path.isfile(meta_file) and os.path.isfile(os.path.join(arm_dir, "adapters", "adapters.safetensors")):
        print(f"[Train {arm_name}] Loaded cached trained adapter.", flush=True)
        return json.load(open(meta_file, encoding="utf-8"))

    mlx_data = os.path.join(arm_dir, "mlx_data")
    adapter_dir = os.path.join(arm_dir, "adapters")
    os.makedirs(adapter_dir, exist_ok=True)
    write_mlx_split(rows, mlx_data)

    profile = MacStudentProfile(
        profile_id=arm_name,
        mac_tier=f"v1.0 Pre-Registered: {arm_name}",
        mlx_model=student_model,
        is_moe=False,
        batch_size=1,
        lora_rank=32,
        lora_scale=2.0,
        learning_rate=3.0e-5,
        max_seq_length=4096,
        notes="Pre-registered v1.0 scale-up.",
    )
    yaml_text = (
        profile.render_mlx_lora_yaml(data_dir=mlx_data, adapter_dir=adapter_dir, iters=iters)
        .replace("steps_per_eval: 25", "steps_per_eval: 25")
        .replace("save_every: 25", "save_every: 25")
    )
    cfg_path = os.path.join(arm_dir, "mlx_lora_config.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    print(f"[Train {arm_name}] MLX LoRA ({len(rows)} rows, {iters} iters)...", flush=True)
    proc = subprocess.run([sys.executable, "-m", "mlx_lm", "lora", "--config", cfg_path], capture_output=True, text=True)
    log_text = proc.stdout + "\n" + proc.stderr
    with open(os.path.join(arm_dir, "train.log"), "w", encoding="utf-8") as fl:
        fl.write(log_text)
    if proc.returncode != 0:
        raise RuntimeError(f"LoRA failed on {arm_name}:\n{log_text[-1000:]}")

    clean_log = re.sub(r"\x1b\[[0-9;]*m", "", log_text)
    curve: list[dict[str, float]] = []
    best_step = iters
    best_val = float("inf")
    for ln in clean_log.splitlines():
        mv = re.search(r"^\s*(\d+)\s+val\s+([0-9.]+)", ln)
        if mv:
            st_i, vf = int(mv.group(1)), float(mv.group(2))
            curve.append({"iter": st_i, "val_loss": vf})
            ckpt = os.path.join(adapter_dir, f"{st_i:07d}_adapters.safetensors")
            if st_i >= 25 and os.path.isfile(ckpt) and vf <= best_val:
                best_val, best_step = vf, st_i
        mt = re.search(r"^\s*(\d+)\s+([0-9.]+)\s+[▼▲]", ln)
        if mt:
            curve.append({"iter": int(mt.group(1)), "train_loss": float(mt.group(2))})

    chosen = os.path.join(adapter_dir, f"{best_step:07d}_adapters.safetensors")
    final_ckpt = os.path.join(adapter_dir, "adapters.safetensors")
    if os.path.isfile(chosen):
        shutil.copyfile(chosen, final_ckpt)
    for fn in os.listdir(adapter_dir):
        if fn.endswith("_adapters.safetensors"):
            os.remove(os.path.join(adapter_dir, fn))

    meta = {
        "arm": arm_name,
        "selected_step": best_step,
        "best_val_loss": round(best_val, 4) if best_val < 1e9 else None,
        "curve": curve,
        "adapter_dir": adapter_dir,
        "adapter_sha256": sha256_file(final_ckpt),
    }
    with open(meta_file, "w", encoding="utf-8") as fm:
        json.dump(meta, fm, indent=2)
    print(f"[Train {arm_name}] Best-val step={best_step} (val_loss={best_val:.4f})", flush=True)
    return meta


def evaluate_suite(
    *,
    eval_tag: str,
    tasks: list[TaskSpec],
    student_model: str,
    adapter_dir: str | None,
    out_dir: str,
    no_think_mode: bool = False,
    max_tokens: int = 620,
) -> dict[str, Any]:
    cache_f = os.path.join(out_dir, f"eval_{eval_tag}.json")
    if os.path.isfile(cache_f):
        cached_ev = json.load(open(cache_f, encoding="utf-8"))
        print(f"[Eval {eval_tag}] Loaded cached result: {cached_ev['passed']}/{cached_ev['total']} ({100*cached_ev['pass_rate']:.1f}%)", flush=True)
        return cached_ev

    print(f"[Eval {eval_tag}] Evaluating {len(tasks)} tasks (max_tokens={max_tokens})...", flush=True)
    backend = MLXModelBackend(model_path=student_model, adapter_path=adapter_dir)
    verifier = DualModeOutcomeVerifier()
    sys_prompt = QWEN3_NOTHINK_SYS if no_think_mode else QWEN3_THINK_SYS

    passed_flags: list[bool] = []
    think_cnt = 0
    unclosed_cnt = 0
    total_w = 0
    by_dom: dict[str, list[bool]] = {}
    task_rows: list[dict[str, Any]] = []

    for i, task in enumerate(tasks, start=1):
        if i % 16 == 0:
            free_mlx_memory()
        sp = SelfLearningOrchestrator._build_state_prompt(task)
        u_txt = f"{sp}\n/no_think" if no_think_mode else sp
        raw = fast_greedy_generate(
            backend,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u_txt}],
            max_tokens=220 if no_think_mode else max_tokens,
        )
        th, act = strip_think_blocks(raw)
        unclosed = ("<think>" in raw) and ("</think>" not in raw)
        if unclosed:
            unclosed_cnt += 1
        tw = len((th or "").split())
        has_th = tw >= 5
        if has_th:
            think_cnt += 1
            total_w += tw
        vr = verifier.verify_action(task, act, teacher_reference=task.reference_solution)
        ok = bool(vr.passed)
        passed_flags.append(ok)
        by_dom.setdefault(task.domain.value, []).append(ok)
        task_rows.append(
            {
                "task_id": task.task_id,
                "domain": task.domain.value,
                "passed": ok,
                "has_think": has_th,
                "unclosed_think": unclosed,
                "thought_words": tw,
            }
        )
        if i % 50 == 0 or i == len(tasks):
            cur_p = sum(1 for x in passed_flags if x)
            print(f"    [{eval_tag} {i:3d}/{len(tasks)}] running Pass@1 = {cur_p}/{i} ({100*cur_p/i:.1f}%)", flush=True)

    del backend
    free_mlx_memory()

    tot = len(tasks)
    pas = sum(1 for x in passed_flags if x)
    ci = wilson_ci_95(pas, tot)
    avg_w = round(total_w / max(think_cnt, 1), 1)
    dom_sum = {
        dk: {"passed": sum(1 for v in dv if v), "total": len(dv), "pass_rate": round(sum(1 for v in dv if v) / len(dv), 4)}
        for dk, dv in sorted(by_dom.items())
    }
    res = {
        "arm": eval_tag,
        "passed": pas,
        "total": tot,
        "pass_rate": round(pas / max(tot, 1), 4),
        "wilson_95_ci": list(ci),
        "explicit_think_count": think_cnt,
        "unclosed_think_count": unclosed_cnt,
        "avg_thought_words": avg_w,
        "domain_breakdown": dom_sum,
        "passed_flags": passed_flags,
        "tasks": task_rows,
    }
    with open(cache_f, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return res


def main() -> None:
    hf_cache_dir = ensure_writable_hf_cache("/Users/tom/.gemini/antigravity/scratch/reasonforge/.hf_cache")
    out_dir = "./runs/flagship_v10"
    os.makedirs(out_dir, exist_ok=True)

    train_specs = {
        t.task_id: t
        for t in (TaskSpec.from_dict(json.loads(l)) for l in open("examples/v10_train_48.jsonl") if l.strip())
    }
    eval_200 = [TaskSpec.from_dict(json.loads(l)) for l in open("examples/v10_external_eval_200.jsonl") if l.strip()]
    eval_1hop_40 = [TaskSpec.from_dict(json.loads(l)) for l in open("examples/ablation_v02_heldout_40.jsonl") if l.strip()]

    t_cache = [json.loads(l) for l in open(os.path.join(out_dir, "v10_teacher_cache.jsonl")) if l.strip()]
    print(f"Loaded {len(t_cache)} verified Teacher rows from v10_teacher_cache.jsonl", flush=True)

    # Synthesize Contrastive Abduction candidate once for multi-hop rows
    abd_cache_f = os.path.join(out_dir, "abduction_cands.json")
    analyzer = MultiDomainForensicsAnalyzer()
    if os.path.isfile(abd_cache_f):
        abd_map = json.load(open(abd_cache_f, encoding="utf-8"))
    else:
        distiller = MLXModelBackend(model_path="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
        synth = ContrastiveReasoningSynthesizer(distiller, analyzer)
        abd_map = {}
        for row in t_cache:
            if row["hop_regime"] == "direct_1hop":
                continue
            task = train_specs[row["task_id"]]
            sp = SelfLearningOrchestrator._build_state_prompt(task)
            fail_ref = row["s_action"] if not row["s_passed"] else None
            cands = synth.synthesize_candidates(
                domain=task.domain,
                action_type=DOMAIN_TO_DEFAULT_ACTION[task.domain],
                state_text=sp,
                teacher_action=row["clean_t_action"],
                student_failed_thought=row["s_thought"] if not row["s_passed"] else None,
                student_failed_action=fail_ref,
                student_failure_feedback=row["s_feedback"] if not row["s_passed"] else None,
                try_blind_first=(fail_ref is None),
                num_abductive_candidates=1,
            )
            abd_map[row["task_id"]] = cands[0].thought if cands else row["kv_thought"]
        del synth, distiller
        free_mlx_memory()
        with open(abd_cache_f, "w", encoding="utf-8") as fa:
            json.dump(abd_map, fa, ensure_ascii=False)

    # === EXPERIMENT P4: 4-Scale Student Capacity Tournament Law (1.7B -> 4B -> 8B -> 14B) ===
    p4_path = os.path.join(out_dir, "p4_scaling_law.json")
    p4_data: dict[str, Any] = json.load(open(p4_path, encoding="utf-8")) if os.path.isfile(p4_path) else {}
    multihop_rows = [r for r in t_cache if r["hop_regime"] != "direct_1hop"]

    scales = [
        ("1.7B", "mlx-community/Qwen3-1.7B-4bit"),
        ("4B", "mlx-community/Qwen3-4B-4bit"),
        ("8B", "mlx-community/Qwen3-8B-4bit"),
        ("14B", "mlx-community/Qwen3-14B-4bit"),
    ]
    winners_17b: dict[str, str] = {}

    for scale_label, model_id in scales:
        if scale_label in p4_data:
            print(f"[P4 Scale {scale_label}] Cached: {p4_data[scale_label]['picks']}", flush=True)
            if scale_label == "1.7B":
                winners_17b = p4_data[scale_label]["task_winners"]
            continue

        print(f"[P4 Scale {scale_label}] Scoring 4-Gate Tournament on {model_id} ({len(multihop_rows)} multi-hop tasks)...", flush=True)
        scorer = MLXModelBackend(model_path=model_id)
        tv = FourGateThoughtVerifier(student_scorer=scorer)
        picks = {"kv_inoculated": 0, "raw_teacher_cot": 0, "contrastive_abduction": 0}
        task_winners: dict[str, str] = {}

        for row in multihop_rows:
            task = train_specs[row["task_id"]]
            sp = SelfLearningOrchestrator._build_state_prompt(task)
            fail_ref = row["s_action"] if not row["s_passed"] else None
            f_rep = analyzer.analyze(
                domain=task.domain,
                action_type=DOMAIN_TO_DEFAULT_ACTION[task.domain],
                state_text=sp,
                target_action=row["clean_t_action"],
                student_failed_action=fail_ref,
            )
            pool = [
                ("kv_inoculated", CandidateThought(thought=row["kv_thought"], synthesis_mode="blind_forward", forensics=f_rep)),
                ("raw_teacher_cot", CandidateThought(thought=row["raw_t_thought"], synthesis_mode="blind_forward", forensics=f_rep)),
                ("contrastive_abduction", CandidateThought(thought=abd_map.get(row["task_id"], row["kv_thought"]), synthesis_mode="contrastive_abduction", forensics=f_rep)),
            ]
            scored = []
            for tag, c_obj in pool:
                if not c_obj.thought.strip():
                    continue
                rep = tv.verify(
                    candidate=c_obj,
                    state_text=sp,
                    teacher_action=row["clean_t_action"],
                    student_failed_action=fail_ref,
                    task_spec=task,
                )
                scored.append((tag, rep, rep.composite_utility_score))
            passing = [x for x in scored if x[1].passed_all_gates] or scored
            win_tag, win_rep, _ = max(passing, key=lambda x: x[2])
            picks[win_tag] += 1
            task_winners[row["task_id"]] = win_rep.candidate_thought
            free_mlx_memory()

        del tv, scorer
        free_mlx_memory()

        # Reclaim bulky 14B/8B disk cache immediately after scoring so Mac SSD stays spacious!
        if scale_label in ("8B", "14B"):
            cache_sub = os.path.join(hf_cache_dir, "hub", f"models--{model_id.replace('/', '--')}")
            if os.path.isdir(cache_sub):
                shutil.rmtree(cache_sub, ignore_errors=True)

        tot_mh = max(len(multihop_rows), 1)
        p4_data[scale_label] = {
            "model_id": model_id,
            "total_multihop": len(multihop_rows),
            "picks": picks,
            "raw_teacher_cot_share": round(picks["raw_teacher_cot"] / tot_mh, 4),
            "kv_inoculated_share": round(picks["kv_inoculated"] / tot_mh, 4),
            "task_winners": task_winners if scale_label == "1.7B" else {},
        }
        if scale_label == "1.7B":
            winners_17b = task_winners
        with open(p4_path, "w", encoding="utf-8") as fp:
            json.dump(p4_data, fp, indent=2, ensure_ascii=False)
        print(f"    -> Scale {scale_label}: picks={picks} (raw_cot_share={100*p4_data[scale_label]['raw_teacher_cot_share']:.1f}%)", flush=True)

    # === BUILD TRAINING DATASETS FOR ARMS 1, A, B, C, D ===
    rows_arm1, rows_armA, rows_armB, rows_armC, rows_armD = [], [], [], [], []
    afr_inv_cnt, afr_kv_cnt, afr_orca_cnt, mh_cnt = 0, 0, 0, 0

    for row in t_cache:
        task = train_specs[row["task_id"]]
        sp = SelfLearningOrchestrator._build_state_prompt(task)
        act = row["clean_t_action"]
        is_1hop = row["hop_regime"] == "direct_1hop"

        if not is_1hop:
            mh_cnt += 1
            afr_inv_cnt += int(bool(row.get("afr_backward_inv")))
            afr_kv_cnt += int(bool(row.get("afr_kv_inoculated")))
            afr_orca_cnt += int(bool(row.get("afr_orca_generic")))

        # Arm 1: Action-Only (/no_think)
        rows_arm1.append({"messages": [{"role": "system", "content": QWEN3_NOTHINK_SYS}, {"role": "user", "content": f"{sp}\n/no_think"}, {"role": "assistant", "content": f"<think>\n\n</think>\n{act}"}]})

        # Arm A: Generic Orca-2 Prompt Erasure (no student failure hint)
        orca_body = f"<think>\n\n</think>\n{act}" if (is_1hop or row["orca_mode"] == "direct" or not row["orca_thought"]) else f"<think>\n{row['orca_thought']}\n</think>\n{act}"
        rows_armA.append({"messages": [{"role": "system", "content": QWEN3_THINK_SYS}, {"role": "user", "content": sp}, {"role": "assistant", "content": orca_body}]})

        # Arm B: Backward Answer-Conditioned Trace Inversion (`arXiv:2603.07267` — always attaches inverted CoT)
        inv_z = row["backward_inv_thought"] or row["orca_thought"] or "Derive solution step by step."
        rows_armB.append({"messages": [{"role": "system", "content": QWEN3_THINK_SYS}, {"role": "user", "content": sp}, {"role": "assistant", "content": f"<think>\n{inv_z}\n</think>\n{act}"}]})

        # Arm C: Failure-Inoculated Forward KV-Harness (Ours standalone)
        kv_body = f"<think>\n\n</think>\n{act}" if (is_1hop or row["kv_mode"] == "direct" or not row["kv_thought"]) else f"<think>\n{row['kv_thought']}\n</think>\n{act}"
        rows_armC.append({"messages": [{"role": "system", "content": QWEN3_THINK_SYS}, {"role": "user", "content": sp}, {"role": "assistant", "content": kv_body}]})

        # Arm D: Hybrid 4-Gate Student-Weight Tournament + `[MODE]: direct | deliberate` Routing (Ours Full)
        if is_1hop:
            d_body = f"<think>\n\n</think>\n{act}"
        else:
            w_th = winners_17b.get(row["task_id"]) or row["kv_thought"]
            d_body = f"<think>\n{w_th}\n</think>\n{act}"
        rows_armD.append({"messages": [{"role": "system", "content": QWEN3_THINK_SYS}, {"role": "user", "content": sp}, {"role": "assistant", "content": d_body}]})

    stu_model = "mlx-community/Qwen3-1.7B-4bit"
    tm1 = train_arm("arm1_action_only", stu_model, rows_arm1, out_dir, iters=75)
    tmA = train_arm("armA_orca2_generic", stu_model, rows_armA, out_dir, iters=75)
    tmB = train_arm("armB_backward_trace_inv", stu_model, rows_armB, out_dir, iters=75)
    tmC = train_arm("armC_kv_inoculated", stu_model, rows_armC, out_dir, iters=75)
    tmD = train_arm("armD_hybrid_4gate_fusion", stu_model, rows_armD, out_dir, iters=75)

    # === EVALUATE ALL 6 ARMS ON N=200 EXTERNAL BENCHMARK SUITE ===
    ev0 = evaluate_suite(eval_tag="ext200_arm0_base", tasks=eval_200, student_model=stu_model, adapter_dir=None, out_dir=out_dir)
    ev1 = evaluate_suite(eval_tag="ext200_arm1_action_only", tasks=eval_200, student_model=stu_model, adapter_dir=tm1["adapter_dir"], out_dir=out_dir, no_think_mode=True)
    evA = evaluate_suite(eval_tag="ext200_armA_orca2_generic", tasks=eval_200, student_model=stu_model, adapter_dir=tmA["adapter_dir"], out_dir=out_dir)
    evB = evaluate_suite(eval_tag="ext200_armB_backward_trace_inv", tasks=eval_200, student_model=stu_model, adapter_dir=tmB["adapter_dir"], out_dir=out_dir)
    evC = evaluate_suite(eval_tag="ext200_armC_kv_inoculated", tasks=eval_200, student_model=stu_model, adapter_dir=tmC["adapter_dir"], out_dir=out_dir)
    evD = evaluate_suite(eval_tag="ext200_armD_hybrid_4gate_fusion", tasks=eval_200, student_model=stu_model, adapter_dir=tmD["adapter_dir"], out_dir=out_dir)

    # === EVALUATE 1-HOP SUITE (N=40) FOR PRE-REGISTERED P3 ===
    ev1_1hop = evaluate_suite(eval_tag="onehop40_arm1_action_only", tasks=eval_1hop_40, student_model=stu_model, adapter_dir=tm1["adapter_dir"], out_dir=out_dir, no_think_mode=True)
    evB_1hop = evaluate_suite(eval_tag="onehop40_armB_backward_trace_inv", tasks=eval_1hop_40, student_model=stu_model, adapter_dir=tmB["adapter_dir"], out_dir=out_dir)
    evD_1hop = evaluate_suite(eval_tag="onehop40_armD_hybrid_4gate_fusion", tasks=eval_1hop_40, student_model=stu_model, adapter_dir=tmD["adapter_dir"], out_dir=out_dir)

    # === SCORE PRE-REGISTERED PREDICTIONS P1..P4 HONESTLY ===
    p1_boot = paired_bootstrap_diff_ci_95(evA["passed_flags"], evC["passed_flags"])
    p1_hit = (p1_boot[0] >= 0.04) and (p1_boot[1] > 0.0)

    p2_boot = paired_bootstrap_diff_ci_95(evB["passed_flags"], evC["passed_flags"])
    p2_hit = p2_boot[0] >= 0.05

    p3_1hop_diff = round(evD_1hop["pass_rate"] - ev1_1hop["pass_rate"], 4)
    p3_mhop_boot = paired_bootstrap_diff_ci_95(ev1["passed_flags"], evD["passed_flags"])
    p3_hit = (p3_1hop_diff >= -0.02) and (p3_mhop_boot[0] >= 0.25)

    r_17 = p4_data["1.7B"]["raw_teacher_cot_share"]
    r_4 = p4_data["4B"]["raw_teacher_cot_share"]
    r_8 = p4_data["8B"]["raw_teacher_cot_share"]
    r_14 = p4_data["14B"]["raw_teacher_cot_share"]
    monotonic_ok = (r_4 >= r_17 - 0.05) and (r_8 >= r_4 - 0.05) and (r_14 >= r_8 - 0.05)
    p4_hit = (r_14 > r_17 + 0.15) and monotonic_ok

    prereg_ledger = {
        "P1_inoculation_vs_orca2": {
            "verdict": "HIT" if p1_hit else "MISS",
            "target": "mean_lift >= +4.0pp AND 95% boot CI lower > 0.0pp",
            "measured_mean_lift": p1_boot[0],
            "bootstrap_95_ci": list(p1_boot[1:]),
        },
        "P2_forward_kv_vs_backward_inv": {
            "verdict": "HIT" if p2_hit else "MISS",
            "target": "mean_lift >= +5.0pp (with AFR logged)",
            "measured_mean_lift": p2_boot[0],
            "bootstrap_95_ci": list(p2_boot[1:]),
            "afr_rates": {
                "backward_trace_inversion": round(afr_inv_cnt / max(mh_cnt, 1), 4),
                "kv_inoculated_forward": round(afr_kv_cnt / max(mh_cnt, 1), 4),
                "orca2_generic_forward": round(afr_orca_cnt / max(mh_cnt, 1), 4),
            },
        },
        "P3_hybrid_mode_routing": {
            "verdict": "HIT" if p3_hit else "MISS",
            "target": "1-hop >= Action-Only - 2.0pp AND multi-hop >= Action-Only + 25.0pp",
            "onehop_diff_vs_action_only": p3_1hop_diff,
            "onehop_rates": {
                "arm1_action_only": ev1_1hop["pass_rate"],
                "armB_forced_inv_cot": evB_1hop["pass_rate"],
                "armD_hybrid_mode_routed": evD_1hop["pass_rate"],
            },
            "multihop_lift_vs_action_only": p3_mhop_boot[0],
            "multihop_boot_95_ci": list(p3_mhop_boot[1:]),
        },
        "P4_capacity_scaling_law": {
            "verdict": "HIT" if p4_hit else "MISS",
            "target": "r_14B > r_1.7B + 15.0pp AND monotonic within 5pp",
            "raw_cot_shares": {"1.7B": r_17, "4B": r_4, "8B": r_8, "14B": r_14},
            "full_scale_picks": {k: {sk: sv for sk, sv in v.items() if sk != "task_winners"} for k, v in p4_data.items()},
        },
    }

    summary = {
        "schema": "reasonforge.icml2026.flagship_v10.v1",
        "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "author": "Kin Cheong Yim (ORCID 0009-0005-9520-0033)",
        "student_model": stu_model,
        "teacher_model": "Qwen/Qwen3-32B-AWQ",
        "preregistration_ledger": prereg_ledger,
        "paired_lifts_of_armD": {
            "vs_base": paired_bootstrap_diff_ci_95(ev0["passed_flags"], evD["passed_flags"]),
            "vs_action_only": paired_bootstrap_diff_ci_95(ev1["passed_flags"], evD["passed_flags"]),
            "vs_orca2_generic": paired_bootstrap_diff_ci_95(evA["passed_flags"], evD["passed_flags"]),
            "vs_backward_trace_inv": paired_bootstrap_diff_ci_95(evB["passed_flags"], evD["passed_flags"]),
            "vs_kv_inoculated_alone": paired_bootstrap_diff_ci_95(evC["passed_flags"], evD["passed_flags"]),
        },
        "training_runs": {"arm1": tm1, "armA": tmA, "armB": tmB, "armC": tmC, "armD": tmD},
        "external_200_arms": {
            k: {ek: val for ek, val in ev.items() if ek != "passed_flags"}
            for k, ev in [
                ("arm0_base", ev0),
                ("arm1_action_only", ev1),
                ("armA_orca2_generic", evA),
                ("armB_backward_trace_inv", evB),
                ("armC_kv_inoculated", evC),
                ("armD_hybrid_4gate_fusion", evD),
            ]
        },
        "onehop_40_arms": {
            k: {ek: val for ek, val in ev.items() if ek != "passed_flags"}
            for k, ev in [
                ("arm1_action_only", ev1_1hop),
                ("armB_backward_trace_inv", evB_1hop),
                ("armD_hybrid_4gate_fusion", evD_1hop),
            ]
        },
    }
    out_json = os.path.join(out_dir, "flagship_v10_results.json")
    with open(out_json, "w", encoding="utf-8") as fo:
        json.dump(summary, fo, indent=2, ensure_ascii=False)

    print("\n================ FLAGSHIP v1.0 EXTERNAL BENCHMARK (N=200: MATH-500 + MBPP + SQL) ================")
    for lbl, ev in [
        ("Arm 0: Base Qwen3-1.7B", ev0),
        ("Arm 1: Action-Only (/no_think)", ev1),
        ("Arm A: Generic Orca-2 Erasure", evA),
        ("Arm B: Backward Trace Inversion", evB),
        ("Arm C: Failure-Inoculated KV-Harness", evC),
        ("Arm D: Hybrid 4-Gate Tournament Fusion", evD),
    ]:
        ci = ev["wilson_95_ci"]
        print(f"  {lbl:<40}: {ev['passed']:3d}/{ev['total']} ({100*ev['pass_rate']:5.1f}%) CI [{100*ci[0]:4.1f}%, {100*ci[1]:4.1f}%] | unclosed={ev['unclosed_think_count']}/{ev['total']}")
    print("\n================ PRE-REGISTERED PREDICTION LEDGER (P1-P4) ================")
    for pk, pv in prereg_ledger.items():
        print(f"  {pk:<34}: {pv['verdict']}")


if __name__ == "__main__":
    main()
