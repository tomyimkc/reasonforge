#!/usr/bin/env python3
"""Register Pre-Registered `v1.0` External Benchmark & 4-Scale Study (`flagship_v10_results.json`) into HF Space."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import platform

from reasonforge.icml_recorder import paired_bootstrap_diff_ci_95, register_and_sync_hf_space, sha256_file


def main() -> None:
    res_path = "./runs/flagship_v10/flagship_v10_results.json"
    v10 = json.load(open(res_path, encoding="utf-8"))

    arms = v10["external_200_arms"]
    a0 = arms["arm0_base"]
    a1 = arms["arm1_action_only"]
    aA = arms["armA_orca2_generic"]
    aB = arms["armB_backward_trace_inv"]
    aC = arms["armC_kv_inoculated"]
    aD = arms["armD_hybrid_4gate_fusion"]
    aE = v10.get("posthoc_diagnostic_armE", {}).get("eval_ext200")
    led = v10["preregistration_ledger"]

    # Compute exact paired lift of winning uniform KV-Harness (`Arm A`, 88/200 = 44.0%) vs Base (`27/200 = 13.5%`)
    f0 = [t["passed"] for t in a0["tasks"]]
    fA = [t["passed"] for t in aA["tasks"]]
    kv_vs_base_boot = paired_bootstrap_diff_ci_95(f0, fA)

    merged_tasks = []
    for r0, r1, rA, rB, rC, rD in zip(
        a0["tasks"], a1["tasks"], aA["tasks"], aB["tasks"], aC["tasks"], aD["tasks"]
    ):
        merged_tasks.append(
            {
                "task_id": r0["task_id"],
                "domain": r0["domain"],
                "base_passed": r0["passed"],
                "action_sft_passed": r1["passed"],
                "orca2_passed": rA["passed"],
                "trace_inv_passed": rB["passed"],
                "kv_inoc_passed": rC["passed"],
                "fusion_passed": rD["passed"],
                "tuned_passed": rA["passed"],
                "base_think": r0["has_think"],
                "tuned_think": rA["has_think"],
                "tuned_thought_words": rA["thought_words"],
            }
        )

    cfg_path = "./runs/flagship_v10/armC_kv_inoculated/mlx_lora_config.yaml"
    yaml_text = open(cfg_path, encoding="utf-8").read() if os.path.isfile(cfg_path) else ""

    traces = []
    t_cache_p = "./runs/flagship_v10/v10_teacher_cache.jsonl"
    if os.path.isfile(t_cache_p):
        for idx, ln in enumerate(open(t_cache_p, encoding="utf-8")):
            if not ln.strip() or idx >= 20:
                continue
            r = json.loads(ln)
            traces.append(
                {
                    "record_id": f"v10_{r['task_id']}",
                    "task_id": r["task_id"],
                    "domain": r["domain"],
                    "synthesis_mode": f"KV-Harness (AFR: inv={int(r['afr_backward_inv'])}, kv={int(r['afr_kv_inoculated'])})",
                    "info_gain_bits_per_tok": 0.0,
                    "margin_gain_nats_per_tok": 0.0,
                    "prompt": f"[{r['hop_regime']}] {r['task_id']}",
                    "student_failed_attempt": r["s_action"][:800] if not r["s_passed"] else "(passed on base)",
                    "reconstructed_thought": (
                        f"=== [Arm C Failure-Inoculated Forward KV-Harness (#1 on MATH-500 + MBPP: 48.0%)] ===\n{r['kv_thought']}\n\n"
                        f"--- [Arm A Uniform Forward KV-Harness (#1 Overall N=200: 44.0%)] ---\n{r['orca_thought']}\n\n"
                        f"--- [Arm B Backward Answer-Leaked Trace Inversion (40.5%)] ---\n{r['backward_inv_thought']}"
                    ),
                    "teacher_winning_action": r["clean_t_action"],
                }
            )

    verdicts_str = ", ".join(f"{k.split('_')[0]}={v['verdict']}" for k, v in led.items())
    manifest = {
        "schema": "reasonforge.icml2026.experiment.v1",
        "experiment_id": "exp_20261203_flagship_v10",
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": {
            "en": "Flagship v1.0 (Pre-Registered): External MATH-500 + MBPP + SQL (N=200) & 1.7B->14B Scaling Law",
            "zh_tw": "旗艦預註冊實驗 v1.0：外部權威題庫 MATH-500 + MBPP + SQL（N=200）與 1.7B->14B 規模擴展定律",
        },
        "stage_badge": "Flagship v1.0 (Pre-Registered N=200 External + 4-Scale)",
        "notes": {
            "en": (
                f"Author: Kin Cheong Yim (ORCID 0009-0005-9520-0033). External N=200 (100 MATH-500, 50 MBPP, 50 SQL): "
                f"Uniform KV-Harness Baking wins overall at 44.0% (88/200, 3.26x Base 13.5%, +10.0pp vs Action-Only 34.0%, beating Backward Trace Inversion 40.5%); "
                f"Failure-Inoculated KV-Harness wins MATH-500 + MBPP (72/150 = 48.0% vs 44.0%). "
                f"Honest pre-registration ledger ({verdicts_str}) + Arm D/E isolate Empty-<think> Shortcut Collapse & Schema Homogeneity Law."
            ),
            "zh_tw": (
                f"作者：嚴健鏘 Kin Cheong Yim（ORCID 0009-0005-9520-0033）。外部 N=200 權威基準集（100 MATH-500、50 MBPP、50 SQL）："
                f"統一格式前向 KV-Harness 提示烘烤以 44.0%（88/200）奪得總冠軍（為原始模型 13.5% 之 3.26 倍，優於純行動 34.0% 與逆向軌跡反演 40.5%）；"
                f"失敗免疫 KV-Harness 於 MATH-500 + MBPP 達 48.0%（72/150）居冠。完整保留預註冊檢驗帳本（{verdicts_str}）並揭示空白思考捷徑崩潰與結構格式一致性定律。"
            ),
        },
        "models": {
            "student_checkpoint": v10["student_model"],
            "teacher_checkpoint": "mlx-community/Qwen3-32B-4bit",
            "teacher_streams_cot": True,
            "parameter_ratio_teacher_to_student": "19.3x (1.7B..14B Scaling)",
        },
        "hardware_and_runtime": {
            "student_node": "Apple M4 Max (48 GB Unified Memory, Metal MLX — 100% On-Device Sovereign Loop)",
            "teacher_node": "Apple M4 Max (48 GB Unified Memory, Qwen3-32B-4bit MLX)",
            "host_os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python_version": platform.python_version(),
        },
        "decoding_and_training_hyperparameters": {
            "rollout_temperature": 0.0,
            "eval_temperature": 0.0,
            "rollouts_per_task": 1,
            "lora_config_yaml": yaml_text,
        },
        "checksums_sha256": {
            "flagship_v10_results_json": sha256_file(res_path),
            "v10_external_eval_200_jsonl": sha256_file("examples/v10_external_eval_200.jsonl"),
            "v10_train_48_jsonl": sha256_file("examples/v10_train_48.jsonl"),
            "armA_orca2_adapters": v10["training_runs"]["armA"]["adapter_sha256"],
            "armB_trace_inv_adapters": v10["training_runs"]["armB"]["adapter_sha256"],
            "armC_kv_inoc_adapters": v10["training_runs"]["armC"]["adapter_sha256"],
            "armD_hybrid_fusion_adapters": v10["training_runs"]["armD"]["adapter_sha256"],
        },
        "training_curve": v10["training_runs"]["armC"]["curve"],
        "flagship_v10": {
            "external_200_arms": arms,
            "posthoc_armE": aE,
            "onehop_40_arms": v10["onehop_40_arms"],
            "preregistration_ledger": led,
            "paired_lifts_of_armD": v10["paired_lifts_of_armD"],
            "kv_harness_vs_base_boot": list(kv_vs_base_boot),
        },
        "evaluations": {
            "unseen_heldout_suite": {
                "total_tasks": aA["total"],
                "base": {
                    "passed": a0["passed"],
                    "pass_rate": a0["pass_rate"],
                    "wilson_95_ci": a0["wilson_95_ci"],
                    "explicit_think_count": a0["explicit_think_count"],
                },
                "tuned": {
                    "passed": aA["passed"],
                    "pass_rate": aA["pass_rate"],
                    "wilson_95_ci": aA["wilson_95_ci"],
                    "explicit_think_count": aA["explicit_think_count"],
                },
                "paired_delta": {
                    "mean_lift": kv_vs_base_boot[0],
                    "bootstrap_95_ci": list(kv_vs_base_boot[1:]),
                },
                "tasks": merged_tasks,
            },
            "in_domain_suite": None,
        },
        "verified_abduction_traces": traces,
    }

    reg_f, sp_f = register_and_sync_hf_space(
        manifest=manifest,
        registry_dir="./experiments/registry",
        hf_space_data_dir="./hf_space/data",
    )
    print(f"Registered Flagship v1.0: {reg_f}\nSynced HF Space: {sp_f}")


if __name__ == "__main__":
    main()
