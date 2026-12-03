#!/usr/bin/env python3
"""Register 6-Way Unified Comparison, KV-Harness Baking & Fusion Study (`fusion_v03_results.json`) into HF Space."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import platform

from reasonforge.icml_recorder import register_and_sync_hf_space, sha256_file


def main() -> None:
    res_path = "./runs/fusion_v03/fusion_v03_results.json"
    with open(res_path, encoding="utf-8") as f:
        fu = json.load(f)

    w0 = fu["ways"]["way0_base"]
    w1 = fu["ways"]["way1_action_only"]
    w2 = fu["ways"]["way2_hidden_cot_abduction"]
    w3 = fu["ways"]["way3_raw_teacher_cot"]
    w4 = fu["ways"]["way4_kv_harness_baked"]
    w5 = fu["ways"]["way5_combined_all_fusion"]

    # Determine best ReasonForge reasoning arm between Way 4 (KV-Harness Baked) and Way 5 (Combined All-In Fusion)
    best_arm = w5 if w5["pass_rate"] >= w4["pass_rate"] else w4
    best_lift_key = "fusion_vs_base" if w5["pass_rate"] >= w4["pass_rate"] else "kv_harness_vs_base"

    merged_tasks = []
    for r0, r1, r2, r3, r4, r5 in zip(
        w0["tasks"], w1["tasks"], w2["tasks"], w3["tasks"], w4["tasks"], w5["tasks"]
    ):
        merged_tasks.append(
            {
                "task_id": r0["task_id"],
                "domain": r0["domain"],
                "base_passed": r0["passed"],
                "action_sft_passed": r1["passed"],
                "hidden_abduct_passed": r2["passed"],
                "raw_teacher_passed": r3["passed"],
                "kv_harness_passed": r4["passed"],
                "fusion_passed": r5["passed"],
                "tuned_passed": best_arm["tasks"][len(merged_tasks)]["passed"],
                "base_think": r0["has_think"],
                "tuned_think": r5["has_think"],
                "tuned_thought_words": r5["thought_words"],
            }
        )

    cfg_path = "./runs/fusion_v03/way5_combined_all_fusion/mlx_lora_config.yaml"
    yaml_text = open(cfg_path, encoding="utf-8").read() if os.path.isfile(cfg_path) else ""

    manifest = {
        "schema": "reasonforge.icml2026.experiment.v1",
        "experiment_id": "exp_20261203_fusion_v03",
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": {
            "en": "Fusion v0.3: 6-Way Qwen3 Study — KV-Harness Baking vs. Abduction vs. Raw Teacher CoT vs. All-In Fusion (N=32 Multi-Hop)",
            "zh_tw": "六路對照與融合實驗 v0.3：KV-Cache 提示烘烤 vs. 隱藏思維鏈逆向歸因 vs. 原生教師 CoT vs. 全融合錦標賽（N=32 多步推理）",
        },
        "stage_badge": "Fusion v0.3 (6-Way Modern Qwen3)",
        "notes": {
            "en": (
                f"6-Way Qwen3-32B-AWQ -> Qwen3-1.7B-4bit multi-hop study (N=32 unseen): "
                f"Base={100*w0['pass_rate']:.1f}%, Action-Only={100*w1['pass_rate']:.1f}%, "
                f"Post-Hoc Abduction={100*w2['pass_rate']:.1f}%, Raw Teacher CoT={100*w3['pass_rate']:.1f}%, "
                f"KV-Harness Baked={100*w4['pass_rate']:.1f}%, Combined All-In Fusion={100*w5['pass_rate']:.1f}%. "
                f"4-Gate Tournament picks: {fu['tournament_picks']}."
            ),
            "zh_tw": (
                f"Qwen3-32B-AWQ 對 Qwen3-1.7B-4bit 六路多步推理對照（N=32 未見題庫）："
                f"原始模型={100*w0['pass_rate']:.1f}%、純行動無思考={100*w1['pass_rate']:.1f}%、"
                f"事後逆向歸因={100*w2['pass_rate']:.1f}%、原生教師 CoT={100*w3['pass_rate']:.1f}%、"
                f"KV-Harness 提示烘烤={100*w4['pass_rate']:.1f}%、全融合錦標賽={100*w5['pass_rate']:.1f}%。"
                f"四重驗證錦標賽選中分佈：{fu['tournament_picks']}。"
            ),
        },
        "models": {
            "student_checkpoint": fu["student_model"],
            "teacher_checkpoint": "Qwen/Qwen3-32B-AWQ",
            "teacher_streams_cot": True,
            "parameter_ratio_teacher_to_student": "19.3x (32.8B -> 1.7B Qwen3)",
        },
        "hardware_and_runtime": {
            "student_node": "Apple M4 Max (48 GB Unified Memory, Metal MLX)",
            "teacher_node": "NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, vLLM awq_marlin)",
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
            "fusion_v03_results_json": sha256_file(res_path),
            "mlx_lora_config_yaml": sha256_file(cfg_path),
            "way1_action_only_adapters": fu["training_runs"]["way1_action_only"]["adapter_sha256"],
            "way2_hidden_abduction_adapters": fu["training_runs"]["way2_hidden_cot_abduction"]["adapter_sha256"],
            "way3_raw_teacher_adapters": fu["training_runs"]["way3_raw_teacher_cot"]["adapter_sha256"],
            "way4_kv_harness_adapters": fu["training_runs"]["way4_kv_harness_baked"]["adapter_sha256"],
            "way5_combined_fusion_adapters": fu["training_runs"]["way5_combined_all_fusion"]["adapter_sha256"],
        },
        "training_curve": fu["training_runs"]["way5_combined_all_fusion"]["curve"],
        "six_way_fusion": {
            "ways": fu["ways"],
            "tournament_picks": fu["tournament_picks"],
            "paired_lifts": fu["paired_lifts"],
        },
        "evaluations": {
            "unseen_heldout_suite": {
                "total_tasks": best_arm["total"],
                "base": {
                    "passed": w0["passed"],
                    "pass_rate": w0["pass_rate"],
                    "wilson_95_ci": w0["wilson_95_ci"],
                    "explicit_think_count": w0["explicit_think_count"],
                },
                "tuned": {
                    "passed": best_arm["passed"],
                    "pass_rate": best_arm["pass_rate"],
                    "wilson_95_ci": best_arm["wilson_95_ci"],
                    "explicit_think_count": best_arm["explicit_think_count"],
                },
                "paired_delta": {
                    "mean_lift": fu["paired_lifts"][best_lift_key][0],
                    "bootstrap_95_ci": list(fu["paired_lifts"][best_lift_key][1:]),
                },
                "tasks": merged_tasks,
            },
            "in_domain_suite": None,
        },
        "verified_abduction_traces": fu["verified_abduction_traces"],
    }

    reg_f, sp_f = register_and_sync_hf_space(
        manifest=manifest,
        registry_dir="./experiments/registry",
        hf_space_data_dir="./hf_space/data",
    )
    print(f"Registered Fusion v0.3: {reg_f}\nSynced HF Space: {sp_f}")


if __name__ == "__main__":
    main()
