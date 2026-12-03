#!/usr/bin/env python3
"""Register `ablation_v02_results.json` into the ICML-2026 Registry & Bilingual HF Space."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import platform

from reasonforge.icml_recorder import register_and_sync_hf_space, sha256_file


def main() -> None:
    res_path = "./runs/ablation_v02/ablation_v02_results.json"
    with open(res_path, encoding="utf-8") as f:
        ab = json.load(f)

    arm0 = ab["arms"]["arm0_base"]
    arm1 = ab["arms"]["arm1_action_only_sft"]
    arm2 = ab["arms"]["arm2_naive_unfiltered_cot"]
    arm3 = ab["arms"]["arm3_reasonforge_4gate"]

    # Map Base vs ReasonForge into standard `unseen_heldout_suite` schema + full `four_arm_ablation` block!
    merged_tasks = []
    for b_row, a1_row, a2_row, r_row in zip(
        arm0["tasks"], arm1["tasks"], arm2["tasks"], arm3["tasks"]
    ):
        merged_tasks.append(
            {
                "task_id": b_row["task_id"],
                "domain": b_row["domain"],
                "base_passed": b_row["passed"],
                "action_sft_passed": a1_row["passed"],
                "naive_cot_passed": a2_row["passed"],
                "tuned_passed": r_row["passed"],
                "base_think": b_row["has_think"],
                "tuned_think": r_row["has_think"],
                "tuned_thought_words": r_row["thought_words"],
            }
        )

    cfg_path = "./runs/ablation_v02/arm3_reasonforge_4gate/mlx_lora_config.yaml"
    yaml_text = open(cfg_path, encoding="utf-8").read() if os.path.isfile(cfg_path) else ""

    manifest = {
        "schema": "reasonforge.icml2026.experiment.v1",
        "experiment_id": "exp_20261203_ablation_v02",
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": {
            "en": "Ablation v0.2: 4-Arm Controlled Study (N=40 Unseen Multi-Domain)",
            "zh_tw": "控制消融實驗 v0.2：四組嚴格對照研究（N=40 完全未見跨領域評測）",
        },
        "stage_badge": "Ablation v0.2 (4-Arm Controlled)",
        "notes": {
            "en": "N=40 unseen 4-arm study (32.8B PRO 6000 Teacher -> 3.1B M4 Max Student): ReasonForge 4-Gate (67.5%, <think>=37/40) beats Base (62.5%) and Unfiltered Naive CoT (62.5%, +0% lift due to hindsight noise), winning SQL outright (80% vs 20% Base & 70% Action-Only SFT), while revealing an 'over-thinking tax' on simple JSON schemas vs Action-Only SFT (82.5%) that motivates Hybrid Selective <think> + GRPO.",
            "zh_tw": "N=40 完全未見四組控制消融（PRO 6000 32.8B 教師 -> M4 Max 3.1B 學生）：ReasonForge 四重驗證（67.5%, <think>=37/40）擊敗原始模型（62.5%）與未過濾事後諸葛 CoT（62.5%，因事後噪音零提升），並於複雜 SQL 關聯推理奪冠（80% 對比原始 20% 與純行動 SFT 70%）；同時揭示 3B 小模型在已掌握簡單 JSON 工具題強制長思考之「過度思考稅」（純行動 SFT 82.5%），直接指明下一階段「混合選擇性思考 + GRPO」最佳路徑。",
        },
        "models": {
            "student_checkpoint": ab["student_model"],
            "teacher_checkpoint": ab["teacher_model"],
            "teacher_streams_cot": False,
            "parameter_ratio_teacher_to_student": "10.6x (32.8B -> 3.1B)",
        },
        "hardware_and_runtime": {
            "student_node": "Apple M4 Max (48 GB Unified Memory, Metal MLX)",
            "teacher_node": ab.get("teacher_hardware", "NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7) / DGX Spark"),
            "host_os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python_version": platform.python_version(),
        },
        "decoding_and_training_hyperparameters": {
            "rollout_temperature": 0.6,
            "eval_temperature": 0.0,
            "rollouts_per_task": 2,
            "lora_config_yaml": yaml_text,
        },
        "checksums_sha256": {
            "ablation_v02_results_json": sha256_file(res_path),
            "mlx_lora_config_yaml": sha256_file(cfg_path),
            "arm1_action_only_adapters": ab["training_runs"]["arm1_action_only_sft"]["adapter_sha256"],
            "arm2_naive_cot_adapters": ab["training_runs"]["arm2_naive_unfiltered_cot"]["adapter_sha256"],
            "final_adapters_safetensors": ab["training_runs"]["arm3_reasonforge_4gate"]["adapter_sha256"],
        },
        "training_curve": ab["training_runs"]["arm3_reasonforge_4gate"]["curve"],
        "four_arm_ablation": {
            "arms": ab["arms"],
            "paired_significance_vs_reasonforge": ab["paired_significance_vs_reasonforge"],
            "triage_counts": ab["triage_counts"],
        },
        "evaluations": {
            "unseen_heldout_suite": {
                "total_tasks": arm3["total"],
                "base": {
                    "passed": arm0["passed"],
                    "pass_rate": arm0["pass_rate"],
                    "wilson_95_ci": arm0["wilson_95_ci"],
                    "explicit_think_count": arm0["explicit_think_count"],
                },
                "tuned": {
                    "passed": arm3["passed"],
                    "pass_rate": arm3["pass_rate"],
                    "wilson_95_ci": arm3["wilson_95_ci"],
                    "explicit_think_count": arm3["explicit_think_count"],
                },
                "paired_delta": ab["paired_significance_vs_reasonforge"]["vs_base"],
                "tasks": merged_tasks,
            },
            "in_domain_suite": None,
        },
        "verified_abduction_traces": ab["verified_abduction_traces"],
    }

    reg_f, sp_f = register_and_sync_hf_space(
        manifest=manifest,
        registry_dir="./experiments/registry",
        hf_space_data_dir="./hf_space/data",
    )
    print(f"Registered Ablation v0.2: {reg_f}\nSynced HF Space: {sp_f}")


if __name__ == "__main__":
    main()
