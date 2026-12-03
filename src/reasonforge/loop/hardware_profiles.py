"""Hardware presets for Teacher (RTX PRO 6000 96GB / DGX Spark 128GB) and Student (Mac Apple Silicon).

Generates ready-to-run:
1. `vLLM` Teacher launch scripts tuned for NVIDIA Blackwell SM120 (RTX PRO 6000 96GB GDDR7)
   and Grace Blackwell GB10 SM121 (DGX Spark 128GB Unified Memory) using NVFP4 / FP8 + FP8 KV cache.
2. `mlx-lm` "LoRA Without Regret" YAML configs targeting ALL linear & MoE expert layers on Mac
   (tuned specifically for 48GB+ Apple M-series Max/Ultra Unified Memory).
3. Optional CUDA `Unsloth + TRL` GRPO script if you offload Phase 3 RL onto the RTX PRO 6000.
"""

from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class TeacherHardwareProfile:
    profile_id: str
    device_name: str
    memory_gb: int
    recommended_model: str
    alt_fast_model: str
    quantization: str
    vllm_flags: list[str]
    notes: str

    def render_vllm_launch_script(self, port: int = 8000, use_alt_fast: bool = False) -> str:
        model = self.alt_fast_model if use_alt_fast else self.recommended_model
        flags = " \\\n  ".join(self.vllm_flags)
        return (
            "#!/usr/bin/env bash\n"
            f"# Teacher Launch Script — {self.device_name} ({self.memory_gb} GB)\n"
            f"# {self.notes}\n"
            "set -euo pipefail\n\n"
            f"vllm serve {model} \\\n"
            f"  --served-model-name reasonforge-teacher \\\n"
            f"  --host 0.0.0.0 --port {port} \\\n"
            f"  {flags}\n"
        )


@dataclass(frozen=True)
class MacStudentProfile:
    profile_id: str
    mac_tier: str
    mlx_model: str
    is_moe: bool
    batch_size: int
    lora_rank: int
    lora_scale: float
    learning_rate: float
    max_seq_length: int
    notes: str

    def render_mlx_lora_yaml(
        self,
        data_dir: str = "./mlx_data",
        adapter_dir: str = "./adapters/student_lora",
        iters: int = 400,
    ) -> str:
        if self.is_moe:
            # All-linear + MoE switch_mlp layers for Qwen3-30B-A3B in mlx-lm
            keys_block = (
                '    - "self_attn.q_proj"\n'
                '    - "self_attn.k_proj"\n'
                '    - "self_attn.v_proj"\n'
                '    - "self_attn.o_proj"\n'
                '    - "mlp.switch_mlp.gate_proj"\n'
                '    - "mlp.switch_mlp.up_proj"\n'
                '    - "mlp.switch_mlp.down_proj"\n'
                '    - "mlp.gate"'
            )
        else:
            # "LoRA Without Regret": ALL 7 attention + SwiGLU MLP linear projections!
            keys_block = (
                '    - "self_attn.q_proj"\n'
                '    - "self_attn.k_proj"\n'
                '    - "self_attn.v_proj"\n'
                '    - "self_attn.o_proj"\n'
                '    - "mlp.gate_proj"\n'
                '    - "mlp.up_proj"\n'
                '    - "mlp.down_proj"'
            )

        return (
            f"# ReasonForge 'LoRA Without Regret' Config — {self.mac_tier}\n"
            f"# {self.notes}\n"
            f"model: \"{self.mlx_model}\"\n"
            "train: true\n"
            "fine_tune_type: lora\n"
            "optimizer: adamw\n"
            f"data: \"{data_dir}\"\n"
            f"adapter_path: \"{adapter_dir}\"\n"
            "num_layers: -1\n"
            f"batch_size: {self.batch_size}\n"
            f"iters: {iters}\n"
            "val_batches: -1\n"
            f"learning_rate: {self.learning_rate}\n"
            f"max_seq_length: {self.max_seq_length}\n"
            "mask_prompt: true\n"
            "grad_checkpoint: true\n"
            "steps_per_report: 10\n"
            "steps_per_eval: 25\n"
            "save_every: 25\n"
            "lora_parameters:\n"
            f"  rank: {self.lora_rank}\n"
            f"  scale: {self.lora_scale}\n"
            "  dropout: 0.0\n"
            "  keys:\n"
            f"{keys_block}\n"
        )


TEACHER_PROFILES: dict[str, TeacherHardwareProfile] = {
    "rtx_pro_6000_96gb": TeacherHardwareProfile(
        profile_id="rtx_pro_6000_96gb",
        device_name="NVIDIA RTX PRO 6000 Blackwell Workstation",
        memory_gb=96,
        recommended_model="Qwen/Qwen3.5-122B-A10B-NVFP4",
        alt_fast_model="Qwen/Qwen3-32B-FP8",
        quantization="NVFP4 weights + FP8 KV cache",
        vllm_flags=[
            "--tensor-parallel-size 1",
            "--gpu-memory-utilization 0.92",
            "--kv-cache-dtype fp8",
            "--max-model-len 32768",
            "--enable-prefix-caching",
        ],
        notes="1,792 GB/s GDDR7 bandwidth (~6x faster single-stream decode than DGX Spark). "
        "Fits 122B-A10B in NVFP4 (~75GB) or runs 32B/35B-A3B FP8 at 100+ tok/s.",
    ),
    "dual_rtx_pro_6000_192gb": TeacherHardwareProfile(
        profile_id="dual_rtx_pro_6000_192gb",
        device_name="2x NVIDIA RTX PRO 6000 Blackwell (TP=2)",
        memory_gb=192,
        recommended_model="Qwen/Qwen3-235B-A22B-FP8",
        alt_fast_model="Qwen/Qwen3.5-122B-A10B-FP8",
        quantization="FP8 / NVFP4 Tensor Parallel",
        vllm_flags=[
            "--tensor-parallel-size 2",
            "--gpu-memory-utilization 0.92",
            "--kv-cache-dtype fp8",
            "--max-model-len 65536",
            "--enable-prefix-caching",
        ],
        notes="192GB total GDDR7 VRAM pushes frontier 235B-A22B or 122B-A10B at 130+ tok/s.",
    ),
    "dgx_spark_128gb": TeacherHardwareProfile(
        profile_id="dgx_spark_128gb",
        device_name="NVIDIA DGX Spark (GB10 Grace Blackwell)",
        memory_gb=128,
        recommended_model="Qwen/Qwen3.5-122B-A10B-NVFP4",
        alt_fast_model="Qwen/Qwen3-235B-A22B-NVFP4",
        quantization="NVFP4 on 128GB Unified LPDDR5X",
        vllm_flags=[
            "--tensor-parallel-size 1",
            "--gpu-memory-utilization 0.88",
            "--kv-cache-dtype fp8",
            "--max-model-len 32768",
            "--enable-prefix-caching",
        ],
        notes="128GB unified memory comfortably holds 122B-A10B-NVFP4 (~75GB) + long KV cache "
        "at ~15-20 tok/s—ideal for asynchronous Teacher abduction on hard Student failures.",
    ),
}

MAC_STUDENT_PROFILES: dict[str, MacStudentProfile] = {
    "m4_max_48gb_qwen25_1_5b": MacStudentProfile(
        profile_id="m4_max_48gb_qwen25_1_5b",
        mac_tier="Apple M4 Max (48 GB) — Ultra-Fast Apprenticeship 1.5B",
        mlx_model="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        is_moe=False,
        batch_size=1,
        lora_rank=32,
        lora_scale=2.0,  # Note: in mlx-lm, `scale` = alpha/rank (direct multiplier), NOT raw alpha!
        learning_rate=3.0e-5,
        max_seq_length=4096,
        notes="~1GB weights; ideal fast validation loop against 32B/122B Teachers.",
    ),
    "m4_max_48gb_qwen3_8b": MacStudentProfile(
        profile_id="m4_max_48gb_qwen3_8b",
        mac_tier="Apple M4 Max (48 GB) — Rapid Iteration Dense 8B",
        mlx_model="mlx-community/Qwen3-8B-4bit",
        is_moe=False,
        batch_size=2,
        lora_rank=64,
        lora_scale=2.0,
        learning_rate=4.0e-5,
        max_seq_length=8192,
        notes="~5GB base weights in 48GB RAM; fastest end-to-end rollout + all-linear LoRA cycle on Mac.",
    ),
    "m4_max_48gb_qwen3_14b": MacStudentProfile(
        profile_id="m4_max_48gb_qwen3_14b",
        mac_tier="Apple M4 Max (48 GB) — Dense Reasoning Sweet Spot 14B",
        mlx_model="mlx-community/Qwen3-14B-4bit",
        is_moe=False,
        batch_size=1,
        lora_rank=64,
        lora_scale=2.0,
        learning_rate=3.0e-5,
        max_seq_length=8192,
        notes="~8.5GB base weights; strong multi-step code & tool capacity within 48GB Unified Memory.",
    ),
    "m4_max_48gb_qwen3_30b_a3b": MacStudentProfile(
        profile_id="m4_max_48gb_qwen3_30b_a3b",
        mac_tier="Apple M4 Max (48 GB) — Highest Knowledge-per-FLOP Sparse MoE (30B-A3B)",
        mlx_model="mlx-community/Qwen3-30B-A3B-4bit",
        is_moe=True,
        batch_size=1,
        lora_rank=32,
        lora_scale=2.0,
        learning_rate=3.0e-5,
        max_seq_length=6144,
        notes="~17GB weights in 48GB RAM, ~3B active parameters per token: 30B knowledge with 3B rollout speed.",
    ),
}


def render_pro6000_unsloth_grpo_script(base_model: str = "Qwen/Qwen3-14B") -> str:
    """Emit an optional Phase-3 GRPO training script for the user's RTX PRO 6000 (96GB)."""
    return f'''#!/usr/bin/env python3
"""Optional Phase-3 Hybrid GRPO Polish Script (Run on RTX PRO 6000 96GB via Unsloth + TRL).

Loads `grpo_boundary_tasks.jsonl` exported by ReasonForge on your Mac and runs
critic-free Group Relative Policy Optimization using "LoRA Without Regret" settings.
"""

import json
from datasets import Dataset
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

MODEL_NAME = "{base_model}"
MAX_SEQ_LEN = 8192
LORA_RANK = 32  # RL is signal-bound; r=32 matches Full-FT ("LoRA Without Regret")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LEN,
    load_in_4bit=False,  # 96GB GDDR7 fits bf16 easily for 8B/14B!
    fast_inference=True,
    max_lora_rank=LORA_RANK,
    gpu_memory_utilization=0.75,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_RANK,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=LORA_RANK * 2,
    use_gradient_checkpointing="unsloth",
)

rows = [json.loads(line) for line in open("grpo_boundary_tasks.jsonl", encoding="utf-8")]
dataset = Dataset.from_list(rows)


def format_structure_reward(completions, **kwargs):
    scores = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        has_think = "<think>" in text and "</think>" in text
        scores.append(0.25 if has_think else -0.5)
    return scores


training_args = GRPOConfig(
    output_dir="./pro6000_grpo_adapter",
    learning_rate=5e-5,  # 10x Full-FT RL learning rate
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    num_generations=8,
    max_prompt_length=2048,
    max_completion_length=4096,
    num_train_epochs=1,
    bf16=True,
    logging_steps=5,
    save_steps=50,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[format_structure_reward],
    args=training_args,
    train_dataset=dataset,
)

if __name__ == "__main__":
    trainer.train()
    model.save_pretrained("./pro6000_grpo_adapter/final")
'''


def write_deployment_bundle(
    output_dir: str,
    teacher_profile_id: str = "rtx_pro_6000_96gb",
    student_profile_id: str = "m4_max_48gb_qwen3_14b",
    lora_iters: int = 400,
) -> dict[str, str]:
    """Write ready-to-run Teacher vLLM + Mac MLX LoRA + PRO 6000 GRPO configs into `output_dir`."""
    os.makedirs(output_dir, exist_ok=True)
    t_prof = TEACHER_PROFILES[teacher_profile_id]
    s_prof = MAC_STUDENT_PROFILES[student_profile_id]

    paths: dict[str, str] = {}
    teacher_sh = os.path.join(output_dir, f"serve_teacher_{teacher_profile_id}.sh")
    with open(teacher_sh, "w", encoding="utf-8") as f:
        f.write(t_prof.render_vllm_launch_script())
    os.chmod(teacher_sh, 0o755)
    paths["teacher_launch_script"] = teacher_sh

    mlx_yaml = os.path.join(output_dir, "mlx_lora_config.yaml")
    with open(mlx_yaml, "w", encoding="utf-8") as f:
        f.write(
            s_prof.render_mlx_lora_yaml(
                data_dir=os.path.join(output_dir, "mlx_data"),
                adapter_dir=os.path.join(output_dir, "adapters", s_prof.profile_id),
                iters=lora_iters,
            )
        )
    paths["mlx_lora_config"] = mlx_yaml

    grpo_py = os.path.join(output_dir, "train_pro6000_grpo.py")
    with open(grpo_py, "w", encoding="utf-8") as f:
        f.write(render_pro6000_unsloth_grpo_script())
    paths["pro6000_grpo_script"] = grpo_py

    return paths
