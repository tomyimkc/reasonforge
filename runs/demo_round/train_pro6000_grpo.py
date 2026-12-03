#!/usr/bin/env python3
"""Optional Phase-3 Hybrid GRPO Polish Script (Run on RTX PRO 6000 96GB via Unsloth + TRL).

Loads `grpo_boundary_tasks.jsonl` exported by ReasonForge on your Mac and runs
critic-free Group Relative Policy Optimization using "LoRA Without Regret" settings.
"""

import json
from datasets import Dataset
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

MODEL_NAME = "Qwen/Qwen3-14B"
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
