"""Command-line interface for ReasonForge (Mac Student <-> RTX PRO 6000 / DGX Spark Teacher)."""

from __future__ import annotations

import argparse
import json
import os
import sys

from reasonforge.core.llm_client import (
    LexicalBridgeLogProbScorer,
    MLXModelBackend,
    OpenAICompatibleClient,
    VLLMLogProbScorer,
)
from reasonforge.core.schema import DomainType, TaskSpec
from reasonforge.loop.hardware_profiles import (
    MAC_STUDENT_PROFILES,
    TEACHER_PROFILES,
    write_deployment_bundle,
)
from reasonforge.loop.self_learning_engine import (
    SelfLearningOrchestrator,
    run_mac_mlx_lora_training,
)
from reasonforge.icml_recorder import (
    build_icml_experiment_manifest,
    register_and_sync_hf_space,
)


class _DemoStudentClient:
    """Deterministic multi-domain Student simulator demonstrating all 3 curriculum routes."""

    def __init__(self) -> None:
        self._call_counter: dict[str, int] = {}

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        n: int = 1,
    ) -> list[str]:
        prompt = messages[-1]["content"]
        # 1. Mastered math task -> 4/4 pass -> SKIP_MASTERED
        if "compound_interest_demo" in prompt or "240 * 1.25" in prompt:
            return ["<think>\nMultiply 240 by 1.25 directly.\n</think>\nFinal Answer: 300" for _ in range(n)]

        # 2. Boundary MCP Tool task -> 2/4 pass -> SELF_GRPO
        if "query_cluster_metrics" in prompt:
            outs: list[str] = []
            for idx in range(n):
                if idx % 2 == 0:
                    outs.append(
                        '<think>\nInclude cluster_id, metric_names, and window_minutes per schema.\n</think>\n'
                        '{"name": "query_cluster_metrics", "arguments": '
                        '{"cluster_id": "prod-us-west", "metric_names": ["gpu_util"], "window_minutes": 15}}'
                    )
                else:
                    outs.append('{"name": "wrong_tool", "arguments": {}}')
            return outs

        # 3. Hard Python code task -> 0/4 pass (misses empty list & negative weight edge case) -> TEACHER_ABDUCTION
        if "weighted_moving_median" in prompt:
            return [
                "<think>\nJust sort values and pick middle index.\n</think>\n"
                "```python\ndef weighted_moving_median(values, weights):\n"
                "    s = sorted(values)\n"
                "    return s[len(s) // 2]\n```"
                for _ in range(n)
            ]

        # 4. Hard SQL task -> 0/4 pass (uses INNER JOIN instead of LEFT JOIN + COALESCE) -> TEACHER_ABDUCTION
        if "customer_spend_summary" in prompt:
            return [
                "<think>\nJoin customers and orders with INNER JOIN.\n</think>\n"
                "```sql\nSELECT c.customer_id, c.name, SUM(o.amount) AS total_spend "
                "FROM customers c INNER JOIN orders o ON c.customer_id = o.customer_id "
                "GROUP BY c.customer_id, c.name ORDER BY c.customer_id;\n```"
                for _ in range(n)
            ]

        # 5. Open-ended architecture design -> 0/4 pass (shallow, misses backoff & idempotency) -> TEACHER_ABDUCTION
        return [
            "<think>\nSend webhook HTTP POST directly.\n</think>\n"
            "Just send an HTTP POST request whenever an event happens."
            for _ in range(n)
        ]


class _DemoTeacherClient:
    """Simulates a non-streaming large Teacher on RTX PRO 6000 / DGX Spark (no raw CoT exposed)."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        n: int = 1,
    ) -> list[str]:
        sys_msg = messages[0]["content"] if messages else ""
        user_msg = messages[-1]["content"]

        # Synthesis prompts (Blind or Contrastive Abduction)
        if "Contrastive Reasoning Bridge Synthesizer" in sys_msg or "analytical reasoning chain" in sys_msg:
            if "weighted_moving_median" in user_msg:
                return [
                    "Let's examine the inputs `values` and `weights` carefully. A naive unweighted median "
                    "ignores `weights` and crashes when `values` is empty. First, we must guard against "
                    "empty inputs or mismatched lengths by raising `ValueError`, and reject negative weights. "
                    "Next, sorting `(value, weight)` pairs by value lets us accumulate total weight and "
                    "locate the first element whose cumulative weight reaches at least half of total positive weight."
                    for _ in range(n)
                ]
            if "customer_spend_summary" in user_msg:
                return [
                    "Let's check the relational requirements for `customers` and `orders`. Using an `INNER JOIN` "
                    "would silently drop customers who have placed zero orders. To include every customer with "
                    "`0` spend when unmatched, we must use a `LEFT JOIN` from `customers` to `orders` and wrap "
                    "`SUM(o.amount)` with `COALESCE(..., 0)` before grouping and ordering by `c.customer_id`."
                    for _ in range(n)
                ]
            return [
                "Let's decompose the webhook reliability constraints from the prompt. Sending fire-and-forget "
                "POST requests fails under transient network timeouts and risks duplicate processing on retries. "
                "Therefore, we need persistent outbox queueing, exponential backoff with jitter for rate-limit "
                "resilience, and a unique `idempotency_key` header signed with HMAC so receivers deduplicate safely."
                for _ in range(n)
            ]

        # Raw Teacher Task Solutions (notice: zero `<think>` exposed by the Teacher!)
        if "weighted_moving_median" in user_msg:
            return [
                "```python\ndef weighted_moving_median(values: list[float], weights: list[float]) -> float:\n"
                "    if not values or len(values) != len(weights):\n"
                "        raise ValueError('Non-empty equal-length inputs required')\n"
                "    if any(w < 0 for w in weights) or sum(weights) <= 0:\n"
                "        raise ValueError('Weights must be non-negative with positive sum')\n"
                "    pairs = sorted(zip(values, weights), key=lambda x: x[0])\n"
                "    half = sum(weights) / 2.0\n"
                "    acc = 0.0\n"
                "    for val, w in pairs:\n"
                "        acc += w\n"
                "        if acc >= half:\n"
                "            return float(val)\n"
                "    return float(pairs[-1][0])\n```"
            ]
        if "customer_spend_summary" in user_msg:
            return [
                "```sql\nSELECT c.customer_id, c.name, COALESCE(SUM(o.amount), 0) AS total_spend\n"
                "FROM customers c\n"
                "LEFT JOIN orders o ON c.customer_id = o.customer_id\n"
                "GROUP BY c.customer_id, c.name\n"
                "ORDER BY c.customer_id;\n```"
            ]
        return [
            "1. **Transactional Outbox Queue**: Persist outbound events atomically alongside DB writes.\n"
            "2. **Exponential Backoff with Jitter**: Retry 5xx/timeout responses using capped backoff to prevent thundering herds.\n"
            "3. **Idempotency & HMAC Signatures**: Attach a deterministic `idempotency_key` and HMAC-SHA256 signature header so consumers safely deduplicate replays."
        ]


def build_demo_tasks() -> list[TaskSpec]:
    return [
        TaskSpec(
            task_id="math_compound_interest_demo",
            domain=DomainType.MATH_LOGIC,
            prompt="[compound_interest_demo] Compute 240 * 1.25 and output `Final Answer: <number>`.",
            expected_answer="300",
        ),
        TaskSpec(
            task_id="mcp_cluster_metrics",
            domain=DomainType.TOOL_MCP,
            prompt="Call `query_cluster_metrics` for cluster `prod-us-west` inspecting `['gpu_util']` over the last 15 minutes.",
            tool_schemas=[
                {
                    "name": "query_cluster_metrics",
                    "required": ["cluster_id", "metric_names", "window_minutes"],
                }
            ],
            expected_schema={
                "name": "query_cluster_metrics",
                "required_arguments": ["cluster_id", "metric_names", "window_minutes"],
                "exact_arguments": {"cluster_id": "prod-us-west", "window_minutes": 15},
                "allowed_arguments": ["cluster_id", "metric_names", "window_minutes"],
            },
        ),
        TaskSpec(
            task_id="code_weighted_median",
            domain=DomainType.CODE,
            prompt=(
                "Implement `weighted_moving_median(values: list[float], weights: list[float]) -> float` "
                "that returns the lower weighted median, raising `ValueError` on empty inputs, length mismatch, "
                "negative weights, or zero total weight."
            ),
            test_code=(
                "assert weighted_moving_median([10, 20, 30], [1, 1, 10]) == 30.0\n"
                "assert weighted_moving_median([30, 10, 20], [10, 1, 1]) == 20.0 or weighted_moving_median([30, 10, 20], [1, 10, 1]) == 10.0\n"
                "try:\n"
                "    weighted_moving_median([], [])\n"
                "    assert False, 'Expected ValueError on empty'\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        ),
        TaskSpec(
            task_id="sql_customer_spend",
            domain=DomainType.SQL_DATA,
            prompt=(
                "[customer_spend_summary] Write a SQLite query returning `(customer_id, name, total_spend)` "
                "for ALL customers in `customers(customer_id, name)` joined with `orders(order_id, customer_id, amount)`, "
                "showing `0` for customers with no orders, ordered by `customer_id`."
            ),
            test_code=(
                "CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT);\n"
                "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER);\n"
                "INSERT INTO customers VALUES (1, 'Alice'), (2, 'Bob'), (3, 'Cara');\n"
                "INSERT INTO orders VALUES (101, 1, 50), (102, 1, 70), (103, 3, 40);\n"
            ),
            reference_solution=(
                "SELECT c.customer_id, c.name, COALESCE(SUM(o.amount), 0) AS total_spend "
                "FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id "
                "GROUP BY c.customer_id, c.name ORDER BY c.customer_id;"
            ),
        ),
        TaskSpec(
            task_id="open_webhook_architecture",
            domain=DomainType.OPEN_ENDED,
            prompt="Design a production webhook delivery subsystem handling transient failures, rate limits, and duplicate event protection.",
            metadata={
                "rubric_criteria": [
                    {"id": "outbox_queue", "must_contain_any": ["outbox", "queue", "persist"]},
                    {"id": "backoff_jitter", "must_contain_any": ["exponential backoff", "jitter"]},
                    {"id": "idempotency", "must_contain_any": ["idempotency", "deduplicate"]},
                ]
            },
        ),
    ]


def _cmd_profiles(_args: argparse.Namespace) -> int:
    print("=== Teacher Workstation Profiles (RTX PRO 6000 / DGX Spark) ===")
    for pid, p in TEACHER_PROFILES.items():
        print(f"  [{pid}] {p.device_name} ({p.memory_gb} GB)")
        print(f"      Primary Model : {p.recommended_model} ({p.quantization})")
        print(f"      Fast Alt Model: {p.alt_fast_model}")
        print(f"      Notes         : {p.notes}\n")

    print("=== Mac Apple Silicon Student Profiles ===")
    for sid, s in MAC_STUDENT_PROFILES.items():
        print(f"  [{sid}] {s.mac_tier}")
        print(f"      MLX Model     : {s.mlx_model} (rank={s.lora_rank}, lr={s.learning_rate})")
        print(f"      Notes         : {s.notes}\n")
    return 0


def _cmd_emit_configs(args: argparse.Namespace) -> int:
    written = write_deployment_bundle(
        output_dir=args.output_dir,
        teacher_profile_id=args.teacher_profile,
        student_profile_id=args.student_profile,
    )
    print("Generated deployment & LoRA-Without-Regret bundle:")
    for key, path in written.items():
        print(f"  - {key}: {path}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = args.output_dir
    write_deployment_bundle(
        output_dir=out_dir,
        teacher_profile_id="rtx_pro_6000_96gb",
        student_profile_id="m4_max_48gb_qwen3_14b",
    )
    orchestrator = SelfLearningOrchestrator(
        student_client=_DemoStudentClient(),
        teacher_client=_DemoTeacherClient(),
        student_scorer=LexicalBridgeLogProbScorer(),
        rollouts_per_task=4,
    )
    summary = orchestrator.run_round(build_demo_tasks(), output_dir=out_dir)

    print("=== ReasonForge 5-Domain Self-Learning Demo Summary ===")
    print(f"Total Tasks              : {summary.total_tasks}")
    print(f"Skipped (Mastered 4/4)   : {summary.skipped_mastered}")
    print(f"Routed to Self-GRPO      : {summary.routed_self_grpo}")
    print(f"Routed to Teacher Abduct : {summary.routed_teacher_abduction}")
    print(f"Verified 4-Gate Records  : {summary.verified_contrastive_records}")
    print("\nPer-Task Routing & 4-Gate Verification Breakdown:")
    for item in summary.outcomes:
        line = f"  - {item.task_id:<28} [{item.domain:<10}] -> {item.route.value} (pass={item.student_pass_count}/{item.rollout_count})"
        if item.selected_report is not None:
            line += f"\n      {item.selected_report.summary()}"
        print(line)
    print("\nExported Training Artifacts:")
    for k, v in summary.exported_files.items():
        print(f"  - {k}: {v}")
    return 0


def _cmd_run_loop(args: argparse.Namespace) -> int:
    tasks: list[TaskSpec] = []
    with open(args.tasks_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tasks.append(TaskSpec.from_dict(json.loads(line)))

    teacher_client = OpenAICompatibleClient(
        model=args.teacher_model,
        base_url=args.teacher_url,
        api_key=args.teacher_api_key,
    )

    if args.student_backend == "mlx":
        mlx_backend = MLXModelBackend(
            model_path=args.student_model,
            adapter_path=args.adapter_path,
        )
        student_client = mlx_backend
        student_scorer = mlx_backend
    else:
        student_client = OpenAICompatibleClient(
            model=args.student_model,
            base_url=args.student_url,
            api_key=args.student_api_key,
        )
        student_scorer = (
            VLLMLogProbScorer(model=args.student_model, base_url=args.student_url, api_key=args.student_api_key)
            if args.scorer_backend == "vllm"
            else LexicalBridgeLogProbScorer()
        )

    bundle = write_deployment_bundle(
        output_dir=args.output_dir,
        teacher_profile_id=args.teacher_profile,
        student_profile_id=args.student_profile,
        lora_iters=args.lora_iters,
    )
    orchestrator = SelfLearningOrchestrator(
        student_client=student_client,
        teacher_client=teacher_client,
        student_scorer=student_scorer,
        rollouts_per_task=args.rollouts,
    )
    summary = orchestrator.run_round(tasks, output_dir=args.output_dir)
    print(
        f"Round complete: mastered={summary.skipped_mastered}, self_grpo={summary.routed_self_grpo}, "
        f"verified_teacher_abduction={summary.verified_contrastive_records}"
    )
    for item in summary.outcomes:
        line = f"  - {item.task_id:<26} [{item.domain:<10}] -> {item.route.value} (pass={item.student_pass_count}/{item.rollout_count})"
        if item.selected_report is not None:
            line += f"\n      {item.selected_report.summary()}"
        print(line)

    if args.auto_train_mlx and summary.verified_contrastive_records + summary.routed_self_grpo > 0:
        print(f"Starting Apple Silicon MLX LoRA training with {bundle['mlx_lora_config']}...")
        return run_mac_mlx_lora_training(bundle["mlx_lora_config"])
    return 0


def _cmd_record_icml(args: argparse.Namespace) -> int:
    curve = None
    if args.curve_json and os.path.isfile(args.curve_json):
        with open(args.curve_json, encoding="utf-8") as fc:
            curve = json.load(fc)

    manifest = build_icml_experiment_manifest(
        exp_id=args.exp_id,
        title_en=args.title_en,
        title_zh=args.title_zh,
        stage_badge=args.stage_badge,
        run_dir=args.run_dir,
        student_model=args.student_model,
        teacher_model=args.teacher_model,
        student_hardware=args.student_hw,
        teacher_hardware=args.teacher_hw,
        in_domain_eval_path=args.in_domain_eval,
        heldout_eval_path=args.heldout_eval,
        training_curve=curve,
        notes_en=args.notes_en,
        notes_zh=args.notes_zh,
    )
    reg_file, space_file = register_and_sync_hf_space(
        manifest=manifest,
        registry_dir=args.registry_dir,
        hf_space_data_dir=args.hf_space_data_dir,
    )
    print(f"Recorded ICML-2026 manifest : {reg_file}")
    print(f"Synced bilingual HF Space   : {space_file}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reasonforge",
        description="Contrastive Behavioral Abduction & High-ROI Self-Learning (Mac <-> RTX PRO 6000 / DGX Spark).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("profiles", help="List RTX PRO 6000 / DGX Spark Teacher & Mac MLX Student profiles.")

    emit_p = sub.add_parser("emit-configs", help="Generate Teacher vLLM & Mac MLX LoRA-Without-Regret configs.")
    emit_p.add_argument("--output-dir", default="./runs/setup")
    emit_p.add_argument("--teacher-profile", choices=list(TEACHER_PROFILES.keys()), default="rtx_pro_6000_96gb")
    emit_p.add_argument("--student-profile", choices=list(MAC_STUDENT_PROFILES.keys()), default="m4_max_48gb_qwen3_14b")

    demo_p = sub.add_parser("demo", help="Run offline 5-domain end-to-end verification & export demo.")
    demo_p.add_argument("--output-dir", default="./runs/demo_round")

    loop_p = sub.add_parser("run-loop", help="Run live Mac Student <-> PRO 6000 / DGX Spark Teacher round.")
    loop_p.add_argument("--tasks-file", required=True, help="Path to JSONL file of TaskSpec objects.")
    loop_p.add_argument("--output-dir", default="./runs/round_01")
    loop_p.add_argument("--teacher-url", default=os.environ.get("TEACHER_BASE_URL", "http://localhost:8000/v1"))
    loop_p.add_argument("--teacher-model", default="reasonforge-teacher")
    loop_p.add_argument("--teacher-api-key", default=os.environ.get("TEACHER_API_KEY", "EMPTY"))
    loop_p.add_argument("--student-backend", choices=["mlx", "openai"], default="mlx")
    loop_p.add_argument("--student-model", default="mlx-community/Qwen3-14B-4bit")
    loop_p.add_argument("--adapter-path", default=None)
    loop_p.add_argument("--student-url", default="http://localhost:8080/v1")
    loop_p.add_argument("--student-api-key", default="EMPTY")
    loop_p.add_argument("--scorer-backend", choices=["vllm", "heuristic"], default="heuristic")
    loop_p.add_argument("--teacher-profile", choices=list(TEACHER_PROFILES.keys()), default="rtx_pro_6000_96gb")
    loop_p.add_argument("--student-profile", choices=list(MAC_STUDENT_PROFILES.keys()), default="m4_max_48gb_qwen3_14b")
    loop_p.add_argument("--rollouts", type=int, default=4)
    loop_p.add_argument("--lora-iters", type=int, default=80, help="MLX LoRA training iterations per round.")
    loop_p.add_argument("--auto-train-mlx", action="store_true", help="Immediately launch `mlx_lm lora` on Mac.")

    rec_p = sub.add_parser("record-icml", help="Record an experiment run into the ICML-2026 registry & HF Space.")
    rec_p.add_argument("--exp-id", required=True)
    rec_p.add_argument("--title-en", required=True)
    rec_p.add_argument("--title-zh", required=True)
    rec_p.add_argument("--stage-badge", default="Pilot v0.1")
    rec_p.add_argument("--run-dir", required=True)
    rec_p.add_argument("--student-model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    rec_p.add_argument("--teacher-model", default="qwen2.5:32b-instruct")
    rec_p.add_argument("--student-hw", default="Apple M4 Max (48 GB Unified Memory, Metal MLX)")
    rec_p.add_argument("--teacher-hw", default="NVIDIA DGX Spark (GB10 Grace Blackwell, 128 GB)")
    rec_p.add_argument("--in-domain-eval", default=None)
    rec_p.add_argument("--heldout-eval", default=None)
    rec_p.add_argument("--curve-json", default=None)
    rec_p.add_argument("--notes-en", default="")
    rec_p.add_argument("--notes-zh", default="")
    rec_p.add_argument("--registry-dir", default="./experiments/registry")
    rec_p.add_argument("--hf-space-data-dir", default="./hf_space/data")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "profiles":
        return _cmd_profiles(args)
    if args.command == "emit-configs":
        return _cmd_emit_configs(args)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "run-loop":
        return _cmd_run_loop(args)
    if args.command == "record-icml":
        return _cmd_record_icml(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
