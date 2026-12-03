"""End-to-end unit and integration tests for ReasonForge."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from reasonforge.abduction.kv_harness import parse_kv_harness_output
from reasonforge.abduction.synthesizer import CandidateThought, ContrastiveReasoningSynthesizer
from reasonforge.cli import build_demo_tasks, main as cli_main
from reasonforge.core.llm_client import LexicalBridgeLogProbScorer
from reasonforge.core.schema import ActionType, CurriculumRoute, DomainType, TaskSpec
from reasonforge.forensics.analyzer import MultiDomainForensicsAnalyzer
from reasonforge.loop.hardware_profiles import write_deployment_bundle
from reasonforge.icml_recorder import paired_bootstrap_diff_ci_95, wilson_ci_95
from reasonforge.verifiers.outcome_verifier import DualModeOutcomeVerifier
from reasonforge.verifiers.thought_verifier import FourGateThoughtVerifier, VerifierThresholds


class ReasonForgeEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.analyzer = MultiDomainForensicsAnalyzer()
        self.scorer = LexicalBridgeLogProbScorer()
        self.thought_verifier = FourGateThoughtVerifier(
            student_scorer=self.scorer,
            thresholds=VerifierThresholds(min_info_gain_nats=0.005),
        )
        self.outcome_verifier = DualModeOutcomeVerifier()

    def test_code_and_sql_contrastive_forensics(self) -> None:
        state = "Write `safe_ratio(num, den)` returning 0.0 when `den` is 0 or None."
        student_bad = "def safe_ratio(num, den):\n    return num / den"
        teacher_good = (
            "def safe_ratio(num, den):\n"
            "    if den is None or den == 0:\n"
            "        return 0.0\n"
            "    return secret_internal_scale * (num / den)"
        )
        forensics = self.analyzer.analyze(
            domain=DomainType.CODE,
            action_type=ActionType.CODE_EDIT,
            state_text=state,
            target_action=teacher_good,
            student_failed_action=student_bad,
        )
        self.assertIn("secret_internal_scale", forensics.novel_identifiers_in_action)
        self.assertTrue(any("guard" in d.lower() or "boundary" in d.lower() for d in forensics.contrastive_deltas))

    def test_gate1_blocks_hindsight_smuggling_and_verbatim_copy(self) -> None:
        state = "Implement `parse_port(raw_str)` validating 1..65535."
        teacher_action = (
            "def parse_port(raw_str):\n"
            "    val = _hidden_rfc_port_helper(raw_str)\n"
            "    if val < 1 or val > 65535:\n"
            "        raise ValueError('bad port')\n"
            "    return val"
        )
        forensics = self.analyzer.analyze(
            domain=DomainType.CODE,
            action_type=ActionType.CODE_EDIT,
            state_text=state,
            target_action=teacher_action,
        )
        # Case A: Hindsight phrase + ungrounded novel symbol `_hidden_rfc_port_helper` (allow=0)
        strict_verifier = FourGateThoughtVerifier(
            student_scorer=self.scorer,
            thresholds=VerifierThresholds(max_unframed_novel_symbols=0),
        )
        leaky_candidate = CandidateThought(
            thought=(
                "Looking at the teacher's solution, we should call `_hidden_rfc_port_helper` "
                "and check 1..65535."
            ),
            synthesis_mode="contrastive_abduction",
            forensics=forensics,
        )
        rep = strict_verifier.verify(
            candidate=leaky_candidate,
            state_text=state,
            teacher_action=teacher_action,
        )
        self.assertFalse(rep.passed_all_gates)
        self.assertFalse(rep.gate_results[0].passed)

        # Case B: Clean grounded causal reasoning passes all 4 gates!
        clean_candidate = CandidateThought(
            thought=(
                "We need `parse_port(raw_str)` to convert the input and enforce TCP/UDP port bounds. "
                "If the parsed integer `val` is below 1 or above 65535, we must raise `ValueError` "
                "rather than returning an invalid port."
            ),
            synthesis_mode="contrastive_abduction",
            forensics=forensics,
        )
        clean_rep = self.thought_verifier.verify(
            candidate=clean_candidate,
            state_text=state,
            teacher_action="def parse_port(raw_str):\n    val = int(raw_str)\n    if val < 1 or val > 65535:\n        raise ValueError('bad')\n    return val",
            student_failed_action="def parse_port(raw_str):\n    return int(raw_str)",
        )
        self.assertTrue(clean_rep.passed_all_gates, msg=clean_rep.summary())

    def test_dual_mode_verifiers_across_domains(self) -> None:
        tasks = {t.task_id: t for t in build_demo_tasks()}

        # 1. Code sandbox execution pass & fail
        code_task = tasks["code_weighted_median"]
        bad_res = self.outcome_verifier.verify_action(
            code_task, "def weighted_moving_median(v, w): return v[0]"
        )
        self.assertFalse(bad_res.passed)

        # 2. SQLite in-memory equivalence pass & fail
        sql_task = tasks["sql_customer_spend"]
        inner_join_fail = self.outcome_verifier.verify_action(
            sql_task,
            "SELECT c.customer_id, c.name, SUM(o.amount) FROM customers c INNER JOIN orders o ON c.customer_id = o.customer_id GROUP BY 1, 2;",
        )
        self.assertFalse(inner_join_fail.passed)
        left_join_pass = self.outcome_verifier.verify_action(
            sql_task,
            sql_task.reference_solution or "",
        )
        self.assertTrue(left_join_pass.passed)

        # 3. Anti-gaming check blocks repetitive keyword stuffing on open-ended rubrics!
        open_task = tasks["open_webhook_architecture"]
        stuffed = " ".join(["outbox exponential backoff idempotency"] * 12)
        stuffed_res = self.outcome_verifier.verify_action(open_task, stuffed)
        self.assertFalse(stuffed_res.passed)

    def test_cli_demo_and_hardware_config_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rc = cli_main(["demo", "--output-dir", tmpdir])
            self.assertEqual(rc, 0)

            # Verify exported files exist and contain verified records
            sft_file = os.path.join(tmpdir, "sft_opd_verified.jsonl")
            dpo_file = os.path.join(tmpdir, "dpo_contrastive_pairs.jsonl")
            grpo_file = os.path.join(tmpdir, "grpo_boundary_tasks.jsonl")
            mlx_cfg = os.path.join(tmpdir, "mlx_lora_config.yaml")
            pro6000_sh = os.path.join(tmpdir, "serve_teacher_rtx_pro_6000_96gb.sh")

            for p in (sft_file, dpo_file, grpo_file, mlx_cfg, pro6000_sh):
                self.assertTrue(os.path.exists(p), f"Missing expected artifact: {p}")

            with open(sft_file, encoding="utf-8") as f:
                sft_rows = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(sft_rows), 3)  # Code + SQL + Open-Ended hard tasks verified!
            for row in sft_rows:
                assistant_msg = row["messages"][1]["content"]
                self.assertIn("<think>", assistant_msg)
                self.assertIn("</think>", assistant_msg)

            # Also verify DGX Spark + Sparse MoE 30B-A3B bundle generation
            spark_dir = os.path.join(tmpdir, "spark_bundle")
            bundle = write_deployment_bundle(
                output_dir=spark_dir,
                teacher_profile_id="dgx_spark_128gb",
                student_profile_id="m4_max_48gb_qwen3_30b_a3b",
            )
            with open(bundle["mlx_lora_config"], encoding="utf-8") as f:
                yaml_text = f.read()
            self.assertIn("mlp.switch_mlp.gate_proj", yaml_text)
            self.assertIn("mask_prompt: true", yaml_text)

    def test_icml_confidence_intervals_and_recorder(self) -> None:
        lo, hi = wilson_ci_95(3, 4)
        self.assertGreater(lo, 0.25)
        self.assertLess(hi, 0.96)
        mean_diff, d_lo, d_hi = paired_bootstrap_diff_ci_95(
            [False, False, True, False],
            [True, True, True, False],
        )
        self.assertAlmostEqual(mean_diff, 0.50, places=2)
        self.assertGreaterEqual(d_lo, 0.0)
        self.assertLessEqual(d_hi, 1.0)

    def test_kv_harness_parser_and_prompt_baking(self) -> None:
        raw = (
            "[MODE]: deliberate\n"
            "[INVARIANTS]: Left join preserves zero-order customers; wrap SUM in COALESCE.\n"
            "[TRACE_CALC]: Group by customer_id and order ascending.\n"
            "[PITFALL_GUARD]: Avoid WHERE on right table which converts LEFT JOIN to INNER JOIN.\n"
            "[ACTION]:\n```sql\nSELECT c.id, COALESCE(SUM(o.amt), 0) FROM c LEFT JOIN o ON c.id=o.cid GROUP BY 1;\n```"
        )
        cap = parse_kv_harness_output(raw)
        self.assertEqual(cap.mode, "deliberate")
        self.assertIn("COALESCE", cap.clean_action)
        self.assertIn("Invariants & Constraints:", cap.compiled_thought)
        baked = cap.to_prompt_baked_student_messages("Write query.", "System prompt")
        self.assertEqual(len(baked), 3)
        self.assertIn("<think>", baked[2]["content"])
        self.assertNotIn("[INVARIANTS]", baked[2]["content"])


if __name__ == "__main__":
    unittest.main()
