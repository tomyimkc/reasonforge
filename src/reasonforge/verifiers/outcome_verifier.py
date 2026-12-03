"""Dual-Mode All-Domain Task Outcome Verifier.

Handles both deterministic verifiable domains and open-ended non-binary domains:
1. `CODE` / `SHELL`: Isolated temporary sandbox execution (`pytest` or Python unittest
   script) with strict timeout.
2. `TOOL_MCP`: JSON / `<tool_call>` schema, tool-name, and argument constraint validator.
3. `SQL_DATA`: In-memory SQLite (`sqlite3` stdlib) execution equivalence against
   fixture DDL + reference SQL query!
4. `MATH_LOGIC`: Normalized symbolic/numeric/exact answer equivalence.
5. `OPEN_ENDED`: Dynamic Contrastive Binary Rubric Verifier (POW3R / RaR style) that
   compiles atomic `True/False` criteria from the Teacher reference + anti-gaming length/
   repetition checks so smaller models cannot "rubric hack".
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

from reasonforge.core.llm_client import ChatModelClient, strip_think_blocks
from reasonforge.core.schema import DomainType, OutcomeVerificationResult, RubricCriterion, TaskSpec


def _extract_fenced_content(text: str) -> str:
    _, body = strip_think_blocks(text)
    match = re.search(r"```(?:[A-Za-z0-9_+-]+)?\n(.*?)```", body, flags=re.DOTALL)
    return match.group(1).strip() if match else body.strip()


def _extract_balanced_boxed(body: str) -> str | None:
    idx = body.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(body) and depth > 0:
        if body[pos] == "{":
            depth += 1
        elif body[pos] == "}":
            depth -= 1
        pos += 1
    return body[start : pos - 1].strip() if depth == 0 else None


def _extract_final_boxed_or_answer(text: str) -> str:
    _, body = strip_think_blocks(text)
    boxed_val = _extract_balanced_boxed(body)
    if boxed_val is not None:
        return boxed_val
    ans_match = re.search(r"(?:final answer|answer)\s*[:=]\s*([^\n]+)", body, flags=re.IGNORECASE)
    if ans_match:
        cand = ans_match.group(1).strip().rstrip(".")
        inner_b = _extract_balanced_boxed(cand)
        return inner_b if inner_b is not None else cand
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


RUBRIC_COMPILER_PROMPT = """You are a Dynamic Binary Rubric Compiler (POW3R / RaR methodology).
Given a [TASK PROMPT] and a [REFERENCE SOLUTION], compile 5 to 8 atomic, objective, binary (`true`/`false`) checklist criteria that a valid response MUST satisfy.
Rules:
1. Each criterion must test a specific factual constraint, logical step, edge-case consideration, or structural requirement—NEVER vague subjective style.
2. Output ONLY a JSON array of objects: `[{"id": "c1", "description": "...", "weight": 1.0}, ...]`.
"""

RUBRIC_GRADER_PROMPT = """Evaluate [CANDIDATE RESPONSE] strictly against each binary criterion for [TASK PROMPT].
Output ONLY a valid JSON object mapping each criterion id to `true` or `false`, e.g. `{"c1": true, "c2": false}`."""


class DualModeOutcomeVerifier:
    """Verifies candidate actions across code, tools, SQL, math, and open-ended domains."""

    def __init__(
        self,
        rubric_judge_client: ChatModelClient | None = None,
        sandbox_timeout_sec: float = 10.0,
    ) -> None:
        self.judge_client = rubric_judge_client
        self.sandbox_timeout_sec = sandbox_timeout_sec
        self._rubric_cache: dict[str, list[RubricCriterion]] = {}

    def verify_action(
        self,
        task: TaskSpec,
        candidate_raw: str,
        *,
        teacher_reference: str | None = None,
    ) -> OutcomeVerificationResult:
        _, clean_candidate = strip_think_blocks(candidate_raw)

        if task.domain in (DomainType.CODE, DomainType.SHELL) and (task.test_code or task.test_command):
            return self._verify_code_sandbox(task, clean_candidate)

        if task.domain == DomainType.TOOL_MCP and task.expected_schema:
            return self._verify_tool_schema(task, clean_candidate)

        if task.domain == DomainType.SQL_DATA and task.test_code and (task.reference_solution or teacher_reference):
            ref_sql = task.reference_solution or teacher_reference or ""
            return self._verify_sql_equivalence(task.test_code, ref_sql, clean_candidate)

        if task.domain == DomainType.MATH_LOGIC and task.expected_answer is not None:
            return self._verify_math_answer(task.expected_answer, clean_candidate)

        # Open-ended or general fallback: Dynamic Contrastive Binary Rubric (POW3R / RaR)
        ref = teacher_reference or task.reference_solution
        return self._verify_dynamic_rubric(task, clean_candidate, ref)

    def _verify_code_sandbox(self, task: TaskSpec, candidate: str) -> OutcomeVerificationResult:
        code = _extract_fenced_content(candidate)
        with tempfile.TemporaryDirectory(prefix="rf_sandbox_") as tmpdir:
            for rel_path, content in task.context_files.items():
                full_p = os.path.join(tmpdir, rel_path)
                os.makedirs(os.path.dirname(full_p), exist_ok=True)
                with open(full_p, "w", encoding="utf-8") as f:
                    f.write(content)

            sol_path = os.path.join(tmpdir, "solution.py")
            with open(sol_path, "w", encoding="utf-8") as f:
                f.write(code + "\n")

            if task.test_code:
                test_runner = os.path.join(tmpdir, "run_check.py")
                with open(test_runner, "w", encoding="utf-8") as f:
                    f.write(f"from solution import *\n\n{task.test_code}\nprint('ALL_CHECKS_PASSED')\n")
                cmd = [sys.executable, test_runner]
            else:
                assert task.test_command is not None
                cmd = ["sh", "-c", task.test_command]

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=self.sandbox_timeout_sec,
                )
            except subprocess.TimeoutExpired:
                return OutcomeVerificationResult(
                    passed=False,
                    score=0.0,
                    verifier_mode="code_execution",
                    feedback=f"Execution timed out after {self.sandbox_timeout_sec}s.",
                )

            passed = proc.returncode == 0
            output = (proc.stdout + "\n" + proc.stderr).strip()
            return OutcomeVerificationResult(
                passed=passed,
                score=1.0 if passed else 0.0,
                verifier_mode="code_execution",
                feedback=output[:500] if output else ("Passed." if passed else "Non-zero exit code."),
            )

    def _verify_tool_schema(self, task: TaskSpec, candidate: str) -> OutcomeVerificationResult:
        spec = task.expected_schema or {}
        raw = _extract_fenced_content(candidate)
        tag_match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw, flags=re.DOTALL)
        json_str = tag_match.group(1) if tag_match else raw
        try:
            obj = json.loads(json_str)
        except json.JSONDecodeError as exc:
            return OutcomeVerificationResult(
                passed=False,
                score=0.0,
                verifier_mode="schema_check",
                feedback=f"Invalid JSON tool call: {exc}",
            )

        if not isinstance(obj, dict):
            return OutcomeVerificationResult(
                passed=False,
                score=0.0,
                verifier_mode="schema_check",
                feedback="Tool call root must be a JSON object.",
            )

        checks: dict[str, bool] = {}
        expected_name = spec.get("name")
        actual_name = obj.get("name") or obj.get("tool")
        if expected_name:
            checks["tool_name_match"] = actual_name == expected_name

        args = obj.get("arguments", obj.get("parameters", {}))
        checks["arguments_is_object"] = isinstance(args, dict)
        if isinstance(args, dict):
            for req_key in spec.get("required_arguments", []):
                checks[f"has_arg:{req_key}"] = req_key in args and args[req_key] not in (None, "")
            for k, expected_val in spec.get("exact_arguments", {}).items():
                checks[f"exact_arg:{k}"] = args.get(k) == expected_val
            allowed_keys = spec.get("allowed_arguments")
            if allowed_keys is not None:
                checks["no_hallucinated_args"] = set(args.keys()).issubset(set(allowed_keys))

        passed = all(checks.values()) if checks else True
        score = sum(1.0 for v in checks.values() if v) / max(len(checks), 1)
        failed_keys = [k for k, v in checks.items() if not v]
        return OutcomeVerificationResult(
            passed=passed,
            score=score,
            verifier_mode="schema_check",
            feedback="Valid tool call." if passed else f"Failed schema checks: {failed_keys}",
            rubric_breakdown=checks,
        )

    def _verify_sql_equivalence(
        self, setup_sql: str, reference_sql: str, candidate: str
    ) -> OutcomeVerificationResult:
        cand_sql = _extract_fenced_content(candidate)
        ref_clean = _extract_fenced_content(reference_sql)
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(setup_sql)
            ref_rows = conn.execute(ref_clean).fetchall()
            cand_rows = conn.execute(cand_sql).fetchall()
        except sqlite3.Error as exc:
            return OutcomeVerificationResult(
                passed=False,
                score=0.0,
                verifier_mode="sql_execution",
                feedback=f"SQLite execution error: {exc}",
            )
        finally:
            conn.close()

        passed = ref_rows == cand_rows
        return OutcomeVerificationResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            verifier_mode="sql_execution",
            feedback="Exact result-set match." if passed else f"Expected {ref_rows}, got {cand_rows}.",
        )

    def _verify_math_answer(self, expected: str, candidate: str) -> OutcomeVerificationResult:
        from fractions import Fraction

        extracted = _extract_final_boxed_or_answer(candidate)

        def _norm_latex(val: str) -> str:
            s = val.strip()
            s = re.sub(r"^\$+|\$+$", "", s).strip()
            s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
            s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\,", "").replace(" ", "")
            # Convert simple \frac{a}{b} -> a/b
            s = re.sub(r"\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", r"\1/\2", s)
            s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
            return re.sub(r"[\s,$%]", "", s.lower()).rstrip(".")

        ne = _norm_latex(extracted)
        nx = _norm_latex(expected)
        passed = ne == nx
        if not passed:
            try:
                passed = Fraction(ne) == Fraction(nx)
            except (ValueError, ZeroDivisionError):
                try:
                    passed = abs(float(ne) - float(nx)) <= 1e-5
                except ValueError:
                    passed = False
        return OutcomeVerificationResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            verifier_mode="exact_equivalence",
            feedback=f"Extracted `{extracted}` vs expected `{expected}`.",
        )

    def _verify_dynamic_rubric(
        self, task: TaskSpec, candidate: str, reference: str | None
    ) -> OutcomeVerificationResult:
        # Anti-gaming deterministic hygiene checks (always enforced to prevent rubric hacking!)
        words = candidate.split()
        unique_ratio = len(set(w.lower() for w in words)) / max(len(words), 1)
        anti_gaming_ok = len(words) >= 15 and unique_ratio >= 0.30

        explicit_criteria: list[dict[str, Any]] = task.metadata.get("rubric_criteria", [])
        breakdown: dict[str, bool] = {"anti_gaming_hygiene": anti_gaming_ok}

        if explicit_criteria:
            # Deterministic keyword/regex or judge-assisted check on explicit criteria
            for item in explicit_criteria:
                cid = str(item["id"])
                must_contain = item.get("must_contain_any", [])
                must_not_contain = item.get("must_not_contain", [])
                low_cand = candidate.lower()
                ok = True
                if must_contain:
                    ok = ok and any(tok.lower() in low_cand for tok in must_contain)
                if must_not_contain:
                    ok = ok and all(tok.lower() not in low_cand for tok in must_not_contain)
                breakdown[cid] = ok
        elif self.judge_client is not None and reference:
            criteria = self._get_or_compile_rubric(task, reference)
            crit_json = json.dumps([{"id": c.criterion_id, "description": c.description} for c in criteria])
            raw_grade = self.judge_client.generate(
                [
                    {"role": "system", "content": RUBRIC_GRADER_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"[TASK PROMPT]\n{task.prompt}\n\n"
                            f"[CRITERIA]\n{crit_json}\n\n"
                            f"[CANDIDATE RESPONSE]\n{candidate}"
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=512,
                n=1,
            )
            parsed = self._safe_json_dict(raw_grade[0] if raw_grade else "{}")
            for c in criteria:
                breakdown[c.criterion_id] = bool(parsed.get(c.criterion_id, False))
        elif reference:
            # Offline lexical concept-coverage fallback when no LLM judge is attached
            from reasonforge.forensics.analyzer import extract_technical_identifiers

            ref_concepts = extract_technical_identifiers(reference)[:8]
            cand_set = {x.lower() for x in extract_technical_identifiers(candidate)}
            for idx, concept in enumerate(ref_concepts):
                breakdown[f"concept_{idx + 1}:{concept}"] = concept.lower() in cand_set

        if not anti_gaming_ok:
            return OutcomeVerificationResult(
                passed=False,
                score=0.0,
                verifier_mode="dynamic_rubric",
                feedback="Failed anti-gaming hygiene check (too short or repetitive keyword stuffing).",
                rubric_breakdown=breakdown,
            )

        score = sum(1.0 for v in breakdown.values() if v) / max(len(breakdown), 1)
        passed = score >= 0.85
        failed = [k for k, v in breakdown.items() if not v]
        return OutcomeVerificationResult(
            passed=passed,
            score=score,
            verifier_mode="dynamic_rubric",
            feedback="Passed rubric criteria." if passed else f"Missed criteria: {failed}",
            rubric_breakdown=breakdown,
        )

    def _get_or_compile_rubric(self, task: TaskSpec, reference: str) -> list[RubricCriterion]:
        if task.task_id in self._rubric_cache:
            return self._rubric_cache[task.task_id]
        assert self.judge_client is not None
        resp = self.judge_client.generate(
            [
                {"role": "system", "content": RUBRIC_COMPILER_PROMPT},
                {
                    "role": "user",
                    "content": f"[TASK PROMPT]\n{task.prompt}\n\n[REFERENCE SOLUTION]\n{reference}",
                },
            ],
            temperature=0.0,
            max_tokens=768,
            n=1,
        )
        raw = _extract_fenced_content(resp[0] if resp else "[]")
        try:
            items = json.loads(raw)
        except json.JSONDecodeError:
            items = []
        compiled = [
            RubricCriterion(
                criterion_id=str(it.get("id", f"c{idx + 1}")),
                description=str(it.get("description", "")),
                weight=float(it.get("weight", 1.0)),
            )
            for idx, it in enumerate(items)
            if isinstance(it, dict) and it.get("description")
        ]
        if not compiled:
            compiled = [RubricCriterion(criterion_id="c1", description="Satisfies all task constraints accurately.")]
        self._rubric_cache[task.task_id] = compiled
        return compiled

    @staticmethod
    def _safe_json_dict(raw: str) -> dict[str, Any]:
        cleaned = _extract_fenced_content(raw)
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return {}
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}
