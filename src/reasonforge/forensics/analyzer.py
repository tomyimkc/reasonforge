"""Deterministic multi-domain behavioral forensics and Student-vs-Teacher move differ.

Extracts structural footprints from observable moves across:
- Code edits & Python AST changes (`ast` + unified diff)
- Structured MCP / JSON tool calls
- Shell & investigation commands
- SQL & data queries
- Math / open-ended research & planning outputs

Crucially computes:
1. `novel_identifiers_in_action`: symbols/paths in `action` absent from `state` (used by Gate 1
   to block hindsight leakage / oracle smuggling).
2. `abstracted_intent_hint`: surface-stripped intent summary safe to pass into Stage 2B abduction.
3. `contrastive_deltas`: exact structural differences between a Student's failed move `a_S` and
   a Teacher's winning move `a_T` on the same state `s_t`.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
from typing import Any

from reasonforge.core.schema import ActionType, BehavioralForensics, DomainType

PYTHON_BUILTINS_AND_KEYWORDS = frozenset(
    dir(__builtins__) if isinstance(__builtins__, dict) else dir(__builtins__)
) | frozenset(
    {
        "self",
        "cls",
        "return",
        "def",
        "class",
        "if",
        "elif",
        "else",
        "for",
        "while",
        "try",
        "except",
        "finally",
        "with",
        "import",
        "from",
        "as",
        "pass",
        "break",
        "continue",
        "yield",
        "async",
        "await",
        "lambda",
        "not",
        "and",
        "or",
        "in",
        "is",
        "None",
        "True",
        "False",
        "Optional",
        "Any",
        "List",
        "Dict",
        "Tuple",
        "Set",
    }
)

COMMON_ENGLISH_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "will",
        "into",
        "your",
        "when",
        "where",
        "what",
        "which",
        "should",
        "would",
        "could",
        "using",
        "used",
        "make",
        "made",
        "each",
        "only",
        "also",
        "than",
        "then",
        "else",
        "true",
        "false",
        "null",
        "none",
        "select",
        "where",
        "group",
        "order",
        "join",
        "left",
        "inner",
        "having",
        "count",
        "coalesce",
    }
)


SQL_AND_GENERIC_CAPS = frozenset(
    {
        "SELECT", "FROM", "WHERE", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER",
        "GROUP", "ORDER", "HAVING", "LIMIT", "OFFSET", "UNION", "VALUES",
        "CREATE", "TABLE", "INSERT", "INTO", "PRIMARY", "KEY", "INT", "INTEGER",
        "TEXT", "REAL", "FLOAT", "NULL", "NOT", "AND", "OR", "CASE", "WHEN",
        "THEN", "ELSE", "END", "COALESCE", "SUM", "COUNT", "AVG", "MIN", "MAX",
        "ASC", "DESC", "DISTINCT", "OVER", "PARTITION", "TRUE", "FALSE",
        "HTTP", "HTTPS", "JSON", "API", "SQL", "CPU", "GPU", "RAM", "TTL", "LRU",
    }
)


def extract_technical_identifiers(text: str) -> list[str]:
    """Extract genuine technical identifiers (paths, snake_case, camelCase, constants) from text.

    Avoids misclassifying ordinary lowercase English prose words as code symbols during
    Gate-1 anti-hindsight provenance auditing.
    """
    paths = re.findall(r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+", text)
    code_syms = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", text)
    filtered_syms: list[str] = []
    for sym in code_syms:
        if sym in PYTHON_BUILTINS_AND_KEYWORDS or sym.lower() in COMMON_ENGLISH_STOPWORDS:
            continue
        if sym in SQL_AND_GENERIC_CAPS:
            continue
        is_snake = "_" in sym and any(c.isalpha() for c in sym)
        is_camel = any(c.isupper() for c in sym[1:]) and any(c.islower() for c in sym)
        is_const = sym.isupper() and len(sym) >= 4
        if is_snake or is_camel or is_const:
            filtered_syms.append(sym)
    seen: set[str] = set()
    ordered: list[str] = []
    for item in [*paths, *filtered_syms]:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _extract_code_block(text: str) -> str:
    match = re.search(r"```(?:[A-Za-z0-9_+-]+)?\n(.*?)```", text, flags=re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def _analyze_python_ast_features(code: str) -> dict[str, Any]:
    features: dict[str, Any] = {
        "valid_ast": False,
        "functions": [],
        "classes": [],
        "has_guard_clause": False,
        "has_none_check": False,
        "has_boundary_cmp": False,
        "has_try_except": False,
        "loop_depth": 0,
        "uses_comprehension_or_map": False,
        "imports": [],
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return features

    features["valid_ast"] = True

    def _walk_loop_depth(node: ast.AST, current: int = 0) -> int:
        best = current
        for child in ast.iter_child_nodes(node):
            nxt = current + 1 if isinstance(child, (ast.For, ast.While, ast.AsyncFor)) else current
            best = max(best, _walk_loop_depth(child, nxt))
        return best

    features["loop_depth"] = _walk_loop_depth(tree)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            features["functions"].append(node.name)
            if node.body and isinstance(node.body[0], ast.If):
                features["has_guard_clause"] = True
        elif isinstance(node, ast.ClassDef):
            features["classes"].append(node.name)
        elif isinstance(node, ast.Try):
            features["has_try_except"] = True
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            features["uses_comprehension_or_map"] = True
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module:
                features["imports"].append(node.module)
            else:
                for alias in node.names:
                    features["imports"].append(alias.name)
        elif isinstance(node, ast.Compare):
            for op in node.ops:
                if isinstance(op, (ast.Is, ast.IsNot)):
                    features["has_none_check"] = True
                if isinstance(op, (ast.LtE, ast.GtE, ast.Eq)):
                    features["has_boundary_cmp"] = True
    return features


def _try_parse_tool_call(payload: str) -> dict[str, Any] | None:
    raw = payload.strip()
    tag_match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw, flags=re.DOTALL)
    candidate = tag_match.group(1) if tag_match else raw
    if not candidate.startswith("{"):
        return None
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict) and ("name" in obj or "tool" in obj or "function" in obj):
            return obj
    except json.JSONDecodeError:
        return None
    return None


class MultiDomainForensicsAnalyzer:
    """Extracts behavioral intent signals and Student-vs-Teacher contrastive deltas across domains."""

    def analyze(
        self,
        *,
        domain: DomainType,
        action_type: ActionType,
        state_text: str,
        target_action: str,
        student_failed_action: str | None = None,
        prior_observation: str | None = None,
    ) -> BehavioralForensics:
        state_ids = set(extract_technical_identifiers(state_text))
        if prior_observation:
            state_ids.update(extract_technical_identifiers(prior_observation))

        action_ids = extract_technical_identifiers(target_action)
        novel_ids = [sym for sym in action_ids if sym not in state_ids]

        # Classify move category
        if prior_observation and any(
            err in prior_observation.lower() for err in ("error", "traceback", "failed", "exception", "invalid")
        ):
            move_category = "corrective_recovery"
        elif action_type in (ActionType.QUERY_SEARCH, ActionType.SHELL_CMD) and any(
            cmd in target_action for cmd in ("grep", "rg", "find", "cat", "SELECT", "ls", "pytest")
        ):
            move_category = "epistemic_exploration"
        elif domain in (DomainType.CODE, DomainType.SQL_DATA) or action_type == ActionType.CODE_EDIT:
            move_category = "constructive_edit"
        elif action_type == ActionType.TOOL_CALL or domain == DomainType.TOOL_MCP:
            move_category = "structured_tool_invocation"
        else:
            move_category = "structured_synthesis"

        signals: list[str] = []
        deltas: list[str] = []
        abstract_parts: list[str] = [f"Move category: {move_category} ({domain.value})."]

        # 1. Code / Python AST analysis
        if domain == DomainType.CODE or action_type == ActionType.CODE_EDIT:
            t_code = _extract_code_block(target_action)
            t_ast = _analyze_python_ast_features(t_code)
            if t_ast["has_guard_clause"] or t_ast["has_none_check"]:
                signals.append("Includes defensive guard clause / null-or-identity check.")
                abstract_parts.append("Enforces early defensive boundary/null invariant before main logic.")
            if t_ast["has_boundary_cmp"]:
                signals.append("Uses inclusive boundary comparison (<= / >= / ==).")
                abstract_parts.append("Handles exact boundary / off-by-one condition carefully.")
            if t_ast["has_try_except"]:
                signals.append("Wraps failure-prone operation in structured exception handling.")
                abstract_parts.append("Isolates runtime error path explicitly.")
            if t_ast["loop_depth"] <= 1 and t_ast["uses_comprehension_or_map"]:
                signals.append("Uses single-pass comprehension/mapping rather than deep nested loops.")

            if student_failed_action:
                s_code = _extract_code_block(student_failed_action)
                s_ast = _analyze_python_ast_features(s_code)
                if t_ast["valid_ast"] and not s_ast["valid_ast"]:
                    deltas.append("Student produced syntactically invalid Python; Teacher produced valid AST.")
                if (t_ast["has_guard_clause"] or t_ast["has_none_check"]) and not (
                    s_ast["has_guard_clause"] or s_ast["has_none_check"]
                ):
                    deltas.append("Teacher added defensive edge-case / None guard missing in Student attempt.")
                if t_ast["has_boundary_cmp"] and not s_ast["has_boundary_cmp"]:
                    deltas.append("Teacher corrected boundary condition comparison missed by Student.")
                if s_ast["loop_depth"] > t_ast["loop_depth"] and t_ast["loop_depth"] > 0:
                    deltas.append(
                        f"Teacher reduced loop nesting depth from {s_ast['loop_depth']} to {t_ast['loop_depth']}."
                    )
                if t_ast["has_try_except"] and not s_ast["has_try_except"]:
                    deltas.append("Teacher added explicit exception handling omitted by Student.")

        # 2. Tool / MCP JSON call analysis
        t_tool = _try_parse_tool_call(target_action)
        if t_tool is not None:
            t_name = t_tool.get("name") or t_tool.get("tool") or str(t_tool.get("function", {}).get("name"))
            t_args = t_tool.get("arguments") or t_tool.get("parameters") or {}
            if isinstance(t_args, str):
                try:
                    t_args = json.loads(t_args)
                except json.JSONDecodeError:
                    t_args = {}
            arg_keys = sorted(t_args.keys()) if isinstance(t_args, dict) else []
            signals.append(f"Invokes structured tool with {len(arg_keys)} schema keys.")
            abstract_parts.append(
                f"Selects appropriate tool schema and populates {len(arg_keys)} constraint fields."
            )
            if student_failed_action:
                s_tool = _try_parse_tool_call(student_failed_action)
                if s_tool is None:
                    deltas.append("Student failed to emit valid JSON tool-call structure; Teacher emitted valid JSON.")
                else:
                    s_name = s_tool.get("name") or s_tool.get("tool")
                    s_args = s_tool.get("arguments") or s_tool.get("parameters") or {}
                    if s_name != t_name:
                        deltas.append(f"Student selected tool '{s_name}' whereas Teacher selected '{t_name}'.")
                    if isinstance(s_args, dict) and isinstance(t_args, dict):
                        missing_keys = sorted(set(t_args.keys()) - set(s_args.keys()))
                        extra_keys = sorted(set(s_args.keys()) - set(t_args.keys()))
                        if missing_keys:
                            deltas.append(f"Teacher supplied required argument keys omitted by Student: {missing_keys}.")
                        if extra_keys:
                            deltas.append(f"Student hallucinated extraneous argument keys: {extra_keys}.")

        # 3. SQL / Data analysis
        if domain == DomainType.SQL_DATA or re.search(r"\bSELECT\b", target_action, re.IGNORECASE):
            upper_t = target_action.upper()
            if "LEFT JOIN" in upper_t:
                signals.append("Uses LEFT JOIN to preserve unmatched parent rows.")
                abstract_parts.append("Preserves zero-match records during relational join.")
            if "COALESCE" in upper_t or "IS NOT NULL" in upper_t or "IS NULL" in upper_t:
                signals.append("Explicitly handles NULL semantics in SQL projection/filter.")
                abstract_parts.append("Accounts for NULL aggregation/filtering edge cases.")
            if "PARTITION BY" in upper_t:
                signals.append("Uses window function (`OVER (PARTITION BY ...)`).")
            if student_failed_action:
                upper_s = student_failed_action.upper()
                if "LEFT JOIN" in upper_t and "INNER JOIN" in upper_s or ("JOIN" in upper_s and "LEFT JOIN" not in upper_s and "LEFT JOIN" in upper_t):
                    deltas.append("Teacher used LEFT JOIN to retain empty groups; Student dropped rows via INNER JOIN.")
                if ("COALESCE" in upper_t or "NULL" in upper_t) and "NULL" not in upper_s and "COALESCE" not in upper_s:
                    deltas.append("Teacher handled NULL values explicitly; Student ignored NULL behavior.")

        # 4. Math / Logic / Open-Ended Synthesis analysis
        if domain in (DomainType.MATH_LOGIC, DomainType.OPEN_ENDED) and t_tool is None:
            t_sections = len(re.findall(r"(?:^|\n)(?:\d+\.|[-*]|#{1,4}\s)", target_action))
            if t_sections >= 2:
                signals.append(f"Decomposes response into {t_sections} structured sub-points/steps.")
                abstract_parts.append("Decomposes multi-constraint problem into explicit sub-components.")
            if any(w in target_action.lower() for w in ("however", "trade-off", "constraint", "assuming", "edge case")):
                signals.append("Explicitly states assumptions, constraints, or trade-off boundaries.")
                abstract_parts.append("Evaluates competing constraints and boundary assumptions.")
            if student_failed_action:
                s_len = max(len(student_failed_action.split()), 1)
                t_len = max(len(target_action.split()), 1)
                s_concepts = set(extract_technical_identifiers(student_failed_action))
                t_concepts = set(action_ids) & state_ids  # Only concepts grounded in prompt/state!
                missed_grounded = sorted(t_concepts - s_concepts)[:6]
                if missed_grounded:
                    deltas.append(
                        f"Teacher addressed prompt-grounded concepts overlooked by Student: {missed_grounded}."
                    )
                if abs(t_len - s_len) / max(t_len, s_len) > 0.35:
                    deltas.append(
                        f"Structural depth shift: Student wrote {s_len} words vs Teacher {t_len} words."
                    )

        unified = ""
        if student_failed_action:
            diff_lines = list(
                difflib.unified_diff(
                    student_failed_action.splitlines(),
                    target_action.splitlines(),
                    fromfile="student_failed_move",
                    tofile="teacher_winning_move",
                    lineterm="",
                )
            )
            unified = "\n".join(diff_lines[:60])
            if not deltas and unified:
                deltas.append("Teacher modified surface logic/values relative to Student move (see unified diff).")

        return BehavioralForensics(
            move_category=move_category,
            abstracted_intent_hint=" ".join(abstract_parts),
            extracted_identifiers=action_ids,
            novel_identifiers_in_action=novel_ids,
            structural_signals=signals,
            contrastive_deltas=deltas,
            unified_diff=unified,
        )
