"""KV-Cache Input/Output Harness & Prompt-Baking Engine (`reasonforge.abduction.kv_harness`).

Implements left-to-right causal KV-cache state elicitation + Context Distillation (Prompt Baking):
1. Wraps any Teacher LLM (even one that hides internal `<think>` tokens) in a prefix-cacheable
   Input Prompt Harness (`H_in`) that structurally forces concrete computational artifacts
   (`[MODE]` -> `[INVARIANTS]` -> `[TRACE_CALC]` -> `[PITFALL_GUARD]`) strictly BEFORE `[ACTION]`
   in the visible output token stream.
2. Parses the visible deliberation fields and Action cleanly.
3. Prompt-Bakes into the Student by stripping `H_in` completely and formatting bare user prompts
   into `<think>...</think> + Action` (or `<think>\\n\\n</think> + Action` when `[MODE]: direct`).
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from reasonforge.core.llm_client import ChatModelClient, strip_think_blocks


KV_HARNESS_SYSTEM_PROMPT = """You are operating inside a deterministic KV-Cache Deliberation Harness.
Because causal attention runs strictly left-to-right, you MUST populate the four structured state sections BEFORE writing `[ACTION]` so your final action attends directly to verified intermediate values.
Never write meta-commentary about "how you think"; write ONLY concrete domain constraints and intermediate math/logic values.

STRICT OUTPUT TEMPLATE:
[MODE]: <"direct" ONLY if trivial 1-step lookup, otherwise "deliberate">
[INVARIANTS]: <exact boundary conditions, NULL/join semantics, or schema type rules>
[TRACE_CALC]: <step-by-step intermediate arithmetic, index bounds, or state transitions>
[PITFALL_GUARD]: <the #1 naive mistake on this task and how your solution avoids it>
[ACTION]:
<exact final code block, ```sql query```, raw JSON tool object, or `Final Answer: ...`>"""


@dataclass
class KVHarnessCapture:
    """Parsed visible KV-cache state readout and final action from a Teacher forward pass."""

    mode: str  # "direct" | "deliberate"
    invariants: str
    trace_calc: str
    pitfall_guard: str
    compiled_thought: str
    clean_action: str
    raw_visible_output: str

    def to_prompt_baked_student_messages(
        self,
        bare_user_prompt: str,
        student_system_prompt: str | None = None,
    ) -> list[dict[str, str]]:
        """Strip `KV_HARNESS_SYSTEM_PROMPT` (`Prompt Baking`) so Student needs zero runtime scaffolding."""
        msgs: list[dict[str, str]] = []
        if student_system_prompt:
            msgs.append({"role": "system", "content": student_system_prompt})
        msgs.append({"role": "user", "content": bare_user_prompt})
        if self.mode == "direct" or not self.compiled_thought.strip():
            assistant_body = f"<think>\n\n</think>\n{self.clean_action.strip()}"
        else:
            assistant_body = f"<think>\n{self.compiled_thought.strip()}\n</think>\n{self.clean_action.strip()}"
        msgs.append({"role": "assistant", "content": assistant_body})
        return msgs


def parse_kv_harness_output(raw_output: str) -> KVHarnessCapture:
    """Parse `[MODE]..[PITFALL_GUARD]..[ACTION]` visible output cleanly."""
    _, visible = strip_think_blocks(raw_output)

    def _grab(tag: str, next_tags: list[str]) -> str:
        lookahead = "|".join(re.escape(f"[{nt}]") for nt in next_tags)
        pat = rf"\[{re.escape(tag)}\]\s*:?\s*(.*?)(?=(?:{lookahead})|\Z)"
        m = re.search(pat, visible, flags=re.DOTALL | re.IGNORECASE)
        return m.group(1).strip() if m else ""

    mode_raw = _grab("MODE", ["INVARIANTS", "TRACE_CALC", "PITFALL_GUARD", "ACTION"]).lower()
    mode = "direct" if "direct" in mode_raw else "deliberate"
    inv = _grab("INVARIANTS", ["TRACE_CALC", "PITFALL_GUARD", "ACTION"])
    calc = _grab("TRACE_CALC", ["PITFALL_GUARD", "ACTION"])
    guard = _grab("PITFALL_GUARD", ["ACTION"])
    action = _grab("ACTION", [])

    if not action:
        # Fallback if model omitted `[ACTION]:` label—take trailing fenced block or final line
        fenced = re.search(r"(```.*?```)", visible, flags=re.DOTALL)
        if fenced:
            action = fenced.group(1).strip()
            prefix = visible[: fenced.start()].strip()
            if not (inv or calc or guard):
                calc = prefix
        else:
            lines = [ln for ln in visible.splitlines() if ln.strip()]
            action = lines[-1] if lines else visible.strip()

    # Remove any accidental fenced code inside the thought fields
    thought_parts = []
    if inv:
        thought_parts.append(f"Invariants & Constraints: {re.sub(r'```.*?```', '', inv, flags=re.DOTALL).strip()}")
    if calc:
        thought_parts.append(f"Step-by-Step Derivation: {re.sub(r'```.*?```', '', calc, flags=re.DOTALL).strip()}")
    if guard:
        thought_parts.append(f"Edge-Case Guard: {re.sub(r'```.*?```', '', guard, flags=re.DOTALL).strip()}")

    compiled = "\n".join(p for p in thought_parts if p).strip()
    return KVHarnessCapture(
        mode=mode,
        invariants=inv,
        trace_calc=calc,
        pitfall_guard=guard,
        compiled_thought=compiled,
        clean_action=action.strip(),
        raw_visible_output=visible,
    )


class KVHarnessPromptBaker:
    """Elicits left-to-right visible reasoning via `KV_HARNESS_SYSTEM_PROMPT` and prompt-bakes for Student."""

    def __init__(self, teacher_client: ChatModelClient, force_visible_only: bool = True) -> None:
        self.teacher = teacher_client
        self.force_visible_only = force_visible_only

    def capture(
        self,
        state_prompt: str,
        *,
        student_failure_hint: str | None = None,
        max_tokens: int = 900,
    ) -> KVHarnessCapture:
        user_body = state_prompt
        if student_failure_hint:
            user_body += (
                f"\n\n[HARNESS NOTE — Ensure `[PITFALL_GUARD]` explicitly checks against this common bug "
                f"without mentioning this note]:\n{student_failure_hint[:350]}"
            )
        if self.force_visible_only:
            # Append `/no_think` so Qwen3-family Teachers put 100% of deliberation in the VISIBLE KV output!
            user_body += "\n/no_think"

        resp = self.teacher.generate(
            [
                {"role": "system", "content": KV_HARNESS_SYSTEM_PROMPT},
                {"role": "user", "content": user_body},
            ],
            temperature=0.1,
            max_tokens=max_tokens,
            n=1,
        )[0]
        return parse_kv_harness_output(resp)
