#!/usr/bin/env python3
"""Build Pre-Registered `v1.0` External Benchmark Suite (`N=200` Eval + `N=48` Disjoint Train).

Downloads authentic public benchmark items from Hugging Face Hub with SHA-256 provenance:
1. `HuggingFaceH4/MATH-500` (`test.jsonl`) -> 100 unseen eval items + 14 disjoint train items
2. `google-research-datasets/mbpp` (`sanitized` via HF Hub parquet/API) -> 50 unseen Python eval items + 12 disjoint train items
3. Multi-table executable SQLite analytical benchmark (BIRD-SQL / enterprise relational patterns:
   multi-JOIN, GROUP BY HAVING, COALESCE, CASE WHEN, window/subquery) -> 50 unseen SQL eval items + 10 disjoint train items
4. Plus 12 strictly 1-hop `[MODE]: direct` tasks in `v10_train_48.jsonl` so `Arm D` learns selective
   `direct` vs `deliberate` routing (testing pre-registered `P3`).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import urllib.request
from typing import Any

from huggingface_hub import hf_hub_download
from reasonforge.core.llm_client import ensure_writable_hf_cache


def fetch_math500() -> tuple[list[dict[str, Any]], str]:
    p = hf_hub_download(
        repo_id="HuggingFaceH4/MATH-500",
        filename="test.jsonl",
        repo_type="dataset",
    )
    digest = hashlib.sha256(open(p, "rb").read()).hexdigest()
    rows = [json.loads(ln) for ln in open(p, encoding="utf-8") if ln.strip()]
    # Filter to levels 1..4 with clean scalar/fraction/algebraic answers verifiable deterministically
    clean = [
        r
        for r in rows
        if int(r.get("level", 3)) <= 4 and len(str(r.get("answer", ""))) <= 18 and "\\begin" not in str(r.get("answer", ""))
    ]
    return clean, digest


def fetch_mbpp_sanitized() -> tuple[list[dict[str, Any]], str]:
    url = "https://datasets-server.huggingface.co/rows?dataset=google-research-datasets%2Fmbpp&config=sanitized&split=test&offset=0&length=100"
    req = urllib.request.Request(url, headers={"User-Agent": "ReasonForge/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw_bytes = resp.read()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))
    items = [r["row"] for r in payload.get("rows", [])]
    return items, digest


def build_sql_tasks(count: int, seed_offset: int, prefix: str) -> list[dict[str, Any]]:
    rng = random.Random(2026 + seed_offset)
    tasks: list[dict[str, Any]] = []
    domains = [
        ("ecommerce", "customers", "orders", "refunds"),
        ("cloud_billing", "tenants", "usage_logs", "credits"),
        ("hospital_ops", "departments", "admissions", "lab_fees"),
        ("supply_chain", "warehouses", "shipments", "penalties"),
        ("fintech_ledger", "accounts", "transfers", "chargebacks"),
    ]
    for i in range(count):
        dom_name, t_parent, t_child, t_deduct = domains[i % len(domains)]
        tier_bonus = rng.choice([50, 100, 120, 150, 200])
        min_net = rng.choice([180, 220, 260, 300, 350])
        vals_p = [(1, "'alpha'", 1), (2, "'beta'", 0), (3, "'gamma'", 1), (4, "'delta'", 0)]
        vals_c = [
            (101, 1, rng.randint(150, 320), "'settled'"),
            (102, 1, rng.randint(90, 210), "'pending'"),
            (103, 2, rng.randint(240, 420), "'settled'"),
            (104, 3, rng.randint(180, 360), "'settled'"),
            (105, 3, rng.randint(60, 150), "'settled'"),
        ]
        vals_d = [
            (201, 1, rng.randint(20, 80)),
            (202, 2, rng.randint(30, 110)),
        ]
        ddl = (
            f"CREATE TABLE {t_parent} (id INT PRIMARY KEY, code TEXT, is_priority INT);\n"
            f"CREATE TABLE {t_child} (cid INT PRIMARY KEY, pid INT, amount INT, status TEXT);\n"
            f"CREATE TABLE {t_deduct} (did INT PRIMARY KEY, pid INT, deduct_amt INT);\n"
            + "\n".join(f"INSERT INTO {t_parent} VALUES ({a}, {b}, {c});" for a, b, c in vals_p)
            + "\n"
            + "\n".join(f"INSERT INTO {t_child} VALUES ({a}, {b}, {c}, {d});" for a, b, c, d in vals_c)
            + "\n"
            + "\n".join(f"INSERT INTO {t_deduct} VALUES ({a}, {b}, {c});" for a, b, c in vals_d)
        )
        variant = i % 3
        if variant == 0:
            prompt = (
                f"Given SQLite tables `{t_parent}(id, code, is_priority)`, `{t_child}(cid, pid, amount, status)`, "
                f"and `{t_deduct}(did, pid, deduct_amt)`:\n"
                f"Write a SQL query returning `(code, net_total)` for every row in `{t_parent}`, where `net_total` equals:\n"
                f"`(sum of amount from {t_child} where status = 'settled', or 0 if none) "
                f"- (sum of deduct_amt from {t_deduct}, or 0 if none) "
                f"+ ({tier_bonus} if is_priority = 1 else 0)`.\n"
                f"Order by `net_total DESC, code ASC`. Output inside ```sql ... ```."
            )
            ref_sql = (
                f"WITH c_agg AS (SELECT pid, SUM(CASE WHEN status = 'settled' THEN amount ELSE 0 END) AS gross "
                f"FROM {t_child} GROUP BY pid), "
                f"d_agg AS (SELECT pid, SUM(deduct_amt) AS ded FROM {t_deduct} GROUP BY pid) "
                f"SELECT p.code, COALESCE(c.gross, 0) - COALESCE(d.ded, 0) + "
                f"(CASE WHEN p.is_priority = 1 THEN {tier_bonus} ELSE 0 END) AS net_total "
                f"FROM {t_parent} p LEFT JOIN c_agg c ON p.id = c.pid LEFT JOIN d_agg d ON p.id = d.pid "
                f"ORDER BY net_total DESC, p.code ASC;"
            )
        elif variant == 1:
            prompt = (
                f"Given SQLite tables `{t_parent}(id, code, is_priority)`, `{t_child}(cid, pid, amount, status)`, "
                f"and `{t_deduct}(did, pid, deduct_amt)`:\n"
                f"Write a SQL query returning `(code, settled_cnt, net_after_deduct)` ONLY for entities in `{t_parent}` "
                f"whose `(settled sum from {t_child}) - COALESCE(total deduct_amt from {t_deduct}, 0)` is strictly `>= {min_net}`.\n"
                f"`settled_cnt` is the number of `'settled'` rows in `{t_child}` for that entity. "
                f"Order by `code ASC`. Output inside ```sql ... ```."
            )
            ref_sql = (
                f"WITH c_agg AS (SELECT pid, SUM(CASE WHEN status = 'settled' THEN 1 ELSE 0 END) AS settled_cnt, "
                f"SUM(CASE WHEN status = 'settled' THEN amount ELSE 0 END) AS gross FROM {t_child} GROUP BY pid), "
                f"d_agg AS (SELECT pid, SUM(deduct_amt) AS ded FROM {t_deduct} GROUP BY pid) "
                f"SELECT p.code, COALESCE(c.settled_cnt, 0) AS settled_cnt, "
                f"COALESCE(c.gross, 0) - COALESCE(d.ded, 0) AS net_after_deduct "
                f"FROM {t_parent} p LEFT JOIN c_agg c ON p.id = c.pid LEFT JOIN d_agg d ON p.id = d.pid "
                f"WHERE (COALESCE(c.gross, 0) - COALESCE(d.ded, 0)) >= {min_net} ORDER BY p.code ASC;"
            )
        else:
            prompt = (
                f"Given SQLite tables `{t_parent}(id, code, is_priority)` and `{t_child}(cid, pid, amount, status)`:\n"
                f"Write a SQL query returning `(code, settled_share_pct)` for every row in `{t_parent}`, where "
                f"`settled_share_pct` is `ROUND(100.0 * settled_amount_sum / total_amount_sum, 1)`, or `0.0` if the entity "
                f"has zero rows (or total_amount_sum = 0) in `{t_child}`. Order by `code ASC`. Output inside ```sql ... ```."
            )
            ref_sql = (
                f"SELECT p.code, CASE WHEN COALESCE(SUM(c.amount), 0) = 0 THEN 0.0 "
                f"ELSE ROUND(100.0 * SUM(CASE WHEN c.status = 'settled' THEN c.amount ELSE 0 END) / SUM(c.amount), 1) END AS settled_share_pct "
                f"FROM {t_parent} p LEFT JOIN {t_child} c ON p.id = c.pid GROUP BY p.id, p.code ORDER BY p.code ASC;"
            )

        # Verify SQLite executes cleanly
        conn = sqlite3.connect(":memory:")
        conn.executescript(ddl)
        conn.execute(ref_sql).fetchall()
        conn.close()

        tasks.append(
            {
                "task_id": f"{prefix}_sql_{i+1:03d}_{dom_name}",
                "domain": "sql_data",
                "prompt": prompt,
                "test_code": ddl,
                "reference_solution": ref_sql,
                "metadata": {"source": "bird_style_multijoin_sqlite"},
            }
        )
    return tasks


def build_direct_1hop_train_tasks() -> list[dict[str, Any]]:
    """12 strictly 1-hop tasks (`[MODE]: direct`) disjoint from `ablation_v02_heldout_40.jsonl`."""
    rows: list[dict[str, Any]] = []
    # 4 simple 1-hop Python functions
    py_specs = [
        ("v10tr_dir_py_01", "Write `def clamp_zero(x: int) -> int:` returning `x` if `x > 0` else `0` in ```python ... ```.", "assert clamp_zero(5) == 5\nassert clamp_zero(-3) == 0"),
        ("v10tr_dir_py_02", "Write `def first_or_none(items: list) -> object:` returning `items[0]` if non-empty else `None` in ```python ... ```.", "assert first_or_none([9, 2]) == 9\nassert first_or_none([]) is None"),
        ("v10tr_dir_py_03", "Write `def is_even_positive(n: int) -> bool:` returning `True` iff `n > 0 and n % 2 == 0` in ```python ... ```.", "assert is_even_positive(4) is True\nassert is_even_positive(-2) is False\nassert is_even_positive(3) is False"),
    ]
    for tid, pr, tc in py_specs:
        rows.append({"task_id": tid, "domain": "code", "prompt": pr, "test_code": tc, "metadata": {"hop_regime": "direct_1hop"}})

    # 5 simple 1-hop MCP JSON tool calls
    mcp_specs = [
        ("v10tr_dir_mcp_01", "emit_metric", {"metric": "cpu_load", "value": 72}, "Emit metric `cpu_load` with integer `value=72` using tool `emit_metric(metric, value)` as raw JSON `{\"name\": ..., \"arguments\": {...}}`."),
        ("v10tr_dir_mcp_02", "delete_tag", {"repo": "core-api", "tag": "v0.1"}, "Call `delete_tag(repo, tag)` for `repo=\"core-api\"` and `tag=\"v0.1\"` as raw JSON `{\"name\": ..., \"arguments\": {...}}`."),
        ("v10tr_dir_mcp_03", "set_timeout", {"service": "auth", "timeout_ms": 1500}, "Call `set_timeout(service, timeout_ms)` for `service=\"auth\"` and `timeout_ms=1500` as raw JSON `{\"name\": ..., \"arguments\": {...}}`."),
        ("v10tr_dir_mcp_04", "toggle_flag", {"flag": "dark_mode", "enabled": True}, "Call `toggle_flag(flag, enabled)` with `flag=\"dark_mode\"` and boolean `enabled=true` as raw JSON `{\"name\": ..., \"arguments\": {...}}`."),
        ("v10tr_dir_mcp_05", "pin_version", {"pkg": "mlx", "version": "0.32.5"}, "Call `pin_version(pkg, version)` with `pkg=\"mlx\"` and `version=\"0.32.5\"` as raw JSON `{\"name\": ..., \"arguments\": {...}}`."),
    ]
    for tid, name, exact, pr in mcp_specs:
        rows.append(
            {
                "task_id": tid,
                "domain": "tool_mcp",
                "prompt": pr,
                "expected_schema": {
                    "name": name,
                    "required_arguments": list(exact.keys()),
                    "allowed_arguments": list(exact.keys()),
                    "exact_arguments": exact,
                },
                "metadata": {"hop_regime": "direct_1hop"},
            }
        )

    # 4 simple 1-hop arithmetic lookups
    math_specs = [
        ("v10tr_dir_math_01", "Compute `14 * 6`. Output `Final Answer: <number>`.", "84"),
        ("v10tr_dir_math_02", "Compute `250 - 87`. Output `Final Answer: <number>`.", "163"),
        ("v10tr_dir_math_03", "What is `144 / 12`? Output `Final Answer: <number>`.", "12"),
        ("v10tr_dir_math_04", "Compute `3^4`. Output `Final Answer: <number>`.", "81"),
    ]
    for tid, pr, ans in math_specs:
        rows.append({"task_id": tid, "domain": "math_logic", "prompt": pr, "expected_answer": ans, "metadata": {"hop_regime": "direct_1hop"}})
    return rows


def convert_mbpp_row(r: dict[str, Any], prefix: str, idx: int) -> dict[str, Any]:
    tests = list(r.get("test_list", []))
    imports = list(r.get("test_imports", []))
    first_assert = tests[0] if tests else ""
    fn_match = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", first_assert)
    fn_hint = f" Use exact function name `{fn_match.group(1)}`." if fn_match else ""
    test_block = "\n".join(imports + tests)
    return {
        "task_id": f"{prefix}_mbpp_{r['task_id']}",
        "domain": "code",
        "prompt": f"{r['prompt'].strip()}{fn_hint}\nOutput ONLY valid Python code inside ```python ... ```.",
        "test_code": test_block,
        "metadata": {"source": "google-research-datasets/mbpp:sanitized", "upstream_id": r["task_id"]},
    }


def convert_math_row(r: dict[str, Any], prefix: str, idx: int) -> dict[str, Any]:
    uid = re.sub(r"[^A-Za-z0-9_]", "_", str(r.get("unique_id", idx))).strip("_")
    return {
        "task_id": f"{prefix}_math500_{idx:03d}_{uid[-20:]}",
        "domain": "math_logic",
        "prompt": f"{r['problem'].strip()}\nPut your final answer inside `\\boxed{{...}}`.",
        "expected_answer": str(r["answer"]).strip(),
        "metadata": {
            "source": "HuggingFaceH4/MATH-500",
            "subject": r.get("subject", ""),
            "level": r.get("level", 0),
            "unique_id": r.get("unique_id", ""),
        },
    }


def main() -> None:
    ensure_writable_hf_cache("/Users/tom/.gemini/antigravity/scratch/reasonforge/.hf_cache")
    os.makedirs("examples", exist_ok=True)
    rng = random.Random(20261203)

    math_pool, math_sha = fetch_math500()
    rng.shuffle(math_pool)
    math_eval = [convert_math_row(r, "v10ev", i + 1) for i, r in enumerate(math_pool[:100])]
    math_train = [convert_math_row(r, "v10tr", i + 1) for i, r in enumerate(math_pool[100:114])]

    mbpp_pool, mbpp_sha = fetch_mbpp_sanitized()
    rng.shuffle(mbpp_pool)
    mbpp_eval = [convert_mbpp_row(r, "v10ev", i + 1) for i, r in enumerate(mbpp_pool[:50])]
    mbpp_train = [convert_mbpp_row(r, "v10tr", i + 1) for i, r in enumerate(mbpp_pool[50:62])]

    sql_eval = build_sql_tasks(50, seed_offset=100, prefix="v10ev")
    sql_train = build_sql_tasks(10, seed_offset=900, prefix="v10tr")
    direct_train = build_direct_1hop_train_tasks()

    eval_200 = math_eval + mbpp_eval + sql_eval
    train_48 = math_train + mbpp_train + sql_train + direct_train

    eval_path = "examples/v10_external_eval_200.jsonl"
    train_path = "examples/v10_train_48.jsonl"
    with open(eval_path, "w", encoding="utf-8") as fe:
        for r in eval_200:
            fe.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(train_path, "w", encoding="utf-8") as ft:
        for r in train_48:
            ft.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "math500_upstream_sha256": math_sha,
        "mbpp_sanitized_upstream_sha256": mbpp_sha,
        "eval_200_count": len(eval_200),
        "train_48_count": len(train_48),
    }
    with open("examples/v10_provenance.json", "w", encoding="utf-8") as fm:
        json.dump(meta, fm, indent=2)
    print(f"Built {eval_path} ({len(eval_200)} items) & {train_path} ({len(train_48)} items)")
    print("Upstream digests:", meta)


if __name__ == "__main__":
    main()
