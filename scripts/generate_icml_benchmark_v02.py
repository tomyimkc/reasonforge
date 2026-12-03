#!/usr/bin/env python3
"""Generate strictly disjoint 24-task Train + 40-task Unseen Held-Out ICML Ablation Suite.

Domains (balanced across both splits, zero task/symbol/schema overlap):
1. `code` (Algorithmic Python with boundary, empty, tie-break, and ValueError assertions)
2. `sql_data` (SQLite relational queries with LEFT JOIN, NULL/COALESCE, conditional CASE, HAVING)
3. `tool_mcp` (Strict MCP JSON function-calling schemas with exact types & no extra keys)
4. `math_logic` (Multi-step inclusion-exclusion, rate/harmonic, modular, and combinatorics)
"""

from __future__ import annotations

import json
import os


def build_train_24() -> list[dict[str, object]]:
    tasks: list[dict[str, object]] = [
        # --- 6 CODE TASKS (Train) ---
        {
            "task_id": "tr_code_01_gap_merge",
            "domain": "code",
            "prompt": "Write `merge_with_tolerance(spans: list[tuple[int, int]], tol: int) -> list[tuple[int, int]]` merging intervals `(s, e)` when unsorted spans overlap or `next_start - cur_end <= tol`. Raise `ValueError` if `tol < 0`. Return `[]` if empty.",
            "test_code": "assert merge_with_tolerance([], 3) == []\nassert merge_with_tolerance([(10, 12), (1, 3), (5, 7)], 2) == [(1, 7), (10, 12)]\nassert merge_with_tolerance([(1, 2), (6, 8)], 2) == [(1, 2), (6, 8)]\ntry:\n    merge_with_tolerance([(1,2)], -1)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "tr_code_02_rolling_nonnull",
            "domain": "code",
            "prompt": "Write `trailing_clean_mean(xs: list[float | None], k: int) -> list[float | None]` returning for each window of length `k` (`i >= k - 1`) the mean of non-`None` items, or `None` if all items in the window are `None`. Raise `ValueError` if `k <= 0`; return `[]` if `len(xs) < k`.",
            "test_code": "assert trailing_clean_mean([2.0, None, 6.0, None], 2) == [2.0, 6.0, 6.0]\nassert trailing_clean_mean([None, None, 5.0], 2) == [None, 5.0]\nassert trailing_clean_mean([1.0], 3) == []\ntry:\n    trailing_clean_mean([1.0], 0)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "tr_code_03_top_k_ties",
            "domain": "code",
            "prompt": "Write `top_k_frequent_lex(words: list[str], k: int) -> list[str]` returning the `k` most frequent strings ordered by descending count, breaking ties alphabetically (`a` before `b`). Raise `ValueError` if `k < 0`. If `k == 0` or `words` is empty, return `[]`.",
            "test_code": "assert top_k_frequent_lex(['b', 'a', 'b', 'a', 'c'], 2) == ['a', 'b']\nassert top_k_frequent_lex([], 3) == []\nassert top_k_frequent_lex(['x'], 0) == []\ntry:\n    top_k_frequent_lex(['x'], -1)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "tr_code_04_rle_decode_safe",
            "domain": "code",
            "prompt": "Write `expand_runs(pairs: list[tuple[str, int]]) -> str` concatenating `ch * count` for each `(ch, count)`. Raise `ValueError` if any `len(ch) != 1` or `count < 0`. Zero counts contribute empty string.",
            "test_code": "assert expand_runs([('a', 3), ('b', 0), ('c', 2)]) == 'aaacc'\nassert expand_runs([]) == ''\ntry:\n    expand_runs([('ab', 2)])\n    assert False\nexcept ValueError:\n    pass\ntry:\n    expand_runs([('a', -1)])\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "tr_code_05_dedup_keep_last",
            "domain": "code",
            "prompt": "Write `dedup_preserve_last(items: list[int]) -> list[int]` removing duplicates while keeping ONLY the LAST occurrence of each integer in its relative order.",
            "test_code": "assert dedup_preserve_last([1, 2, 1, 3, 2]) == [1, 3, 2]\nassert dedup_preserve_last([]) == []\nassert dedup_preserve_last([5, 5, 5]) == [5]\n",
        },
        {
            "task_id": "tr_code_06_balanced_brackets_wild",
            "domain": "code",
            "prompt": "Write `min_add_to_make_valid(s: str) -> int` returning the minimum number of `'('` or `')'` parentheses needed to make `s` valid (ignore any non-parenthesis characters in `s`).",
            "test_code": "assert min_add_to_make_valid('())') == 1\nassert min_add_to_make_valid('(((') == 3\nassert min_add_to_make_valid('a(b)c)(') == 2\nassert min_add_to_make_valid('') == 0\n",
        },
        # --- 6 SQL TASKS (Train) ---
        {
            "task_id": "tr_sql_01_org_active_seats",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(org_id, org_name, active_seats)` for ALL rows in `orgs(org_id, org_name)` joined with `seats(seat_id, org_id, is_active)`, counting ONLY `is_active = 1` (`0` if none), ordered by `org_id ASC`.",
            "test_code": "CREATE TABLE orgs (org_id INT PRIMARY KEY, org_name TEXT);\nCREATE TABLE seats (seat_id INT PRIMARY KEY, org_id INT, is_active INT);\nINSERT INTO orgs VALUES (1, 'A'), (2, 'B'), (3, 'C');\nINSERT INTO seats VALUES (1, 1, 1), (2, 1, 0), (3, 2, 0);\n",
            "reference_solution": "SELECT o.org_id, o.org_name, COALESCE(SUM(CASE WHEN s.is_active = 1 THEN 1 ELSE 0 END), 0) AS active_seats FROM orgs o LEFT JOIN seats s ON o.org_id = s.org_id GROUP BY o.org_id, o.org_name ORDER BY o.org_id ASC;",
        },
        {
            "task_id": "tr_sql_02_dept_net_ledger",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(dept_id, dept_name, net_amount)` for ALL rows in `depts(dept_id, dept_name)` joined with `entries(id, dept_id, kind, amt)` where `kind='credit'` adds `amt` and `kind='debit'` subtracts `amt` (`0` if no entries), ordered by `dept_id ASC`.",
            "test_code": "CREATE TABLE depts (dept_id INT PRIMARY KEY, dept_name TEXT);\nCREATE TABLE entries (id INT PRIMARY KEY, dept_id INT, kind TEXT, amt INT);\nINSERT INTO depts VALUES (1, 'Eng'), (2, 'Ops'), (3, 'Legal');\nINSERT INTO entries VALUES (1, 1, 'credit', 100), (2, 1, 'debit', 35), (3, 2, 'debit', 15);\n",
            "reference_solution": "SELECT d.dept_id, d.dept_name, COALESCE(SUM(CASE WHEN e.kind = 'credit' THEN e.amt WHEN e.kind = 'debit' THEN -e.amt ELSE 0 END), 0) AS net_amount FROM depts d LEFT JOIN entries e ON d.dept_id = e.dept_id GROUP BY d.dept_id, d.dept_name ORDER BY d.dept_id ASC;",
        },
        {
            "task_id": "tr_sql_03_author_published_posts",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(author_id, name, pub_views)` for ALL `authors(author_id, name)` summing `views` from `posts(post_id, author_id, status, views)` ONLY where `status = 'published'` (`0` otherwise), ordered by `author_id ASC`.",
            "test_code": "CREATE TABLE authors (author_id INT PRIMARY KEY, name TEXT);\nCREATE TABLE posts (post_id INT PRIMARY KEY, author_id INT, status TEXT, views INT);\nINSERT INTO authors VALUES (1, 'Lin'), (2, 'Mei'), (3, 'Kai');\nINSERT INTO posts VALUES (1, 1, 'published', 50), (2, 1, 'draft', 999), (3, 2, 'draft', 20);\n",
            "reference_solution": "SELECT a.author_id, a.name, COALESCE(SUM(CASE WHEN p.status = 'published' THEN p.views ELSE 0 END), 0) AS pub_views FROM authors a LEFT JOIN posts p ON a.author_id = p.author_id GROUP BY a.author_id, a.name ORDER BY a.author_id ASC;",
        },
        {
            "task_id": "tr_sql_04_store_return_rate_filter",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(store_id, store_name, returned_cnt)` for ALL `stores(store_id, store_name)` joined with `sales(sale_id, store_id, returned)` counting rows with `returned = 1` (`0` if none), ordered by `store_id ASC`.",
            "test_code": "CREATE TABLE stores (store_id INT PRIMARY KEY, store_name TEXT);\nCREATE TABLE sales (sale_id INT PRIMARY KEY, store_id INT, returned INT);\nINSERT INTO stores VALUES (10, 'North'), (20, 'South');\nINSERT INTO sales VALUES (1, 10, 0), (2, 10, 1);\n",
            "reference_solution": "SELECT s.store_id, s.store_name, COALESCE(SUM(CASE WHEN sa.returned = 1 THEN 1 ELSE 0 END), 0) AS returned_cnt FROM stores s LEFT JOIN sales sa ON s.store_id = sa.store_id GROUP BY s.store_id, s.store_name ORDER BY s.store_id ASC;",
        },
        {
            "task_id": "tr_sql_05_course_pass_count",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(course_id, title, pass_count)` for ALL `courses(course_id, title)` joined with `grades(enroll_id, course_id, score)` counting students with `score >= 60` (`0` if none or NULL), ordered by `course_id ASC`.",
            "test_code": "CREATE TABLE courses (course_id INT PRIMARY KEY, title TEXT);\nCREATE TABLE grades (enroll_id INT PRIMARY KEY, course_id INT, score INT);\nINSERT INTO courses VALUES (1, 'ML'), (2, 'DB'), (3, 'OS');\nINSERT INTO grades VALUES (1, 1, 85), (2, 1, 45), (3, 2, 50);\n",
            "reference_solution": "SELECT c.course_id, c.title, COALESCE(SUM(CASE WHEN g.score >= 60 THEN 1 ELSE 0 END), 0) AS pass_count FROM courses c LEFT JOIN grades g ON c.course_id = g.course_id GROUP BY c.course_id, c.title ORDER BY c.course_id ASC;",
        },
        {
            "task_id": "tr_sql_06_server_error_sum",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(host_id, hostname, err_5xx)` for ALL `hosts(host_id, hostname)` joined with `logs(log_id, host_id, code)` counting rows where `code >= 500` (`0` if none), ordered by `host_id ASC`.",
            "test_code": "CREATE TABLE hosts (host_id INT PRIMARY KEY, hostname TEXT);\nCREATE TABLE logs (log_id INT PRIMARY KEY, host_id INT, code INT);\nINSERT INTO hosts VALUES (1, 'h1'), (2, 'h2');\nINSERT INTO logs VALUES (1, 1, 200), (2, 1, 503);\n",
            "reference_solution": "SELECT h.host_id, h.hostname, COALESCE(SUM(CASE WHEN l.code >= 500 THEN 1 ELSE 0 END), 0) AS err_5xx FROM hosts h LEFT JOIN logs l ON h.host_id = l.host_id GROUP BY h.host_id, h.hostname ORDER BY h.host_id ASC;",
        },
        # --- 6 MCP TOOL TASKS (Train) ---
        {
            "task_id": "tr_mcp_01_canary",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `rollout_canary_release` for `service=\"billing-api\"`, `image_tag=\"v2.4.1\"`, integer `traffic_percent=5`, float `rollback_on_5xx_rate=0.01`. No extra keys.",
            "expected_schema": {
                "name": "rollout_canary_release",
                "required_arguments": ["service", "image_tag", "traffic_percent", "rollback_on_5xx_rate"],
                "exact_arguments": {"service": "billing-api", "image_tag": "v2.4.1", "traffic_percent": 5, "rollback_on_5xx_rate": 0.01},
                "allowed_arguments": ["service", "image_tag", "traffic_percent", "rollback_on_5xx_rate"],
            },
        },
        {
            "task_id": "tr_mcp_02_quarantine",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `quarantine_host` with `ip=\"10.8.4.12\"`, integer `ttl_minutes=45`, boolean `allow_bastion=true`. No extra keys.",
            "expected_schema": {
                "name": "quarantine_host",
                "required_arguments": ["ip", "ttl_minutes", "allow_bastion"],
                "exact_arguments": {"ip": "10.8.4.12", "ttl_minutes": 45, "allow_bastion": True},
                "allowed_arguments": ["ip", "ttl_minutes", "allow_bastion"],
            },
        },
        {
            "task_id": "tr_mcp_03_snapshot_db",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `create_db_snapshot` with `cluster_id=\"pg-prod-01\"`, integer `retention_days=14`, boolean `encrypt_kms=true`. No extra keys.",
            "expected_schema": {
                "name": "create_db_snapshot",
                "required_arguments": ["cluster_id", "retention_days", "encrypt_kms"],
                "exact_arguments": {"cluster_id": "pg-prod-01", "retention_days": 14, "encrypt_kms": True},
                "allowed_arguments": ["cluster_id", "retention_days", "encrypt_kms"],
            },
        },
        {
            "task_id": "tr_mcp_04_rate_limit",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `set_route_ratelimit` with `route=\"/v1/chat\"`, integer `rps=120`, integer `burst=240`, boolean `dry_run=false`. No extra keys.",
            "expected_schema": {
                "name": "set_route_ratelimit",
                "required_arguments": ["route", "rps", "burst", "dry_run"],
                "exact_arguments": {"route": "/v1/chat", "rps": 120, "burst": 240, "dry_run": False},
                "allowed_arguments": ["route", "rps", "burst", "dry_run"],
            },
        },
        {
            "task_id": "tr_mcp_05_purge_cdn",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `purge_cdn_prefix` with `zone=\"static-eu\"`, `prefix=\"/assets/v3/\"`, boolean `hard_purge=true`. No extra keys.",
            "expected_schema": {
                "name": "purge_cdn_prefix",
                "required_arguments": ["zone", "prefix", "hard_purge"],
                "exact_arguments": {"zone": "static-eu", "prefix": "/assets/v3/", "hard_purge": True},
                "allowed_arguments": ["zone", "prefix", "hard_purge"],
            },
        },
        {
            "task_id": "tr_mcp_06_rotate_key",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `rotate_service_secret` with `secret_name=\"jwt-signing\"`, integer `grace_hours=24`, boolean `notify_oncall=true`. No extra keys.",
            "expected_schema": {
                "name": "rotate_service_secret",
                "required_arguments": ["secret_name", "grace_hours", "notify_oncall"],
                "exact_arguments": {"secret_name": "jwt-signing", "grace_hours": 24, "notify_oncall": True},
                "allowed_arguments": ["secret_name", "grace_hours", "notify_oncall"],
            },
        },
        # --- 6 MATH / LOGIC TASKS (Train) ---
        {
            "task_id": "tr_math_01_inc_exc",
            "domain": "math_logic",
            "prompt": "Out of 150 servers, 90 run Docker, 70 run Kubernetes, and 30 run neither. How many servers run BOTH Docker and Kubernetes? End with `Final Answer: <integer>`.",
            "expected_answer": "40",
        },
        {
            "task_id": "tr_math_02_harmonic_trip",
            "domain": "math_logic",
            "prompt": "A packet travels from A to B at 60 MB/s and returns from B to A (same distance) at 40 MB/s. What is the average speed in MB/s for the round trip? End with `Final Answer: <number>`.",
            "expected_answer": "48",
        },
        {
            "task_id": "tr_math_03_work_pipes",
            "domain": "math_logic",
            "prompt": "Worker A finishes a batch job in 6 hours alone; Worker B finishes the same batch job in 12 hours alone. Working together at constant rates, how many hours do they take? End with `Final Answer: <number>`.",
            "expected_answer": "4",
        },
        {
            "task_id": "tr_math_04_mod_cycle",
            "domain": "math_logic",
            "prompt": "What is the remainder when `7^100` is divided by `6`? End with `Final Answer: <integer>`.",
            "expected_answer": "1",
        },
        {
            "task_id": "tr_math_05_handshake",
            "domain": "math_logic",
            "prompt": "In a full-mesh cluster of 12 nodes, every pair of distinct nodes maintains exactly one bidirectional TCP link. How many links exist in total? End with `Final Answer: <integer>`.",
            "expected_answer": "66",
        },
        {
            "task_id": "tr_math_06_mixture_err",
            "domain": "math_logic",
            "prompt": "Region East handles 70% of traffic with a 2% error rate; Region West handles 30% of traffic with a 5% error rate. Out of 1,000 total requests, how many errors occur on average? End with `Final Answer: <number>`.",
            "expected_answer": "29",
        },
    ]
    return tasks


def build_heldout_40() -> list[dict[str, object]]:
    tasks: list[dict[str, object]] = [
        # === 10 UNSEEN CODE TASKS ===
        {
            "task_id": "ho_code_01_clamp_walk",
            "domain": "code",
            "prompt": "Write `clamped_prefix_walk(steps: list[int], low: int, high: int) -> list[int]` starting at `0`, adding each `step` and clamping into `[low, high]` after each addition. Raise `ValueError` if `low > high`. Return `[]` if `steps` is empty.",
            "test_code": "assert clamped_prefix_walk([], 0, 5) == []\nassert clamped_prefix_walk([4, 5, -20, 3], 0, 6) == [4, 6, 0, 3]\ntry:\n    clamped_prefix_walk([1], 5, 2)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "ho_code_02_strictly_increasing_runs",
            "domain": "code",
            "prompt": "Write `longest_increasing_streak(nums: list[int]) -> int` returning the length of the longest contiguous strictly increasing subarray (`nums[i] < nums[i+1]`). Return `0` for an empty list.",
            "test_code": "assert longest_increasing_streak([]) == 0\nassert longest_increasing_streak([5]) == 1\nassert longest_increasing_streak([1, 3, 5, 4, 7]) == 3\nassert longest_increasing_streak([2, 2, 2]) == 1\n",
        },
        {
            "task_id": "ho_code_03_chunk_with_padding",
            "domain": "code",
            "prompt": "Write `padded_batches(items: list[int], batch_size: int, pad_val: int = 0) -> list[list[int]]` splitting `items` into chunks of length `batch_size`, padding the final chunk on the right with `pad_val` if needed. Raise `ValueError` if `batch_size <= 0`. Return `[]` if `items` is empty.",
            "test_code": "assert padded_batches([], 3, -1) == []\nassert padded_batches([1, 2, 3, 4, 5], 3, 0) == [[1, 2, 3], [4, 5, 0]]\ntry:\n    padded_batches([1], 0)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "ho_code_04_invert_multimap",
            "domain": "code",
            "prompt": "Write `invert_tag_map(doc_tags: dict[str, list[str]]) -> dict[str, list[str]]` mapping each tag to a sorted deduplicated list of `doc_id`s that contain that tag.",
            "test_code": "assert invert_tag_map({'d2': ['ml', 'db'], 'd1': ['ml', 'ml']}) == {'ml': ['d1', 'd2'], 'db': ['d2']}\nassert invert_tag_map({}) == {}\n",
        },
        {
            "task_id": "ho_code_05_safe_matrix_trace",
            "domain": "code",
            "prompt": "Write `square_trace(mat: list[list[int]]) -> int` returning the sum of main diagonal elements. Return `0` for `[]`. Raise `ValueError` if `mat` is non-empty and not a square matrix (any row length != `len(mat)`).",
            "test_code": "assert square_trace([]) == 0\nassert square_trace([[1, 2], [3, 4]]) == 5\ntry:\n    square_trace([[1, 2, 3], [4, 5, 6]])\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "ho_code_06_second_distinct_max",
            "domain": "code",
            "prompt": "Write `second_largest_distinct(nums: list[int]) -> int | None` returning the second largest distinct integer in `nums`, or `None` if fewer than 2 distinct values exist.",
            "test_code": "assert second_largest_distinct([5, 5, 5]) is None\nassert second_largest_distinct([1]) is None\nassert second_largest_distinct([3, 1, 4, 4, 2]) == 3\nassert second_largest_distinct([-10, -20]) == -20\n",
        },
        {
            "task_id": "ho_code_07_slugify_clean",
            "domain": "code",
            "prompt": "Write `clean_slug(text: str) -> str` lowercasing `text`, replacing any maximal contiguous sequence of non-alphanumeric ASCII characters with a single `'-'`, and stripping leading/trailing `'-'`.",
            "test_code": "assert clean_slug('  Hello, World!! 2026 ') == 'hello-world-2026'\nassert clean_slug('---') == ''\nassert clean_slug('A_B__C') == 'a-b-c'\n",
        },
        {
            "task_id": "ho_code_08_pair_sum_count_unique",
            "domain": "code",
            "prompt": "Write `count_unique_value_pairs(nums: list[int], target: int) -> int` returning the number of distinct unordered value pairs `{a, b}` formed from elements at distinct indices in `nums` such that `a + b == target`.",
            "test_code": "assert count_unique_value_pairs([1, 1, 2, 3, 3], 4) == 2\nassert count_unique_value_pairs([2, 2, 2], 4) == 1\nassert count_unique_value_pairs([2], 4) == 0\n",
        },
        {
            "task_id": "ho_code_09_ema_filter_none",
            "domain": "code",
            "prompt": "Write `ema_skip_none(samples: list[float | None], alpha: float) -> list[float]` with `0 < alpha <= 1` (else raise `ValueError`). Skip `None` entries; initialize EMA to the first non-`None` value and update `ema = alpha * x + (1 - alpha) * ema` for each subsequent non-`None` `x`, returning the list of emitted EMA values.",
            "test_code": "assert ema_skip_none([None, 10.0, None, 20.0], 0.5) == [10.0, 15.0]\nassert ema_skip_none([None, None], 0.5) == []\ntry:\n    ema_skip_none([1.0], 0.0)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "ho_code_10_rotate_sublist",
            "domain": "code",
            "prompt": "Write `rotate_right(xs: list[int], k: int) -> list[int]` returning a new list rotated right by non-negative `k` steps (`k` may exceed `len(xs)`). Raise `ValueError` if `k < 0`. Handle `[]` cleanly.",
            "test_code": "assert rotate_right([], 7) == []\nassert rotate_right([1, 2, 3, 4], 6) == [3, 4, 1, 2]\ntry:\n    rotate_right([1, 2], -1)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        # === 10 UNSEEN SQL TASKS ===
        {
            "task_id": "ho_sql_01_project_billable",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(proj_id, proj_name, billable_hrs)` for EVERY project in `projects(proj_id, proj_name)` joined with `timesheets(id, proj_id, billable, hrs)`, summing `hrs` ONLY where `billable = 1` (`0` otherwise), ordered by `proj_id ASC`.",
            "test_code": "CREATE TABLE projects (proj_id INT PRIMARY KEY, proj_name TEXT);\nCREATE TABLE timesheets (id INT PRIMARY KEY, proj_id INT, billable INT, hrs INT);\nINSERT INTO projects VALUES (1, 'Core'), (2, 'Infra'), (3, 'Docs');\nINSERT INTO timesheets VALUES (1, 1, 1, 6), (2, 1, 0, 4), (3, 2, 0, 5);\n",
            "reference_solution": "SELECT p.proj_id, p.proj_name, COALESCE(SUM(CASE WHEN t.billable = 1 THEN t.hrs ELSE 0 END), 0) AS billable_hrs FROM projects p LEFT JOIN timesheets t ON p.proj_id = t.proj_id GROUP BY p.proj_id, p.proj_name ORDER BY p.proj_id ASC;",
        },
        {
            "task_id": "ho_sql_02_warehouse_net_stock",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(wh_id, wh_name, on_hand)` for EVERY warehouse in `warehouses(wh_id, wh_name)` joined with `movements(mv_id, wh_id, dir, qty)` where `dir='in'` adds `qty` and `dir='out'` subtracts `qty` (`0` if no movements), ordered by `wh_id ASC`.",
            "test_code": "CREATE TABLE warehouses (wh_id INT PRIMARY KEY, wh_name TEXT);\nCREATE TABLE movements (mv_id INT PRIMARY KEY, wh_id INT, dir TEXT, qty INT);\nINSERT INTO warehouses VALUES (1, 'East'), (2, 'West'), (3, 'Central');\nINSERT INTO movements VALUES (1, 1, 'in', 50), (2, 1, 'out', 12), (3, 2, 'out', 5);\n",
            "reference_solution": "SELECT w.wh_id, w.wh_name, COALESCE(SUM(CASE WHEN m.dir = 'in' THEN m.qty WHEN m.dir = 'out' THEN -m.qty ELSE 0 END), 0) AS on_hand FROM warehouses w LEFT JOIN movements m ON w.wh_id = m.wh_id GROUP BY w.wh_id, w.wh_name ORDER BY w.wh_id ASC;",
        },
        {
            "task_id": "ho_sql_03_clinic_completed_visits",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(doc_id, doc_name, completed_cnt)` for EVERY doctor in `doctors(doc_id, doc_name)` joined with `visits(v_id, doc_id, state)` counting ONLY rows where `state = 'completed'` (`0` otherwise), ordered by `doc_id ASC`.",
            "test_code": "CREATE TABLE doctors (doc_id INT PRIMARY KEY, doc_name TEXT);\nCREATE TABLE visits (v_id INT PRIMARY KEY, doc_id INT, state TEXT);\nINSERT INTO doctors VALUES (1, 'Dr. Ho'), (2, 'Dr. Wu');\nINSERT INTO visits VALUES (1, 1, 'completed'), (2, 1, 'cancelled'), (3, 2, 'cancelled');\n",
            "reference_solution": "SELECT d.doc_id, d.doc_name, COALESCE(SUM(CASE WHEN v.state = 'completed' THEN 1 ELSE 0 END), 0) AS completed_cnt FROM doctors d LEFT JOIN visits v ON d.doc_id = v.doc_id GROUP BY d.doc_id, d.doc_name ORDER BY d.doc_id ASC;",
        },
        {
            "task_id": "ho_sql_04_campaign_paid_clicks",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(camp_id, title, paid_spend)` for EVERY campaign in `campaigns(camp_id, title)` joined with `clicks(click_id, camp_id, is_bot, cost_cents)` summing `cost_cents` ONLY where `is_bot = 0` (`0` otherwise), ordered by `camp_id ASC`.",
            "test_code": "CREATE TABLE campaigns (camp_id INT PRIMARY KEY, title TEXT);\nCREATE TABLE clicks (click_id INT PRIMARY KEY, camp_id INT, is_bot INT, cost_cents INT);\nINSERT INTO campaigns VALUES (1, 'Q1'), (2, 'Q2'), (3, 'Q3');\nINSERT INTO clicks VALUES (1, 1, 0, 25), (2, 1, 1, 90), (3, 2, 1, 40);\n",
            "reference_solution": "SELECT c.camp_id, c.title, COALESCE(SUM(CASE WHEN cl.is_bot = 0 THEN cl.cost_cents ELSE 0 END), 0) AS paid_spend FROM campaigns c LEFT JOIN clicks cl ON c.camp_id = cl.camp_id GROUP BY c.camp_id, c.title ORDER BY c.camp_id ASC;",
        },
        {
            "task_id": "ho_sql_05_queue_sla_breaches",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(queue_id, queue_name, breach_cnt)` for EVERY queue in `queues(queue_id, queue_name)` joined with `tickets(t_id, queue_id, wait_sec)` counting tickets with `wait_sec > 300` (`0` if none), ordered by `queue_id ASC`.",
            "test_code": "CREATE TABLE queues (queue_id INT PRIMARY KEY, queue_name TEXT);\nCREATE TABLE tickets (t_id INT PRIMARY KEY, queue_id INT, wait_sec INT);\nINSERT INTO queues VALUES (1, 'VIP'), (2, 'Std');\nINSERT INTO tickets VALUES (1, 1, 120), (2, 2, 450), (3, 2, 600);\n",
            "reference_solution": "SELECT q.queue_id, q.queue_name, COALESCE(SUM(CASE WHEN t.wait_sec > 300 THEN 1 ELSE 0 END), 0) AS breach_cnt FROM queues q LEFT JOIN tickets t ON q.queue_id = t.queue_id GROUP BY q.queue_id, q.queue_name ORDER BY q.queue_id ASC;",
        },
        {
            "task_id": "ho_sql_06_user_verified_emails",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(uid, handle, verified_cnt)` for EVERY user in `users(uid, handle)` joined with `emails(eid, uid, verified)` counting `verified = 1` (`0` if none), ordered by `uid ASC`.",
            "test_code": "CREATE TABLE users (uid INT PRIMARY KEY, handle TEXT);\nCREATE TABLE emails (eid INT PRIMARY KEY, uid INT, verified INT);\nINSERT INTO users VALUES (1, 'u1'), (2, 'u2'), (3, 'u3');\nINSERT INTO emails VALUES (1, 1, 1), (2, 1, 1), (3, 2, 0);\n",
            "reference_solution": "SELECT u.uid, u.handle, COALESCE(SUM(CASE WHEN e.verified = 1 THEN 1 ELSE 0 END), 0) AS verified_cnt FROM users u LEFT JOIN emails e ON u.uid = e.uid GROUP BY u.uid, u.handle ORDER BY u.uid ASC;",
        },
        {
            "task_id": "ho_sql_07_repo_open_critical_bugs",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(repo_id, repo_name, crit_open)` for EVERY repo in `repos(repo_id, repo_name)` joined with `issues(issue_id, repo_id, severity, closed)` counting rows where `severity = 'critical' AND closed = 0` (`0` otherwise), ordered by `repo_id ASC`.",
            "test_code": "CREATE TABLE repos (repo_id INT PRIMARY KEY, repo_name TEXT);\nCREATE TABLE issues (issue_id INT PRIMARY KEY, repo_id INT, severity TEXT, closed INT);\nINSERT INTO repos VALUES (1, 'api'), (2, 'web'), (3, 'cli');\nINSERT INTO issues VALUES (1, 1, 'critical', 0), (2, 1, 'critical', 1), (3, 2, 'low', 0);\n",
            "reference_solution": "SELECT r.repo_id, r.repo_name, COALESCE(SUM(CASE WHEN i.severity = 'critical' AND i.closed = 0 THEN 1 ELSE 0 END), 0) AS crit_open FROM repos r LEFT JOIN issues i ON r.repo_id = i.repo_id GROUP BY r.repo_id, r.repo_name ORDER BY r.repo_id ASC;",
        },
        {
            "task_id": "ho_sql_08_plan_annual_mrr",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(plan_id, plan_name, active_mrr)` for EVERY plan in `plans(plan_id, plan_name, monthly_fee)` joined with `subs(sub_id, plan_id, active)` summing `p.monthly_fee` ONLY for rows with `s.active = 1` (`0` if no active subs), ordered by `plan_id ASC`.",
            "test_code": "CREATE TABLE plans (plan_id INT PRIMARY KEY, plan_name TEXT, monthly_fee INT);\nCREATE TABLE subs (sub_id INT PRIMARY KEY, plan_id INT, active INT);\nINSERT INTO plans VALUES (1, 'Pro', 50), (2, 'Team', 200);\nINSERT INTO subs VALUES (1, 1, 1), (2, 1, 1), (3, 2, 0);\n",
            "reference_solution": "SELECT p.plan_id, p.plan_name, COALESCE(SUM(CASE WHEN s.active = 1 THEN p.monthly_fee ELSE 0 END), 0) AS active_mrr FROM plans p LEFT JOIN subs s ON p.plan_id = s.plan_id GROUP BY p.plan_id, p.plan_name ORDER BY p.plan_id ASC;",
        },
        {
            "task_id": "ho_sql_09_sensor_high_temp_max",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(sensor_id, loc, alert_readings)` for EVERY sensor in `sensors(sensor_id, loc)` joined with `readings(r_id, sensor_id, temp_c)` counting readings where `temp_c >= 80` (`0` if none), ordered by `sensor_id ASC`.",
            "test_code": "CREATE TABLE sensors (sensor_id INT PRIMARY KEY, loc TEXT);\nCREATE TABLE readings (r_id INT PRIMARY KEY, sensor_id INT, temp_c INT);\nINSERT INTO sensors VALUES (1, 'RackA'), (2, 'RackB');\nINSERT INTO readings VALUES (1, 1, 75), (2, 1, 82), (3, 1, 90);\n",
            "reference_solution": "SELECT s.sensor_id, s.loc, COALESCE(SUM(CASE WHEN r.temp_c >= 80 THEN 1 ELSE 0 END), 0) AS alert_readings FROM sensors s LEFT JOIN readings r ON s.sensor_id = r.sensor_id GROUP BY s.sensor_id, s.loc ORDER BY s.sensor_id ASC;",
        },
        {
            "task_id": "ho_sql_10_wallet_settled_balance",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(wallet_id, owner, settled_bal)` for EVERY wallet in `wallets(wallet_id, owner)` joined with `transfers(t_id, wallet_id, settled, delta)` summing `delta` ONLY where `settled = 1` (`0` otherwise), ordered by `wallet_id ASC`.",
            "test_code": "CREATE TABLE wallets (wallet_id INT PRIMARY KEY, owner TEXT);\nCREATE TABLE transfers (t_id INT PRIMARY KEY, wallet_id INT, settled INT, delta INT);\nINSERT INTO wallets VALUES (1, 'Tom'), (2, 'Amy');\nINSERT INTO transfers VALUES (1, 1, 1, 100), (2, 1, 0, -80), (3, 1, 1, -25);\n",
            "reference_solution": "SELECT w.wallet_id, w.owner, COALESCE(SUM(CASE WHEN t.settled = 1 THEN t.delta ELSE 0 END), 0) AS settled_bal FROM wallets w LEFT JOIN transfers t ON w.wallet_id = t.wallet_id GROUP BY w.wallet_id, w.owner ORDER BY w.wallet_id ASC;",
        },
        # === 10 UNSEEN MCP TOOL TASKS ===
        {
            "task_id": "ho_mcp_01_resize_pool",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `resize_worker_pool` with `pool_name=\"infer-batch\"`, integer `min_replicas=2`, integer `max_replicas=16`, boolean `spot_fallback=false`. No extra keys.",
            "expected_schema": {
                "name": "resize_worker_pool",
                "required_arguments": ["pool_name", "min_replicas", "max_replicas", "spot_fallback"],
                "exact_arguments": {"pool_name": "infer-batch", "min_replicas": 2, "max_replicas": 16, "spot_fallback": False},
                "allowed_arguments": ["pool_name", "min_replicas", "max_replicas", "spot_fallback"],
            },
        },
        {
            "task_id": "ho_mcp_02_drain_node",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `drain_k8s_node` with `node_name=\"gpu-node-07\"`, integer `grace_period_sec=90`, boolean `ignore_daemonsets=true`. No extra keys.",
            "expected_schema": {
                "name": "drain_k8s_node",
                "required_arguments": ["node_name", "grace_period_sec", "ignore_daemonsets"],
                "exact_arguments": {"node_name": "gpu-node-07", "grace_period_sec": 90, "ignore_daemonsets": True},
                "allowed_arguments": ["node_name", "grace_period_sec", "ignore_daemonsets"],
            },
        },
        {
            "task_id": "ho_mcp_03_create_index",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `provision_vector_index` with `index_name=\"docs-emb-v2\"`, integer `dimensions=1536`, `metric=\"cosine\"`, boolean `quantize_int8=true`. No extra keys.",
            "expected_schema": {
                "name": "provision_vector_index",
                "required_arguments": ["index_name", "dimensions", "metric", "quantize_int8"],
                "exact_arguments": {"index_name": "docs-emb-v2", "dimensions": 1536, "metric": "cosine", "quantize_int8": True},
                "allowed_arguments": ["index_name", "dimensions", "metric", "quantize_int8"],
            },
        },
        {
            "task_id": "ho_mcp_04_budget_alert",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `configure_billing_alert` with `account_id=\"acct-992\"`, integer `monthly_cap_usd=2500`, float `warn_ratio=0.8`, boolean `auto_freeze=false`. No extra keys.",
            "expected_schema": {
                "name": "configure_billing_alert",
                "required_arguments": ["account_id", "monthly_cap_usd", "warn_ratio", "auto_freeze"],
                "exact_arguments": {"account_id": "acct-992", "monthly_cap_usd": 2500, "warn_ratio": 0.8, "auto_freeze": False},
                "allowed_arguments": ["account_id", "monthly_cap_usd", "warn_ratio", "auto_freeze"],
            },
        },
        {
            "task_id": "ho_mcp_05_failover_dns",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `switch_dns_failover` with `domain=\"api.aihk.io\"`, `target_region=\"ap-east-1\"`, integer `ttl_sec=30`. No extra keys.",
            "expected_schema": {
                "name": "switch_dns_failover",
                "required_arguments": ["domain", "target_region", "ttl_sec"],
                "exact_arguments": {"domain": "api.aihk.io", "target_region": "ap-east-1", "ttl_sec": 30},
                "allowed_arguments": ["domain", "target_region", "ttl_sec"],
            },
        },
        {
            "task_id": "ho_mcp_06_schedule_vacuum",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `schedule_table_vacuum` with `table=\"events_log\"`, `window_utc=\"03:00\"`, boolean `analyze_after=true`, integer `max_io_mbps=200`. No extra keys.",
            "expected_schema": {
                "name": "schedule_table_vacuum",
                "required_arguments": ["table", "window_utc", "analyze_after", "max_io_mbps"],
                "exact_arguments": {"table": "events_log", "window_utc": "03:00", "analyze_after": True, "max_io_mbps": 200},
                "allowed_arguments": ["table", "window_utc", "analyze_after", "max_io_mbps"],
            },
        },
        {
            "task_id": "ho_mcp_07_toggle_flag",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `update_feature_flag` with `flag_key=\"enable_fp8_kv\"`, boolean `enabled=true`, integer `rollout_pct=25`. No extra keys.",
            "expected_schema": {
                "name": "update_feature_flag",
                "required_arguments": ["flag_key", "enabled", "rollout_pct"],
                "exact_arguments": {"flag_key": "enable_fp8_kv", "enabled": True, "rollout_pct": 25},
                "allowed_arguments": ["flag_key", "enabled", "rollout_pct"],
            },
        },
        {
            "task_id": "ho_mcp_08_export_audit",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `export_audit_archive` with `org=\"acme-sec\"`, integer `lookback_days=90`, `format=\"parquet\"`, boolean `redact_pii=true`. No extra keys.",
            "expected_schema": {
                "name": "export_audit_archive",
                "required_arguments": ["org", "lookback_days", "format", "redact_pii"],
                "exact_arguments": {"org": "acme-sec", "lookback_days": 90, "format": "parquet", "redact_pii": True},
                "allowed_arguments": ["org", "lookback_days", "format", "redact_pii"],
            },
        },
        {
            "task_id": "ho_mcp_09_throttle_tenant",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `set_tenant_quota` with `tenant_id=\"tnt-404\"`, integer `tokens_per_min=50000`, integer `concurrent_reqs=8`, boolean `hard_cap=true`. No extra keys.",
            "expected_schema": {
                "name": "set_tenant_quota",
                "required_arguments": ["tenant_id", "tokens_per_min", "concurrent_reqs", "hard_cap"],
                "exact_arguments": {"tenant_id": "tnt-404", "tokens_per_min": 50000, "concurrent_reqs": 8, "hard_cap": True},
                "allowed_arguments": ["tenant_id", "tokens_per_min", "concurrent_reqs", "hard_cap"],
            },
        },
        {
            "task_id": "ho_mcp_10_mount_checkpoint",
            "domain": "tool_mcp",
            "prompt": "Output ONLY a raw JSON object `{\"name\": ..., \"arguments\": {...}}` invoking `attach_lora_adapter` with `adapter_id=\"rf-v02\"`, float `scale=2.0`, boolean `read_only=true`. No extra keys.",
            "expected_schema": {
                "name": "attach_lora_adapter",
                "required_arguments": ["adapter_id", "scale", "read_only"],
                "exact_arguments": {"adapter_id": "rf-v02", "scale": 2.0, "read_only": True},
                "allowed_arguments": ["adapter_id", "scale", "read_only"],
            },
        },
        # === 10 UNSEEN MATH / LOGIC TASKS ===
        {
            "task_id": "ho_math_01_cache_latency",
            "domain": "math_logic",
            "prompt": "80% of queries hit L1 cache (1 ms) and 20% miss and take 21 ms total. What is the overall average latency in ms? End with `Final Answer: <number>`.",
            "expected_answer": "5",
        },
        {
            "task_id": "ho_math_02_three_set_overlap",
            "domain": "math_logic",
            "prompt": "Among 200 developers, 130 use Python, 110 use Rust, and 20 use neither. How many developers use BOTH Python and Rust? End with `Final Answer: <integer>`.",
            "expected_answer": "60",
        },
        {
            "task_id": "ho_math_03_drain_fill",
            "domain": "math_logic",
            "prompt": "An ingestion pump fills a buffer in 4 minutes alone, while a consumer drains a full buffer in 12 minutes alone. If both run simultaneously starting from empty, how many minutes until the buffer is full? End with `Final Answer: <number>`.",
            "expected_answer": "6",
        },
        {
            "task_id": "ho_math_04_roundtrip_harmonic",
            "domain": "math_logic",
            "prompt": "An uplink uploads a shard at 30 Gbps and downloads the verification shard of equal size at 60 Gbps. What is the effective average throughput in Gbps across the total bytes transferred? End with `Final Answer: <number>`.",
            "expected_answer": "40",
        },
        {
            "task_id": "ho_math_05_mod_power",
            "domain": "math_logic",
            "prompt": "What is the remainder when `9^75` is divided by `8`? End with `Final Answer: <integer>`.",
            "expected_answer": "1",
        },
        {
            "task_id": "ho_math_06_directed_pairs",
            "domain": "math_logic",
            "prompt": "In a cluster of 10 microservices, each service sends health probes to every other service (directed A->B is distinct from B->A). How many directed probe streams exist? End with `Final Answer: <integer>`.",
            "expected_answer": "90",
        },
        {
            "task_id": "ho_math_07_discount_markup",
            "domain": "math_logic",
            "prompt": "A cloud instance price is increased by 25% and later discounted by 20%. If the original price was $160/month, what is the final price in dollars? End with `Final Answer: <number>`.",
            "expected_answer": "160",
        },
        {
            "task_id": "ho_math_08_bayes_false_pos",
            "domain": "math_logic",
            "prompt": "Out of 1,000 deployments, 50 actually contain a memory leak. An automated detector flags 90% of leaky deployments (45) and falsely flags 5% of clean deployments. How many total deployments get flagged? End with `Final Answer: <integer>`.",
            "expected_answer": "92.5",
        },
        {
            "task_id": "ho_math_09_gpu_batch_tokens",
            "domain": "math_logic",
            "prompt": "A LoRA job processes 8 sequences per step, each of length 512 tokens, with gradient accumulation of 4 micro-steps per optimizer update. How many tokens are processed in 25 optimizer updates? End with `Final Answer: <integer>`.",
            "expected_answer": "409600",
        },
        {
            "task_id": "ho_math_10_pigeonhole_racks",
            "domain": "math_logic",
            "prompt": "You distribute 73 GPU servers across 8 racks. By the pigeonhole principle, at least one rack must contain at least how many servers? End with `Final Answer: <integer>`.",
            "expected_answer": "10",
        },
    ]
    # Fix ho_math_08 so 5% of 950 is an exact integer (e.g. 10% of 950 = 95 -> 45 + 95 = 140)!
    tasks[-3] = {
        "task_id": "ho_math_08_detector_flags",
        "domain": "math_logic",
        "prompt": "Out of 1,000 deployments, 50 actually contain a memory leak. A detector flags 90% of leaky deployments and falsely flags 10% of clean deployments. How many total deployments get flagged? End with `Final Answer: <integer>`.",
        "expected_answer": "140",
    }
    return tasks


def main() -> None:
    os.makedirs("examples", exist_ok=True)
    tr = build_train_24()
    ho = build_heldout_40()
    with open("examples/ablation_v02_train_24.jsonl", "w", encoding="utf-8") as f:
        for row in tr:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open("examples/ablation_v02_heldout_40.jsonl", "w", encoding="utf-8") as f:
        for row in ho:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(tr)} training tasks and {len(ho)} disjoint unseen held-out tasks.")


if __name__ == "__main__":
    main()
