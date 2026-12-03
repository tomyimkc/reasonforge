#!/usr/bin/env python3
"""Generate Multi-Hop Compositional Benchmark `v0.3` (16 Train + 32 Disjoint Unseen Held-Out).

Unlike v0.2's single-hop copy tasks, every task in v0.3 requires 2-4 compositional reasoning
hops (multi-invariant stateful Python, multi-condition SQL LEFT JOIN/HAVING/CASE traps,
constraint-computed MCP JSON tool arguments, and multi-step combinatorics/rate math).
"""

from __future__ import annotations

import json
import os


def build_v03_train_16() -> list[dict[str, object]]:
    return [
        # --- 4 MULTI-HOP CODE (Train) ---
        {
            "task_id": "v3tr_code_01_tiered_billing",
            "domain": "code",
            "prompt": "Write `compute_tiered_bill(units: int) -> int`: first 100 units cost 2 each, next 200 units (101..300) cost 3 each, and any units above 300 cost 5 each. Apply a flat 10% integer-floor discount (`total * 9 // 10`) ONLY if raw total >= 800. Raise `ValueError` if `units < 0`.",
            "test_code": "assert compute_tiered_bill(0) == 0\nassert compute_tiered_bill(150) == 350\nassert compute_tiered_bill(300) == 720\nassert compute_tiered_bill(350) == 945\ntry:\n    compute_tiered_bill(-5)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "v3tr_code_02_cooldown_scheduler",
            "domain": "code",
            "prompt": "Write `accepted_timestamps(events: list[tuple[str, int]], cooldown: int) -> list[int]` processing `(key, ts)` in given order: accept an event iff `key` was never accepted before OR `ts - last_accepted_ts[key] >= cooldown`, returning accepted `ts` values in order. Raise `ValueError` if `cooldown < 0`.",
            "test_code": "assert accepted_timestamps([('a', 1), ('a', 4), ('b', 5), ('a', 6)], 5) == [1, 5, 6]\nassert accepted_timestamps([], 3) == []\ntry:\n    accepted_timestamps([('a', 1)], -1)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "v3tr_code_03_majority_strict",
            "domain": "code",
            "prompt": "Write `strict_plurality_winner(votes: list[str]) -> str | None` returning the candidate whose count is STRICTLY greater than every other candidate's count AND at least `ceil(len(votes) / 3)` (i.e. `3 * count >= len(votes)`). Return `None` on empty input, tie for first, or if top count falls below one-third.",
            "test_code": "assert strict_plurality_winner([]) is None\nassert strict_plurality_winner(['a', 'b', 'a', 'b']) is None\nassert strict_plurality_winner(['a', 'a', 'b', 'c', 'd', 'e', 'f']) is None\nassert strict_plurality_winner(['a', 'a', 'b', 'c', 'd']) == 'a'\n",
        },
        {
            "task_id": "v3tr_code_04_bounded_stack_ops",
            "domain": "code",
            "prompt": "Write `run_bounded_stack(ops: list[tuple[str, int]], cap: int) -> int`: raise `ValueError` if `cap <= 0`. Start with empty stack. `'push', x`: push `x` only if `len(stack) < cap` (else ignore). `'pop', k`: pop up to `k` top items (ignore if `k <= 0`). `'add_bottom', d`: add `d` to bottom-most element if non-empty. Return `sum(stack)` at end.",
            "test_code": "assert run_bounded_stack([('push', 3), ('push', 4), ('push', 9), ('add_bottom', 10), ('pop', 1)], 2) == 13\nassert run_bounded_stack([('pop', 5)], 2) == 0\ntry:\n    run_bounded_stack([], 0)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        # --- 4 MULTI-HOP SQL (Train) ---
        {
            "task_id": "v3tr_sql_01_net_settled_vip",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(cust_id, name, net_settled)` for ALL `customers(cust_id, name, tier)` where `tier = 'vip'`, left-joining `txns(tx_id, cust_id, settled, kind, amt)` and summing `+amt` when `settled=1 AND kind='charge'` and `-amt` when `settled=1 AND kind='refund'` (`0` if none), ordered by `cust_id ASC`.",
            "test_code": "CREATE TABLE customers (cust_id INT PRIMARY KEY, name TEXT, tier TEXT);\nCREATE TABLE txns (tx_id INT PRIMARY KEY, cust_id INT, settled INT, kind TEXT, amt INT);\nINSERT INTO customers VALUES (1, 'A', 'vip'), (2, 'B', 'free'), (3, 'C', 'vip');\nINSERT INTO txns VALUES (1, 1, 1, 'charge', 100), (2, 1, 1, 'refund', 30), (3, 1, 0, 'charge', 500), (4, 2, 1, 'charge', 200);\n",
            "reference_solution": "SELECT c.cust_id, c.name, COALESCE(SUM(CASE WHEN t.settled = 1 AND t.kind = 'charge' THEN t.amt WHEN t.settled = 1 AND t.kind = 'refund' THEN -t.amt ELSE 0 END), 0) AS net_settled FROM customers c LEFT JOIN txns t ON c.cust_id = t.cust_id WHERE c.tier = 'vip' GROUP BY c.cust_id, c.name ORDER BY c.cust_id ASC;",
        },
        {
            "task_id": "v3tr_sql_02_service_slo_ratio",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(svc_id, svc_name, bad_prod_reqs)` for ALL `services(svc_id, svc_name)` joined with `requests(req_id, svc_id, env, status, latency_ms)` counting ONLY rows where `env = 'prod' AND (status >= 500 OR latency_ms > 1000)` (`0` otherwise), ordered by `svc_id ASC`.",
            "test_code": "CREATE TABLE services (svc_id INT PRIMARY KEY, svc_name TEXT);\nCREATE TABLE requests (req_id INT PRIMARY KEY, svc_id INT, env TEXT, status INT, latency_ms INT);\nINSERT INTO services VALUES (1, 'auth'), (2, 'pay');\nINSERT INTO requests VALUES (1, 1, 'prod', 200, 1200), (2, 1, 'staging', 503, 2000), (3, 1, 'prod', 502, 50);\n",
            "reference_solution": "SELECT s.svc_id, s.svc_name, COALESCE(SUM(CASE WHEN r.env = 'prod' AND (r.status >= 500 OR r.latency_ms > 1000) THEN 1 ELSE 0 END), 0) AS bad_prod_reqs FROM services s LEFT JOIN requests r ON s.svc_id = r.svc_id GROUP BY s.svc_id, s.svc_name ORDER BY s.svc_id ASC;",
        },
        {
            "task_id": "v3tr_sql_03_team_billable_overtime",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(team_id, team_name, overtime_hrs)` for ALL `teams(team_id, team_name)` joined with `shifts(shift_id, team_id, approved, hrs)` summing `(hrs - 8)` ONLY for rows where `approved = 1 AND hrs > 8` (`0` otherwise), ordered by `team_id ASC`.",
            "test_code": "CREATE TABLE teams (team_id INT PRIMARY KEY, team_name TEXT);\nCREATE TABLE shifts (shift_id INT PRIMARY KEY, team_id INT, approved INT, hrs INT);\nINSERT INTO teams VALUES (1, 'Infra'), (2, 'Data');\nINSERT INTO shifts VALUES (1, 1, 1, 11), (2, 1, 1, 6), (3, 1, 0, 14);\n",
            "reference_solution": "SELECT t.team_id, t.team_name, COALESCE(SUM(CASE WHEN s.approved = 1 AND s.hrs > 8 THEN s.hrs - 8 ELSE 0 END), 0) AS overtime_hrs FROM teams t LEFT JOIN shifts s ON t.team_id = s.team_id GROUP BY t.team_id, t.team_name ORDER BY t.team_id ASC;",
        },
        {
            "task_id": "v3tr_sql_04_product_net_margin",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(prod_id, sku, profit)` for ALL `products(prod_id, sku, unit_cost)` joined with `orders(ord_id, prod_id, cancelled, qty, unit_price)` summing `qty * (unit_price - unit_cost)` ONLY where `cancelled = 0` (`0` if no non-cancelled orders), ordered by `prod_id ASC`.",
            "test_code": "CREATE TABLE products (prod_id INT PRIMARY KEY, sku TEXT, unit_cost INT);\nCREATE TABLE orders (ord_id INT PRIMARY KEY, prod_id INT, cancelled INT, qty INT, unit_price INT);\nINSERT INTO products VALUES (1, 'P1', 30), (2, 'P2', 50);\nINSERT INTO orders VALUES (1, 1, 0, 4, 45), (2, 1, 1, 10, 90);\n",
            "reference_solution": "SELECT p.prod_id, p.sku, COALESCE(SUM(CASE WHEN o.cancelled = 0 THEN o.qty * (o.unit_price - p.unit_cost) ELSE 0 END), 0) AS profit FROM products p LEFT JOIN orders o ON p.prod_id = o.prod_id GROUP BY p.prod_id, p.sku ORDER BY p.prod_id ASC;",
        },
        # --- 4 CONSTRAINT-COMPUTED MCP TOOL CALLS (Train) ---
        {
            "task_id": "v3tr_mcp_01_shard_calc",
            "domain": "tool_mcp",
            "prompt": "A cluster has 18 nodes, each with 64 GB RAM. Reserve 25% of each node's RAM for OS overhead, and divide total usable cluster RAM into 48 GB shards. Output ONLY raw JSON `{\"name\": \"allocate_cache_shards\", \"arguments\": {...}}` with integer `usable_gb_per_node`, integer `total_shards`, and boolean `ha_enabled` (`true` iff `total_shards >= 16`). No extra keys.",
            "expected_schema": {
                "name": "allocate_cache_shards",
                "required_arguments": ["usable_gb_per_node", "total_shards", "ha_enabled"],
                "exact_arguments": {"usable_gb_per_node": 48, "total_shards": 18, "ha_enabled": True},
                "allowed_arguments": ["usable_gb_per_node", "total_shards", "ha_enabled"],
            },
        },
        {
            "task_id": "v3tr_mcp_02_canary_concurrency",
            "domain": "tool_mcp",
            "prompt": "Peak traffic is 2,400 RPS. Route 15% of peak traffic to canary pods, where each canary pod handles at most 45 RPS (round pod count UP to nearest integer). Output ONLY raw JSON `{\"name\": \"scale_canary_fleet\", \"arguments\": {...}}` with integer `canary_rps`, integer `min_pods`, and boolean `require_approval` (`true` iff `min_pods > 10`). No extra keys.",
            "expected_schema": {
                "name": "scale_canary_fleet",
                "required_arguments": ["canary_rps", "min_pods", "require_approval"],
                "exact_arguments": {"canary_rps": 360, "min_pods": 8, "require_approval": False},
                "allowed_arguments": ["canary_rps", "min_pods", "require_approval"],
            },
        },
        {
            "task_id": "v3tr_mcp_03_backup_storage",
            "domain": "tool_mcp",
            "prompt": "A 400 GB database takes 1 full backup per week (compressed to 50% size) plus 6 daily incremental backups per week (each 10% of raw DB size). Compute storage in GB for 4 weeks. Output ONLY raw JSON `{\"name\": \"provision_backup_bucket\", \"arguments\": {...}}` with integer `weekly_gb`, integer `four_week_gb`, and `tier` (`\"glacier\"` if `four_week_gb >= 1500` else `\"standard\"`). No extra keys.",
            "expected_schema": {
                "name": "provision_backup_bucket",
                "required_arguments": ["weekly_gb", "four_week_gb", "tier"],
                "exact_arguments": {"weekly_gb": 440, "four_week_gb": 1760, "tier": "glacier"},
                "allowed_arguments": ["weekly_gb", "four_week_gb", "tier"],
            },
        },
        {
            "task_id": "v3tr_mcp_04_token_budget",
            "domain": "tool_mcp",
            "prompt": "Context window is 32,768 tokens. System prompt uses 2,768 tokens, 4 retrieved docs use 3,500 tokens each, and we reserve 4,000 tokens for output. Output ONLY raw JSON `{\"name\": \"set_turn_budget\", \"arguments\": {...}}` with integer `used_input_tokens`, integer `remaining_history_tokens`, and boolean `truncate_needed` (`true` iff `remaining_history_tokens < 10000`). No extra keys.",
            "expected_schema": {
                "name": "set_turn_budget",
                "required_arguments": ["used_input_tokens", "remaining_history_tokens", "truncate_needed"],
                "exact_arguments": {"used_input_tokens": 16768, "remaining_history_tokens": 12000, "truncate_needed": False},
                "allowed_arguments": ["used_input_tokens", "remaining_history_tokens", "truncate_needed"],
            },
        },
        # --- 4 MULTI-HOP MATH (Train) ---
        {
            "task_id": "v3tr_math_01_three_stage_pipe",
            "domain": "math_logic",
            "prompt": "A dataset has 2,000 rows. Stage 1 drops 15% as malformed. Stage 2 deduplicates 20% of the remaining rows. Stage 3 splits the surviving rows 85% train / 15% eval. How many rows land in the train split? End with `Final Answer: <integer>`.",
            "expected_answer": "1156",
        },
        {
            "task_id": "v3tr_math_02_Bayes_defect",
            "domain": "math_logic",
            "prompt": "Factory Line A makes 600 chips (3% defective) and Line B makes 400 chips (8% defective). All defective chips are reworked at $15 each, and 10% of reworked chips still fail and incur an extra $50 scrap fee. What is the total rework + scrap cost in dollars? End with `Final Answer: <integer>`.",
            "expected_answer": "1000",
        },
        {
            "task_id": "v3tr_math_03_collab_pause",
            "domain": "math_logic",
            "prompt": "Node A can index a corpus in 10 hours alone; Node B can index it in 15 hours alone. Both run together for 3 hours, then Node A goes offline and Node B finishes the rest alone. How many TOTAL hours did the indexing take from start to finish? End with `Final Answer: <number>`.",
            "expected_answer": "10.5",
        },
        {
            "task_id": "v3tr_math_04_committee_excl",
            "domain": "math_logic",
            "prompt": "From 6 backend engineers and 4 ML engineers, how many ways can we form a 4-person on-call squad containing AT LEAST 2 ML engineers? End with `Final Answer: <integer>`.",
            "expected_answer": "115",
        },
    ]


def build_v03_heldout_32() -> list[dict[str, object]]:
    return [
        # === 8 UNSEEN MULTI-HOP CODE ===
        {
            "task_id": "v3ho_code_01_prog_tax",
            "domain": "code",
            "prompt": "Write `net_payout(gross: int) -> int`: first 500 taxed at 0%, next 1000 (501..1500) taxed at 10% (`(amt * 10) // 100`), and any amount above 1500 taxed at 25% (`(amt * 25) // 100`). Add a flat `+50` low-earner credit to net payout ONLY if `0 < gross <= 400`. Raise `ValueError` if `gross < 0`.",
            "test_code": "assert net_payout(0) == 0\nassert net_payout(300) == 350\nassert net_payout(1000) == 950\nassert net_payout(2300) == 2000\ntry:\n    net_payout(-1)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "v3ho_code_02_token_bucket_sim",
            "domain": "code",
            "prompt": "Write `simulate_bucket(arrivals: list[tuple[int, int]], rate: int, burst: int) -> int`: raise `ValueError` if `rate <= 0` or `burst <= 0`. Bucket starts full (`burst` tokens) at `t = 0`. For each `(t, cost)` sorted by non-decreasing `t`: refill `rate * (t - prev_t)` tokens capped at `burst`; if `tokens >= cost`, subtract `cost` and increment accepted count (else drop request without spending tokens). Return accepted count.",
            "test_code": "assert simulate_bucket([(0, 6), (2, 6), (3, 5)], 2, 10) == 2\nassert simulate_bucket([], 5, 10) == 0\ntry:\n    simulate_bucket([(1, 1)], 0, 5)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "v3ho_code_03_streak_bonus_score",
            "domain": "code",
            "prompt": "Write `score_answers(correct: list[bool]) -> int`: each `True` awards `10 * streak` points where `streak` is the consecutive `True` count up to that position, CAPPED at `streak = 4` (so 4th, 5th, ... consecutive `True` each give 40). Each `False` resets `streak` to 0 and subtracts 5 points, but total score can NEVER drop below `0` at any step.",
            "test_code": "assert score_answers([False, False]) == 0\nassert score_answers([True, True, False, True]) == 35\nassert score_answers([True]*6) == 180\n",
        },
        {
            "task_id": "v3ho_code_04_quorum_quorum_check",
            "domain": "code",
            "prompt": "Write `quorum_passed(ballots: dict[str, str], weights: dict[str, int]) -> bool`: valid choices in `ballots` are `'yes'`, `'no'`, `'abstain'` (ignore voters not in `weights` or with non-positive weight). Proposal passes iff: (1) total weight of participating voters (`yes`+`no`+`abstain`) is at least HALF of sum of all positive weights in `weights`, AND (2) `'yes'` weight is STRICTLY greater than `2 * 'no'` weight.",
            "test_code": "assert quorum_passed({'a': 'yes', 'b': 'no'}, {'a': 5, 'b': 2, 'c': 5}) is True\nassert quorum_passed({'a': 'yes', 'b': 'no'}, {'a': 4, 'b': 2, 'c': 2}) is False\nassert quorum_passed({'a': 'yes'}, {'a': 3, 'b': 10}) is False\n",
        },
        {
            "task_id": "v3ho_code_05_compress_deltas_rle",
            "domain": "code",
            "prompt": "Write `delta_rle(seq: list[int]) -> list[tuple[int, int]]`: return `[]` if `len(seq) < 2`. Otherwise compute consecutive differences `seq[i+1] - seq[i]` and run-length encode consecutive identical differences as `(diff, run_length)`.",
            "test_code": "assert delta_rle([]) == []\nassert delta_rle([10]) == []\nassert delta_rle([2, 5, 8, 11, 10, 9]) == [(3, 3), (-1, 2)]\n",
        },
        {
            "task_id": "v3ho_code_06_SLA_downtime_merge",
            "domain": "code",
            "prompt": "Write `billable_outage_minutes(outages: list[tuple[int, int]], maint: tuple[int, int]) -> int`: merge any overlapping `[start, end)` outage intervals (`start < end`), subtract any overlap with maintenance window `[m_start, m_end)`, and return total remaining minutes (`0` if none).",
            "test_code": "assert billable_outage_minutes([(10, 30), (20, 40)], (25, 35)) == 20\nassert billable_outage_minutes([(10, 20)], (5, 25)) == 0\nassert billable_outage_minutes([], (0, 10)) == 0\n",
        },
        {
            "task_id": "v3ho_code_07_lru_evict_count",
            "domain": "code",
            "prompt": "Write `count_lru_evictions(keys: list[str], cap: int) -> int`: raise `ValueError` if `cap <= 0`. Simulate an initially empty LRU cache of capacity `cap`. Accessing an existing key refreshes its recency without eviction; inserting a missing key when cache is full evicts the least-recently-used key and increments eviction count by 1. Return total evictions.",
            "test_code": "assert count_lru_evictions(['a', 'b', 'a', 'c', 'b'], 2) == 2\nassert count_lru_evictions(['a', 'a', 'b'], 2) == 0\ntry:\n    count_lru_evictions(['a'], 0)\n    assert False\nexcept ValueError:\n    pass\n",
        },
        {
            "task_id": "v3ho_code_08_pareto_frontier_2d",
            "domain": "code",
            "prompt": "Write `pareto_optimal(pts: list[tuple[int, int]]) -> list[tuple[int, int]]`: a point `(x, y)` is dominated iff another point `(x2, y2)` satisfies `x2 >= x and y2 >= y and (x2 > x or y2 > y)`. Return deduplicated non-dominated points sorted by ascending `x`.",
            "test_code": "assert pareto_optimal([(1, 5), (2, 3), (2, 4), (4, 1), (1, 5)]) == [(1, 5), (2, 4), (4, 1)]\nassert pareto_optimal([]) == []\n",
        },
        # === 8 UNSEEN MULTI-HOP SQL ===
        {
            "task_id": "v3ho_sql_01_enterprise_net_arr",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(acct_id, name, net_arr)` for ALL `accounts(acct_id, name, segment)` with `segment = 'enterprise'`, left-joining `contracts(cid, acct_id, signed, kind, arr)` summing `+arr` when `signed=1 AND kind='new'` and `-arr` when `signed=1 AND kind='churn'` (`0` otherwise), ordered by `acct_id ASC`.",
            "test_code": "CREATE TABLE accounts (acct_id INT PRIMARY KEY, name TEXT, segment TEXT);\nCREATE TABLE contracts (cid INT PRIMARY KEY, acct_id INT, signed INT, kind TEXT, arr INT);\nINSERT INTO accounts VALUES (1, 'Acme', 'enterprise'), (2, 'Startup', 'smb'), (3, 'Globex', 'enterprise');\nINSERT INTO contracts VALUES (1, 1, 1, 'new', 500), (2, 1, 1, 'churn', 120), (3, 1, 0, 'new', 900), (4, 2, 1, 'new', 300);\n",
            "reference_solution": "SELECT a.acct_id, a.name, COALESCE(SUM(CASE WHEN c.signed = 1 AND c.kind = 'new' THEN c.arr WHEN c.signed = 1 AND c.kind = 'churn' THEN -c.arr ELSE 0 END), 0) AS net_arr FROM accounts a LEFT JOIN contracts c ON a.acct_id = c.acct_id WHERE a.segment = 'enterprise' GROUP BY a.acct_id, a.name ORDER BY a.acct_id ASC;",
        },
        {
            "task_id": "v3ho_sql_02_region_severe_incidents",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(reg_id, reg_name, sev_count)` for ALL `regions(reg_id, reg_name)` left-joining `incidents(inc_id, reg_id, is_drill, sev, dur_min)` counting rows where `is_drill = 0 AND (sev = 1 OR dur_min >= 60)` (`0` otherwise), ordered by `reg_id ASC`.",
            "test_code": "CREATE TABLE regions (reg_id INT PRIMARY KEY, reg_name TEXT);\nCREATE TABLE incidents (inc_id INT PRIMARY KEY, reg_id INT, is_drill INT, sev INT, dur_min INT);\nINSERT INTO regions VALUES (1, 'us-east'), (2, 'eu-west');\nINSERT INTO incidents VALUES (1, 1, 0, 2, 75), (2, 1, 1, 1, 120), (3, 1, 0, 1, 10);\n",
            "reference_solution": "SELECT r.reg_id, r.reg_name, COALESCE(SUM(CASE WHEN i.is_drill = 0 AND (i.sev = 1 OR i.dur_min >= 60) THEN 1 ELSE 0 END), 0) AS sev_count FROM regions r LEFT JOIN incidents i ON r.reg_id = i.reg_id GROUP BY r.reg_id, r.reg_name ORDER BY r.reg_id ASC;",
        },
        {
            "task_id": "v3ho_sql_03_vendor_late_penalty",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(vid, vname, penalty)` for ALL `vendors(vid, vname)` left-joining `shipments(sid, vid, waived, days_late)` summing `(days_late - 3) * 100` ONLY where `waived = 0 AND days_late > 3` (`0` otherwise), ordered by `vid ASC`.",
            "test_code": "CREATE TABLE vendors (vid INT PRIMARY KEY, vname TEXT);\nCREATE TABLE shipments (sid INT PRIMARY KEY, vid INT, waived INT, days_late INT);\nINSERT INTO vendors VALUES (1, 'V1'), (2, 'V2');\nINSERT INTO shipments VALUES (1, 1, 0, 6), (2, 1, 0, 2), (3, 1, 1, 10);\n",
            "reference_solution": "SELECT v.vid, v.vname, COALESCE(SUM(CASE WHEN s.waived = 0 AND s.days_late > 3 THEN (s.days_late - 3) * 100 ELSE 0 END), 0) AS penalty FROM vendors v LEFT JOIN shipments s ON v.vid = s.vid GROUP BY v.vid, v.vname ORDER BY v.vid ASC;",
        },
        {
            "task_id": "v3ho_sql_04_sku_gross_profit",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(item_id, name, gross_profit)` for ALL `items(item_id, name, cost)` left-joining `line_items(lid, item_id, refunded, units, sell_price)` summing `units * (sell_price - cost)` ONLY where `refunded = 0` (`0` otherwise), ordered by `item_id ASC`.",
            "test_code": "CREATE TABLE items (item_id INT PRIMARY KEY, name TEXT, cost INT);\nCREATE TABLE line_items (lid INT PRIMARY KEY, item_id INT, refunded INT, units INT, sell_price INT);\nINSERT INTO items VALUES (1, 'GPU', 1000), (2, 'NIC', 200);\nINSERT INTO line_items VALUES (1, 1, 0, 3, 1400), (2, 1, 1, 5, 1500);\n",
            "reference_solution": "SELECT i.item_id, i.name, COALESCE(SUM(CASE WHEN l.refunded = 0 THEN l.units * (l.sell_price - i.cost) ELSE 0 END), 0) AS gross_profit FROM items i LEFT JOIN line_items l ON i.item_id = l.item_id GROUP BY i.item_id, i.name ORDER BY i.item_id ASC;",
        },
        {
            "task_id": "v3ho_sql_05_student_honors_credits",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(sid, sname, honors_credits)` for ALL `students(sid, sname, active)` with `active = 1`, left-joining `enrollments(eid, sid, grade_pts, credits)` summing `credits` ONLY where `grade_pts >= 3.7` (`0` otherwise), ordered by `sid ASC`.",
            "test_code": "CREATE TABLE students (sid INT PRIMARY KEY, sname TEXT, active INT);\nCREATE TABLE enrollments (eid INT PRIMARY KEY, sid INT, grade_pts REAL, credits INT);\nINSERT INTO students VALUES (1, 'Ann', 1), (2, 'Ben', 0), (3, 'Cal', 1);\nINSERT INTO enrollments VALUES (1, 1, 3.9, 4), (2, 1, 3.2, 3), (3, 2, 4.0, 4);\n",
            "reference_solution": "SELECT s.sid, s.sname, COALESCE(SUM(CASE WHEN e.grade_pts >= 3.7 THEN e.credits ELSE 0 END), 0) AS honors_credits FROM students s LEFT JOIN enrollments e ON s.sid = e.sid WHERE s.active = 1 GROUP BY s.sid, s.sname ORDER BY s.sid ASC;",
        },
        {
            "task_id": "v3ho_sql_06_pool_idle_waste",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(pool_id, label, wasted_gpu_hrs)` for ALL `pools(pool_id, label)` left-joining `leases(lid, pool_id, preemptible, alloc_hrs, used_hrs)` summing `(alloc_hrs - used_hrs)` ONLY where `preemptible = 0 AND alloc_hrs > used_hrs` (`0` otherwise), ordered by `pool_id ASC`.",
            "test_code": "CREATE TABLE pools (pool_id INT PRIMARY KEY, label TEXT);\nCREATE TABLE leases (lid INT PRIMARY KEY, pool_id INT, preemptible INT, alloc_hrs INT, used_hrs INT);\nINSERT INTO pools VALUES (1, 'train'), (2, 'eval');\nINSERT INTO leases VALUES (1, 1, 0, 10, 4), (2, 1, 1, 20, 2), (3, 1, 0, 5, 5);\n",
            "reference_solution": "SELECT p.pool_id, p.label, COALESCE(SUM(CASE WHEN l.preemptible = 0 AND l.alloc_hrs > l.used_hrs THEN l.alloc_hrs - l.used_hrs ELSE 0 END), 0) AS wasted_gpu_hrs FROM pools p LEFT JOIN leases l ON p.pool_id = l.pool_id GROUP BY p.pool_id, p.label ORDER BY p.pool_id ASC;",
        },
        {
            "task_id": "v3ho_sql_07_branch_net_cash",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(bid, city, net_cash)` for ALL `branches(bid, city)` left-joining `vault_ops(op_id, bid, verified, op, val)` summing `+val` when `verified=1 AND op='deposit'` and `-val` when `verified=1 AND op='withdraw'` (`0` otherwise), ordered by `bid ASC`.",
            "test_code": "CREATE TABLE branches (bid INT PRIMARY KEY, city TEXT);\nCREATE TABLE vault_ops (op_id INT PRIMARY KEY, bid INT, verified INT, op TEXT, val INT);\nINSERT INTO branches VALUES (1, 'HK'), (2, 'TP');\nINSERT INTO vault_ops VALUES (1, 1, 1, 'deposit', 500), (2, 1, 1, 'withdraw', 180), (3, 1, 0, 'withdraw', 400);\n",
            "reference_solution": "SELECT b.bid, b.city, COALESCE(SUM(CASE WHEN v.verified = 1 AND v.op = 'deposit' THEN v.val WHEN v.verified = 1 AND v.op = 'withdraw' THEN -v.val ELSE 0 END), 0) AS net_cash FROM branches b LEFT JOIN vault_ops v ON b.bid = v.bid GROUP BY b.bid, b.city ORDER BY b.bid ASC;",
        },
        {
            "task_id": "v3ho_sql_08_pipeline_flaky_runs",
            "domain": "sql_data",
            "prompt": "Write ONLY a SQLite `SELECT` query in ```sql returning `(pipe_id, name, flaky_builds)` for ALL `pipelines(pipe_id, name)` left-joining `builds(b_id, pipe_id, branch, retries, passed)` counting builds on `branch = 'main'` where `passed = 1 AND retries >= 2` (`0` otherwise), ordered by `pipe_id ASC`.",
            "test_code": "CREATE TABLE pipelines (pipe_id INT PRIMARY KEY, name TEXT);\nCREATE TABLE builds (b_id INT PRIMARY KEY, pipe_id INT, branch TEXT, retries INT, passed INT);\nINSERT INTO pipelines VALUES (1, 'core-ci'), (2, 'docs-ci');\nINSERT INTO builds VALUES (1, 1, 'main', 2, 1), (2, 1, 'dev', 3, 1), (3, 1, 'main', 3, 0);\n",
            "reference_solution": "SELECT p.pipe_id, p.name, COALESCE(SUM(CASE WHEN b.branch = 'main' AND b.passed = 1 AND b.retries >= 2 THEN 1 ELSE 0 END), 0) AS flaky_builds FROM pipelines p LEFT JOIN builds b ON p.pipe_id = b.pipe_id GROUP BY p.pipe_id, p.name ORDER BY p.pipe_id ASC;",
        },
        # === 8 UNSEEN CONSTRAINT-COMPUTED MCP TOOL CALLS ===
        {
            "task_id": "v3ho_mcp_01_kv_pool_calc",
            "domain": "tool_mcp",
            "prompt": "A rack has 12 GPUs of 80 GB VRAM each. Model weights take 20 GB on each GPU, and 10% of total 80 GB per GPU is reserved for activations. Divide total remaining VRAM across all 12 GPUs into 16 GB KV-cache blocks. Output ONLY raw JSON `{\"name\": \"init_kv_pool\", \"arguments\": {...}}` with integer `kv_gb_per_gpu`, integer `total_blocks`, and boolean `paged_attn` (`true` iff `total_blocks >= 40`). No extra keys.",
            "expected_schema": {
                "name": "init_kv_pool",
                "required_arguments": ["kv_gb_per_gpu", "total_blocks", "paged_attn"],
                "exact_arguments": {"kv_gb_per_gpu": 52, "total_blocks": 39, "paged_attn": False},
                "allowed_arguments": ["kv_gb_per_gpu", "total_blocks", "paged_attn"],
            },
        },
        {
            "task_id": "v3ho_mcp_02_autoscaler_calc",
            "domain": "tool_mcp",
            "prompt": "Incoming queue receives 3,600 jobs/hour. Each worker processes 15 jobs/minute. Add a 25% safety buffer to required workers (round UP to integer if fractional). Output ONLY raw JSON `{\"name\": \"set_worker_autoscale\", \"arguments\": {...}}` with integer `base_workers`, integer `buffered_workers`, and boolean `multi_az` (`true` iff `buffered_workers >= 5`). No extra keys.",
            "expected_schema": {
                "name": "set_worker_autoscale",
                "required_arguments": ["base_workers", "buffered_workers", "multi_az"],
                "exact_arguments": {"base_workers": 4, "buffered_workers": 5, "multi_az": True},
                "allowed_arguments": ["base_workers", "buffered_workers", "multi_az"],
            },
        },
        {
            "task_id": "v3ho_mcp_03_log_retention_calc",
            "domain": "tool_mcp",
            "prompt": "50 services each emit 4 GB of raw logs/day. Gzip shrinks raw logs by 75% (to 25% of raw size). Compute compressed GB for 30 days. Output ONLY raw JSON `{\"name\": \"configure_log_lifecycle\", \"arguments\": {...}}` with integer `daily_compressed_gb`, integer `thirty_day_gb`, and `storage_class` (`\"cold\"` if `thirty_day_gb > 1200` else `\"hot\"`). No extra keys.",
            "expected_schema": {
                "name": "configure_log_lifecycle",
                "required_arguments": ["daily_compressed_gb", "thirty_day_gb", "storage_class"],
                "exact_arguments": {"daily_compressed_gb": 50, "thirty_day_gb": 1500, "storage_class": "cold"},
                "allowed_arguments": ["daily_compressed_gb", "thirty_day_gb", "storage_class"],
            },
        },
        {
            "task_id": "v3ho_mcp_04_lora_vram_budget",
            "domain": "tool_mcp",
            "prompt": "A 48 GB Mac loads an 8 GB quantized model, 3 GB LoRA optimizer state, and 2 GB Metal workspace. Each batch item uses 7 GB of activation memory. Compute `free_for_activations_gb` and maximum integer `max_batch_size` fitting in free memory. Output ONLY raw JSON `{\"name\": \"launch_mlx_job\", \"arguments\": {...}}` with integer `free_for_activations_gb`, integer `max_batch_size`, and boolean `grad_checkpoint` (`true` iff `max_batch_size < 6`). No extra keys.",
            "expected_schema": {
                "name": "launch_mlx_job",
                "required_arguments": ["free_for_activations_gb", "max_batch_size", "grad_checkpoint"],
                "exact_arguments": {"free_for_activations_gb": 35, "max_batch_size": 5, "grad_checkpoint": True},
                "allowed_arguments": ["free_for_activations_gb", "max_batch_size", "grad_checkpoint"],
            },
        },
        {
            "task_id": "v3ho_mcp_05_stripe_net_fee",
            "domain": "tool_mcp",
            "prompt": "An order of $200.00 (20,000 cents) pays a processor fee of 3% plus 30 cents, and platform commission of 5% of gross order. Compute `total_fee_cents` and `merchant_payout_cents`. Output ONLY raw JSON `{\"name\": \"settle_split_payment\", \"arguments\": {...}}` with integer `total_fee_cents`, integer `merchant_payout_cents`, and boolean `instant_eligible` (`true` iff `merchant_payout_cents >= 18000`). No extra keys.",
            "expected_schema": {
                "name": "settle_split_payment",
                "required_arguments": ["total_fee_cents", "merchant_payout_cents", "instant_eligible"],
                "exact_arguments": {"total_fee_cents": 1630, "merchant_payout_cents": 18370, "instant_eligible": True},
                "allowed_arguments": ["total_fee_cents", "merchant_payout_cents", "instant_eligible"],
            },
        },
        {
            "task_id": "v3ho_mcp_06_replication_bandwidth",
            "domain": "tool_mcp",
            "prompt": "Primary DB writes 40 MB/s. It replicates synchronously to 2 local standbys and asynchronously (after 50% WAL compression) to 3 cross-region replicas. Compute total outbound `egress_mbps_bytes` (in MB/s). Output ONLY raw JSON `{\"name\": \"reserve_nic_qos\", \"arguments\": {...}}` with integer `local_mb_s`, integer `remote_mb_s`, integer `total_mb_s`, and boolean `ten_gig_required` (`true` iff `total_mb_s > 125`). No extra keys.",
            "expected_schema": {
                "name": "reserve_nic_qos",
                "required_arguments": ["local_mb_s", "remote_mb_s", "total_mb_s", "ten_gig_required"],
                "exact_arguments": {"local_mb_s": 80, "remote_mb_s": 60, "total_mb_s": 140, "ten_gig_required": True},
                "allowed_arguments": ["local_mb_s", "remote_mb_s", "total_mb_s", "ten_gig_required"],
            },
        },
        {
            "task_id": "v3ho_mcp_07_sla_error_budget",
            "domain": "tool_mcp",
            "prompt": "A 30-day month has 43,200 minutes. For a 99.9% uptime SLA, compute total allowed downtime minutes (`allowed_min`). If 28 minutes were already lost in week 1, compute `remaining_min`. Output ONLY raw JSON `{\"name\": \"update_burn_policy\", \"arguments\": {...}}` with float `allowed_min`, float `remaining_min`, and boolean `freeze_deploys` (`true` iff `remaining_min < 20.0`). No extra keys.",
            "expected_schema": {
                "name": "update_burn_policy",
                "required_arguments": ["allowed_min", "remaining_min", "freeze_deploys"],
                "exact_arguments": {"allowed_min": 43.2, "remaining_min": 15.2, "freeze_deploys": True},
                "allowed_arguments": ["allowed_min", "remaining_min", "freeze_deploys"],
            },
        },
        {
            "task_id": "v3ho_mcp_08_raid_usable_tb",
            "domain": "tool_mcp",
            "prompt": "An enclosure holds 10 NVMe drives of 8 TB each. 2 drives are dedicated hot spares, and the remaining 8 drives form a RAID-6 array (which uses 2 drives' worth of capacity for dual parity). Reserve 10% of usable RAID capacity for filesystem slop. Output ONLY raw JSON `{\"name\": \"format_storage_pool\", \"arguments\": {...}}` with integer `raw_raid_tb`, float `net_usable_tb`, and boolean `dedup_on` (`true` iff `net_usable_tb < 45.0`). No extra keys.",
            "expected_schema": {
                "name": "format_storage_pool",
                "required_arguments": ["raw_raid_tb", "net_usable_tb", "dedup_on"],
                "exact_arguments": {"raw_raid_tb": 48, "net_usable_tb": 43.2, "dedup_on": True},
                "allowed_arguments": ["raw_raid_tb", "net_usable_tb", "dedup_on"],
            },
        },
        # === 8 UNSEEN MULTI-HOP MATH ===
        {
            "task_id": "v3ho_math_01_funnel_cascade",
            "domain": "math_logic",
            "prompt": "A crawler fetches 5,000 pages. 20% are rejected as non-English. Of the English pages, 25% fail quality filtering. Of the survivors, 10% are held out for validation and 90% enter pretraining. How many pages enter pretraining? End with `Final Answer: <integer>`.",
            "expected_answer": "2700",
        },
        {
            "task_id": "v3ho_math_02_two_tier_penalty",
            "domain": "math_logic",
            "prompt": "Cluster A runs 500 jobs (4% fail) and Cluster B runs 300 jobs (10% fail). Every failed job costs $8 to retry once; 20% of retried jobs fail a second time and incur an additional $35 escalation cost. What is the total retry + escalation cost in dollars? End with `Final Answer: <integer>`.",
            "expected_answer": "750",
        },
        {
            "task_id": "v3ho_math_03_joint_drain_stop",
            "domain": "math_logic",
            "prompt": "Compactor X compacts a table in 12 hours alone; Compactor Y compacts it in 6 hours alone. Both run together for 2 hours, then Compactor Y stops and Compactor X finishes the remaining work alone. How many TOTAL hours did the compaction take from start to finish? End with `Final Answer: <number>`.",
            "expected_answer": "8",
        },
        {
            "task_id": "v3ho_math_04_panel_at_least_two",
            "domain": "math_logic",
            "prompt": "From 5 security reviewers and 5 systems reviewers, how many ways can we choose a 4-reviewer panel containing AT LEAST 2 security reviewers AND AT LEAST 1 systems reviewer? End with `Final Answer: <integer>`.",
            "expected_answer": "150",
        },
        {
            "task_id": "v3ho_math_05_weighted_harmonic_three",
            "domain": "math_logic",
            "prompt": "A job consists of two equal-sized data stages: Stage 1 processes 120 GB at 30 GB/min, and Stage 2 processes 120 GB at 60 GB/min, followed by a fixed 2-minute checksum step (0 GB). What is the effective throughput in GB/min over the entire 240 GB wall-clock time? End with `Final Answer: <number>`.",
            "expected_answer": "30",
        },
        {
            "task_id": "v3ho_math_06_inclusion_three_tools",
            "domain": "math_logic",
            "prompt": "In a team of 100 engineers, 60 use PyTorch, 50 use JAX, 30 use MLX, 20 use both PyTorch and JAX, 15 use both JAX and MLX, 10 use both PyTorch and MLX, and 5 use all three. How many engineers use NONE of the three frameworks? End with `Final Answer: <integer>`.",
            "expected_answer": "0",
        },
        {
            "task_id": "v3ho_math_07_cyclic_mod_sum",
            "domain": "math_logic",
            "prompt": "What is the remainder when `3^40 + 5^40` is divided by `4`? End with `Final Answer: <integer>`.",
            "expected_answer": "2",
        },
        {
            "task_id": "v3ho_math_08_retry_expectation",
            "domain": "math_logic",
            "prompt": "Out of 800 API calls, each independently succeeds on the 1st try with 75% probability. Calls that fail on the 1st try are retried once and succeed on the 2nd try with 80% probability (no 3rd try). How many expected total HTTP requests (initial + retries) are sent, AND if you subtract total permanently failed calls from total HTTP requests, what integer do you get? End with `Final Answer: <integer>`.",
            "expected_answer": "960",
        },
    ]


def main() -> None:
    os.makedirs("examples", exist_ok=True)
    tr = build_v03_train_16()
    ho = build_v03_heldout_32()
    with open("examples/fusion_v03_train_16.jsonl", "w", encoding="utf-8") as f:
        for r in tr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("examples/fusion_v03_heldout_32.jsonl", "w", encoding="utf-8") as f:
        for r in ho:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Generated {len(tr)} multi-hop training tasks and {len(ho)} disjoint multi-hop held-out tasks.")


if __name__ == "__main__":
    main()
