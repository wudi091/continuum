"""Tests for cross-table and scalar grouped reports through the unified query planner."""

import json

from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.mcp_server.gateway import ContinuumMCPGateway


def _plan(mode: str, **overrides) -> dict:
    base = {
        "mode": mode, "table": "", "dates": [], "order": "all", "take": 1, "offset": 0,
        "evidence": "", "summary_contains": "", "filters": [], "measure": "",
        "operands": [], "report": None, "topic": "", "clarification": "",
    }
    base.update(overrides)
    return base


def _install(client, domain, properties, **options):
    table = {"data_schema": {"type": "object", "properties": {
        key: {"type": value} if isinstance(value, str) else value for key, value in properties.items()
    }}, **options}
    client.put(f"/v1/apps/{domain}/installation", json={
        "domain": domain, "name": domain, "tables": {"entry": table},
    }).raise_for_status()


def _add(client, domain, key, data, date="2026-03-01", privacy=1):
    client.post("/v1/records", json={
        "domain": domain, "kind": "entry", "entity_id": key,
        "data": data, "privacy_level": privacy, "occurred_at": date,
    }).raise_for_status()


def test_unified_cross_table_report_links_ranking_compare_and_mcp(tmp_path):
    class Model:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            payload = json.loads(messages[-1]["content"])
            q = payload["question"]
            dates = [int(k) for k in payload["dates"]]
            if q == "2026年3月哪个项目支出最高？投入多少工时？":
                return _plan("report", dates=dates, report={
                    "group_by": "projects/entry",
                    "metrics": [
                        {"name": "支出", "table": "ledger/entry", "op": "sum", "field": "amount",
                         "where": [{"field": "direction", "op": "eq", "value": "out", "negated": False}]},
                        {"name": "工时", "table": "work/entry", "op": "sum", "field": "hours", "where": []},
                        {"name": "待办数", "table": "tasks/entry", "op": "count", "field": "",
                         "where": [{"field": "stage", "op": "eq", "value": "todo", "negated": False}]},
                    ],
                    "ratios": [], "sort_by": "支出", "sort_order": "desc", "limit": 1,
                    "having": [], "peer_filter": {"statistic": "", "metric": "", "op": ""},
                    "include_groups": [], "exclude_groups": [], "compare": "",
                })
            if q == "2026年3月各项目支出环比变化":
                return _plan("report", dates=dates, report={
                    "group_by": "projects/entry",
                    "metrics": [
                        {"name": "支出", "table": "ledger/entry", "op": "sum", "field": "amount",
                         "where": [{"field": "direction", "op": "eq", "value": "out", "negated": False}]},
                    ],
                    "ratios": [], "sort_by": "支出", "sort_order": "desc", "limit": 10,
                    "having": [], "peer_filter": {"statistic": "", "metric": "", "op": ""},
                    "include_groups": [], "exclude_groups": [], "compare": "previous_period",
                })
            if q == "各分类平均支出高于中位数的分类":
                return _plan("report", dates=[], report={
                    "group_by": "ledger/entry/category",
                    "metrics": [
                        {"name": "支出", "table": "ledger/entry", "op": "sum", "field": "amount",
                         "where": [{"field": "direction", "op": "eq", "value": "out", "negated": False}]},
                    ],
                    "ratios": [], "sort_by": "支出", "sort_order": "desc", "limit": 10,
                    "having": [], "peer_filter": {"statistic": "median", "metric": "支出", "op": "gt"},
                    "include_groups": [], "exclude_groups": [], "compare": "",
                })
            return _plan("unsupported")

    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False,
                             enable_background_worker=False, search_model=Model())
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        _install(client, "projects", {"name": "string", "aliases": "array"})
        _install(client, "ledger", {
            "project_code": "string", "category": "string", "amount": "integer",
            "direction": {"type": "string", "enum": ["in", "out"]},
        }, search_fields={"amount": {"description": "支出金额", "sum_unit": "元"}})
        _install(client, "work", {"task_id": "string", "hours": "integer"},
                 search_fields={"hours": {"description": "工时", "sum_unit": "小时"}})
        _install(client, "tasks", {"title": "string", "project": "string", "stage": "string", "code": "string"})

        _add(client, "projects", "p1", {"name": "Orion", "aliases": ["A", "shared"]}, "2024-01-01")
        _add(client, "projects", "p2", {"name": "Nova", "aliases": ["B", "shared"]}, "2024-01-01")
        for i, (code, cat, amount) in enumerate([("A", "研发", 20), ("A", "研发", 30), ("B", "运营", 41), ("shared", "通用", 100)]):
            _add(client, "ledger", f"bill{i}", {"amount": amount, "project_code": code, "category": cat, "direction": "out"})
        _add(client, "ledger", "income", {"amount": 1000, "project_code": "B", "category": "回款", "direction": "in"})
        _add(client, "ledger", "feb_p1", {"amount": 25, "project_code": "A", "category": "研发", "direction": "out"}, "2026-02-15")
        _add(client, "ledger", "feb_p2", {"amount": 41, "project_code": "B", "category": "运营", "direction": "out"}, "2026-02-15")
        for i, (name, stage) in enumerate([("Orion", "todo"), ("A", "done"), ("B", "todo")]):
            _add(client, "tasks", f"t{i}", {"project": name, "stage": stage, "title": f"Task {i}", "code": f"T{i}"})
            _add(client, "work", f"w{i}", {"task_id": f"T{i}", "hours": i + 2})

        def ask(q, headers=None, **opts):
            r = client.post("/v1/search", headers=headers, json={"query": q, "timezone": "Asia/Shanghai", **opts})
            r.raise_for_status()
            return r.json()

        # 1. Cross-table report with 2-hop link (work -> tasks -> projects) + ambiguous key handling + snapshot tie
        q1 = "2026年3月哪个项目支出最高？投入多少工时？"
        res = ask(q1)
        assert res["mode"] == "report"
        ans = res["structured"]
        assert ans["operation"] == "report" and ans["total_groups"] == 2
        assert ans["issues"] == {"ambiguous": 1}
        group, = ans["groups"]
        assert group["key"] == "p1" and group["label"] == "Orion"
        assert [m["value"] for m in group["metrics"].values()] == [50, 5, 1]
        assert "Orion" in res["answer"] and "50 元" in res["answer"] and "5 小时" in res["answer"]
        assert [s["domain"] for s in ans["query"]["metrics"]["m1"]["links"]] == ["tasks", "projects"]

        # Exact same query works via /v1/records/aggregate for drill-down details
        details = client.post("/v1/records/aggregate", json={**ans["query"], "details": {"key": "p1"}}).json()
        assert len(details["records"]) == 5

        # 2. Previous-period comparison (Orion: 25 -> 50 = +100%; Nova: 41 -> 41 = 0%)
        cmp_res = ask("2026年3月各项目支出环比变化")
        by_key = {g["key"]: g["metrics"]["m0"] for g in cmp_res["structured"]["groups"]}
        assert by_key["p1"]["change_percent"] == 100.0
        assert by_key["p2"]["change_percent"] == 0.0
        assert "环比增长 100.0%" in cmp_res["answer"]

        # 3. Scalar field grouping + median peer filter
        peer = ask("各分类平均支出高于中位数的分类")
        assert peer["structured"]["benchmark"]["population"] == 3
        assert [g["key"] for g in peer["structured"]["groups"]] == ["通用"]

        # 4. Unauthorized domain isolation: app without `tasks` cannot run a report referencing `tasks`
        limited_tok = client.post("/v1/apps", json={
            "app_id": "limited", "name": "Limited", "allowed_domains": ["ledger", "work", "projects"],
        }).json()["api_token"]
        limited = ask(q1, headers={"Authorization": "Bearer " + limited_tok})
        assert limited["structured"]["operation"] == "unresolved"

        # 5. MCP gateway executes the exact same unified report
        state = app.state.backend
        gw = ContinuumMCPGateway(vault=state.vault, index=state.index, intent_reader=state.intent_reader)
        mcp = gw.search(caller="local_trusted", query=q1, timezone_name="Asia/Shanghai")
        assert mcp["mode"] == "report" and mcp["structured"]["groups"][0]["key"] == "p1"


def test_report_fk_group_promotion_and_metric_filters(tmp_path):
    """Regression: FK group_by promotion (table/fk_field -> entity table) + ne/exists metric filters + benchmark note."""
    from continuum.retrieval.search_answer import build_answer_facts

    class _FkReportModel:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens=256):
            req = json.loads(messages[-1]["content"])
            if req.get("task") == "answer":
                # Verify Stage-3 benchmark note is present when peer_filter ran
                return None
            dates = [int(k) for k in req.get("dates", {})]
            return _plan("report", dates=dates, report={
                # Deliberately use 3-part FK path instead of projects/entry, plus `ne` and `exists` filters
                "group_by": "ledger/entry/project_code",
                "metrics": [
                    {
                        "name": "非研发支出", "table": "ledger/entry", "op": "sum", "field": "amount",
                        "where": [
                            {"field": "direction", "op": "eq", "value": "out", "negated": False},
                            {"field": "category", "op": "eq", "value": "研发", "negated": True},
                        ],
                    },
                    {
                        "name": "工时", "table": "work/entry", "op": "sum", "field": "hours",
                        "where": [{"field": "task_id", "op": "exists", "value": None, "negated": False}],
                    },
                ],
                "sort_by": "非研发支出", "sort_order": "desc",
            })

    app = create_backend_app(
        tmp_path, admin_token="tok", search_model=_FkReportModel(),
        enable_semantic_search=False, enable_background_worker=False,
    )
    with TestClient(app, headers={"Authorization": "Bearer tok"}) as client:
        _install(client, "projects", {"name": "string", "aliases": "array"})
        _install(client, "ledger", {"amount": "integer", "project_code": "string", "category": "string", "direction": "string"})
        _install(client, "tasks", {"project": "string", "stage": "string", "title": "string", "code": "string"})
        _install(client, "work", {"task_id": "string", "hours": "integer"})
        _add(client, "projects", "p1", {"name": "Orion", "aliases": ["A"]})
        _add(client, "projects", "p2", {"name": "Nova", "aliases": ["B"]})
        _add(client, "ledger", "e1", {"amount": 30, "project_code": "A", "category": "研发", "direction": "out"})
        _add(client, "ledger", "e2", {"amount": 20, "project_code": "A", "category": "差旅", "direction": "out"})
        _add(client, "ledger", "e3", {"amount": 41, "project_code": "B", "category": "运营", "direction": "out"})
        _add(client, "tasks", "t1", {"project": "A", "stage": "done", "title": "T1", "code": "T1"})
        _add(client, "tasks", "t2", {"project": "B", "stage": "todo", "title": "T2", "code": "T2"})
        _add(client, "work", "w1", {"task_id": "T1", "hours": 6})
        _add(client, "work", "w2", {"task_id": "T2", "hours": 3})

        res = client.post("/v1/search", json={"query": "2026年3月按项目统计非研发支出和工时", "timezone": "Asia/Shanghai"})
        res.raise_for_status()
        body = res.json()
        assert body["mode"] == "report"
        groups = body["structured"]["groups"]
        assert [g["label"] for g in groups] == ["Nova", "Orion"]
        assert groups[0]["metrics"]["m0"]["value"] == 41 and groups[0]["metrics"]["m1"]["value"] == 3
        assert groups[1]["metrics"]["m0"]["value"] == 20 and groups[1]["metrics"]["m1"]["value"] == 6

        facts_pkg = build_answer_facts(
            "哪些分类高于中位数",
            {"timezone": "Asia/Shanghai"},
            [],
            {
                "operation": "report",
                "columns": {"m0": {"title": "支出", "unit": "元"}},
                "groups": [{"key": "住宿", "metrics": {"m0": {"value": 300}}}],
                "benchmark": {"population": 4, "statistic": "median", "thresholds": {"m0": 150}},
            },
        )
        assert "中位数" in facts_pkg["facts"]["selection_note"]
        assert "150元" in facts_pkg["facts"]["selection_note"]
        assert "records" not in facts_pkg["facts"]


def test_stage1_guards_and_answer_synthesis_toggle(monkeypatch):
    """Regression: Stage-1 never hijacks cross-table/enum/boolean-qualified queries; planner GGUF skips Stage-3."""
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    from continuum.domain.table_schema import RegisteredTable, TableDefinition
    from continuum.retrieval.query_planner import build_table_catalog
    from continuum.retrieval.query_templates import match_preset_template
    from continuum.retrieval.search_answer import should_synthesize_answer

    zone = ZoneInfo("Asia/Shanghai")
    cat = build_table_catalog([
        RegisteredTable(
            domain="drone", kind="flight", schema_version=1,
            definition=TableDefinition(
                data_schema={"title": "无人机飞行", "type": "object", "properties": {
                    "air_min": {"type": "integer"},
                    "zone_tag": {"type": "string", "enum": ["海边", "山谷"]},
                    "night_ops": {"type": "boolean"},
                }},
                search_aliases=["无人机", "航拍"],
                search_fields={"air_min": {"description": "飞行时长", "sum_unit": "分钟"}},
            ),
        ),
        RegisteredTable(
            domain="running", kind="run", schema_version=1,
            definition=TableDefinition(
                data_schema={"title": "跑步", "type": "object", "properties": {"km": {"type": "integer"}}},
                search_aliases=["跑步"],
                search_fields={"km": {"description": "里程", "sum_unit": "公里"}},
            ),
        ),
    ])

    # Unqualified simple queries still hit Stage 1 cleanly
    assert match_preset_template("12月无人机一共飞了多少分钟？", cat, zone) is not None
    # Cross-table, enum-filtered, and boolean-qualified queries must defer to Stage 2
    assert match_preset_template("从上次航拍到上次跑步相隔几天？", cat, zone) is None
    assert match_preset_template("12月在海边飞无人机总共多少分钟？", cat, zone) is None
    assert match_preset_template("12月夜间航拍飞了几次？", cat, zone) is None

    # Dedicated planner GGUF defaults to deterministic Stage 3; env overrides work both ways
    planner_reader = SimpleNamespace(file_name="continuum-planner-1.5b-q4_k_m.gguf")
    general_reader = SimpleNamespace(file_name="Qwen4-35B-A3B.gguf")
    monkeypatch.delenv("CONTINUUM_SYNTHESIZE_ANSWER", raising=False)
    assert should_synthesize_answer(planner_reader) is False
    assert should_synthesize_answer(general_reader) is True
    monkeypatch.setenv("CONTINUUM_SYNTHESIZE_ANSWER", "1")
    assert should_synthesize_answer(planner_reader) is True
    monkeypatch.setenv("CONTINUUM_SYNTHESIZE_ANSWER", "0")
    assert should_synthesize_answer(general_reader) is False
