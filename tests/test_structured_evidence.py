"""Tests for unified small-model structured query planning, execution, intervals, and bounded admission."""

import json
from datetime import datetime
from functools import partial
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.mcp_server.gateway import ContinuumMCPGateway
from continuum.retrieval import query_planner


def _plan(mode: str, **overrides) -> dict:
    base = {
        "mode": mode, "table": "", "dates": [], "order": "all", "take": 1, "offset": 0,
        "evidence": "", "summary_contains": "", "filters": [], "measure": "",
        "operands": [], "report": None, "topic": "", "clarification": "",
    }
    base.update(overrides)
    return base


@pytest.fixture
def fixed_clock(monkeypatch):
    now = datetime.fromisoformat("2026-12-12T16:02:00Z")
    monkeypatch.setattr(query_planner, "plan_unified_query", partial(query_planner.plan_unified_query, now=now))
    monkeypatch.setattr(query_planner, "execute_unified_plan", partial(query_planner.execute_unified_plan, now=now))
    for module in ("continuum.api.backend", "continuum.mcp_server.gateway"):
        monkeypatch.setattr(module + ".execute_unified_plan", partial(query_planner.execute_unified_plan, now=now))


def test_unified_list_count_sum_filters_privacy_and_mcp_parity(tmp_path):
    class Model:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            payload = json.loads(messages[-1]["content"])
            q = payload["question"]
            dates = [int(k) for k in payload["dates"]]
            if q == "2026年12月除了餐饮花了多少元？":
                return _plan(
                    "sum", table="ledger/expense", dates=dates, measure="amount",
                    filters=[{"field": "category", "op": "eq", "value": "餐饮", "negated": True}],
                )
            if q == "2026年12月一共记了几笔账？":
                return _plan("count", table="ledger/expense", dates=dates)
            if q == "最近两笔支出总额多少？":
                return _plan("sum", table="ledger/expense", order="latest", take=2, measure="amount")
            if q == "上上次支出是什么？":
                return _plan("list", table="ledger/expense", order="latest", take=1, offset=1)
            if q == "总共买了几类商品？":
                return _plan("sum", table="ledger/expense", measure="distinct_items")
            if q == "最近一次买了几类商品？":
                return _plan("sum", table="ledger/expense", order="latest", take=1, measure="distinct_items")
            if q == "查一下不存在的表":
                return _plan("list", table="unknown/fake")
            if q == "普通回忆搜索":
                return _plan("search", topic="旅行备忘")
            if q == "有歧义的问题":
                return _plan("clarify", clarification="请问要查支出还是收入？")
            return _plan("unsupported")

    app = create_backend_app(
        tmp_path, admin_token="admin", enable_semantic_search=False, enable_background_worker=False,
        search_model=Model(), structured_record_limit=5,
    )
    admin = {"Authorization": "Bearer admin"}
    with TestClient(app) as client:
        client.put("/v1/apps/ledger/installation", headers=admin, json={
            "name": "Ledger",
            "domain": "ledger",
            "tables": {
                "expense": {
                    "data_schema": {
                        "type": "object",
                        "properties": {
                            "amount": {"type": "integer"},
                            "category": {"type": "string"},
                            "distinct_items": {"type": "integer"},
                        },
                    },
                    "search_role": "fact",
                    "search_aliases": ["支出", "消费"],
                    "search_fields": {
                        "amount": {"description": "金额", "sum_unit": "元"},
                        "distinct_items": {"description": "商品类数", "sum_unit": "类", "single_record": True},
                    },
                },
            },
        }).raise_for_status()

        grant = client.post("/v1/apps", headers=admin, json={
            "app_id": "reader", "name": "Reader", "allowed_domains": ["ledger", "notes"], "max_privacy_level": 1,
        }).json()
        reader = {"Authorization": "Bearer " + grant["api_token"]}

        def add(eid, day, data, summary="", privacy=1, domain="ledger", kind="expense"):
            r = client.post("/v1/records", headers=admin, json={
                "entity_id": eid, "domain": domain, "kind": kind, "occurred_at": f"2026-{day}T12:00:00+08:00",
                "summary": summary or eid, "privacy_level": privacy, "data": data,
            })
            r.raise_for_status()
            return r.json()["archive_version"]

        add("nov", "11-28", {"amount": 90, "category": "交通", "distinct_items": 1})
        v1 = add("e1", "12-02", {"amount": 30, "category": "餐饮", "distinct_items": 2})
        add("e2", "12-05", {"amount": 50, "category": "交通", "distinct_items": 1})
        add("e3", "12-08", {"amount": 70, "category": "办公", "distinct_items": 3})
        add("secret", "12-09", {"amount": 200, "category": "办公", "distinct_items": 4}, privacy=0)
        add("memo", "12-09", {"text": "旅行备忘"}, summary="旅行备忘", domain="notes", kind="note")

        def ask(q, headers=reader, **opts):
            r = client.post("/v1/search", headers=headers, json={"query": q, "timezone": "Asia/Shanghai", **opts})
            r.raise_for_status()
            return r.json()

        # Negated filter + date window + privacy boundary (L1 excludes secret=200; admin sees it)
        excl = ask("2026年12月除了餐饮花了多少元？", top_k=1)
        assert excl["structured"]["value"] == 120 and excl["structured"]["unit"] == "元"
        assert excl["structured"]["matched_records"] == 2
        assert [row["entity_id"] for row in excl["results"]] == ["e3"]
        assert excl["results"][0]["measure"]["pointers"] == ["/data/amount"]
        assert ask("2026年12月除了餐饮花了多少元？", headers=admin)["structured"]["value"] == 320

        # Count & time-travel snapshot
        assert ask("2026年12月一共记了几笔账？")["structured"]["value"] == 3
        assert ask("2026年12月一共记了几笔账？", version=v1)["structured"]["value"] == 1

        # Ordered sum & offset lookup
        assert ask("最近两笔支出总额多少？")["structured"]["value"] == 120
        assert ask("上上次支出是什么？")["results"][0]["entity_id"] == "e2"

        # single_record guard: multi-record sum refused, single-record allowed
        assert ask("总共买了几类商品？")["structured"]["reason"] == "uncertain_conditions"
        assert ask("最近一次买了几类商品？")["structured"]["value"] == 3

        # Invalid table rejected, clarify & unsupported handled cleanly, search delegates to fallback
        assert ask("查一下不存在的表")["structured"]["reason"] == "unsupported"
        clarify = ask("有歧义的问题")
        assert clarify["structured"]["reason"] == "uncertain_conditions" and "支出还是收入" in clarify["answer"]
        assert ask("不支持的问题")["structured"]["reason"] == "unsupported"
        fb = ask("普通回忆搜索")
        assert fb["mode"] == "lexical" and [r["entity_id"] for r in fb["results"]] == ["memo"]
        assert "structured" not in ask("旅行备忘", lexical_only=True)

        # Missing evidence check
        add("bad", "12-10", {"category": "餐饮"})
        assert ask("最近两笔支出总额多少？")["structured"]["reason"] == "missing_evidence"

        # MCP parity + privacy redaction + audit
        state = app.state.backend
        gw = ContinuumMCPGateway(vault=state.vault, index=state.index, intent_reader=state.intent_reader)
        mcp = gw.search(caller="cloud_agent", query="2026年12月一共记了几笔账？", timezone_name="Asia/Shanghai")
        assert mcp["structured"]["value"] == 4 and mcp["redacted_count"] == 1
        assert state.index.list_audit_logs(limit=1)[0].tool_name == "search"


def test_unified_days_interval_single_and_cross_table(tmp_path, fixed_clock):
    class Model:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            q = json.loads(messages[-1]["content"])["question"]
            if q == "上次游泳到上次阅读隔了几天":
                return _plan("days", operands=[
                    {"table": "pool/visit", "order": "latest", "offset": 0, "dates": [], "summary_contains": ""},
                    {"table": "books/visit", "order": "latest", "offset": 0, "dates": [], "summary_contains": ""},
                ])
            if q == "距离上次阅读多少天了":
                return _plan("days", operands=[
                    {"table": "books/visit", "order": "latest", "offset": 0, "dates": [], "summary_contains": ""},
                ])
            if q == "第一次游泳距今几天":
                return _plan("days", operands=[
                    {"table": "pool/visit", "order": "earliest", "offset": 0, "dates": [], "summary_contains": ""},
                ])
            if q == "最近两次阅读相隔几天":
                return _plan("days", operands=[
                    {"table": "books/visit", "order": "latest", "offset": 0, "dates": [], "summary_contains": ""},
                    {"table": "books/visit", "order": "latest", "offset": 1, "dates": [], "summary_contains": ""},
                ])
            return _plan("unsupported")

    app = create_backend_app(
        tmp_path, admin_token="local", enable_background_worker=False, enable_semantic_search=False,
        search_model=Model(),
    )
    with TestClient(app, headers={"Authorization": "Bearer local"}) as client:
        for domain, alias in (("books", "阅读"), ("pool", "游泳")):
            client.put(f"/v1/apps/{domain}/installation", json={
                "name": domain, "domain": domain,
                "tables": {"visit": {"data_schema": {"title": alias, "type": "object", "properties": {}}}},
            }).raise_for_status()
        for domain, key, at, precision in (
            ("books", "midnight", "2026-12-12T16:01:00Z", "minute"),
            ("pool", "evening", "2026-12-12T15:59:00Z", "minute"),
            ("pool", "old", "2026-11-01", "month"),
        ):
            client.post("/v1/records", json={
                "domain": domain, "kind": "visit", "entity_id": key, "occurred_at": at,
                "time_precision": precision, "data": {},
            }).raise_for_status()

        def ask(q, tz="Asia/Shanghai"):
            r = client.post("/v1/search", json={"query": q, "timezone": tz})
            r.raise_for_status()
            return r.json()

        # Local date difference: 2026-12-12 vs 2026-12-13 in Asia/Shanghai = 1 day; UTC = 0 days
        res = ask("上次游泳到上次阅读隔了几天")
        assert res["structured"]["value"] == 1
        assert "2026年12月12日" in res["answer"] and "2026年12月13日" in res["answer"]
        assert ask("上次游泳到上次阅读隔了几天", tz="UTC")["structured"]["value"] == 0
        assert ask("距离上次阅读多少天了")["structured"]["value"] == 0
        assert ask("第一次游泳距今几天")["structured"]["reason"] == "imprecise_date"
        assert ask("最近两次阅读相隔几天")["structured"]["reason"] == "insufficient_records"


def test_unified_planner_warmup_timeout_and_cache_reuse(tmp_path):
    warming = Event()
    release_warm = Event()
    slow = Event()
    release_slow = Event()
    calls = []

    class Model:
        def complete_json(self, messages, schema, *, max_tokens):
            if "ready" in schema["properties"]:
                warming.set()
                assert release_warm.wait(5)
                return {"ready": True}
            payload = json.loads(messages[-1]["content"])
            if payload.get("task") == "answer":
                return {"answer": "最近一次学习已完成。"}
            q = payload["question"]
            calls.append(q)
            if q == "分析全部学习趋势":
                slow.set()
                assert release_slow.wait(5)
            return _plan("list", table="study/session", order="latest", take=1)

        def close(self):
            pass

    app = create_backend_app(
        tmp_path, admin_token="bounded", enable_background_worker=False, enable_semantic_search=False,
        search_model=Model(), structured_prewarm=True, structured_timeout=0.15,
    )
    headers = {"Authorization": "Bearer bounded"}
    with TestClient(app, headers=headers) as client:
        client.put("/v1/apps/study/installation", json={
            "name": "Study", "domain": "study",
            "tables": {"session": {"data_schema": {"type": "object", "properties": {}}}},
        }).raise_for_status()

        def ask(q, **extra):
            r = client.post("/v1/search", json={"query": q, "domains": ["study"], **extra})
            r.raise_for_status()
            return r.json()

        def await_ready():
            deadline = monotonic() + 3
            while monotonic() < deadline:
                if client.get("/v1/status").json()["structured_search"] == "ready":
                    return
                sleep(0.02)
            raise AssertionError("Planner did not settle to ready")

        try:
            assert warming.wait(2)
            assert ask("分析全部学习趋势")["structured"]["reason"] == "warming"
            assert "structured" not in ask("学习", lexical_only=True)
            release_warm.set()
            await_ready()

            assert ask("分析全部学习趋势")["structured"]["reason"] == "timeout"
            assert slow.is_set()
            assert ask("对比本月学习情况")["structured"]["reason"] == "busy"
            assert calls == ["分析全部学习趋势"]
            release_slow.set()
            await_ready()

            # Cached draft from timed-out call is reused without re-invoking model
            done = ask("分析全部学习趋势")
            assert done["structured"]["operation"] == "list"
            assert done["answer_source"] == "model" and done["answer"] == "最近一次学习已完成。"
            assert calls == ["分析全部学习趋势"]
        finally:
            release_warm.set()
            release_slow.set()


def test_stage1_preset_templates_and_stage3_uniform_model_answer(tmp_path):
    plan_calls = []
    answer_calls = []

    class Model:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            payload = json.loads(messages[-1]["content"])
            if payload.get("task") == "answer":
                answer_calls.append(payload)
                facts = payload["facts"]
                st = facts.get("structured") or {}
                if st.get("operation") == "sum":
                    return {"answer": f"经核实，总计 {st['value']} {st['unit']}。"}
                if st.get("operation") == "count":
                    return {"answer": f"经核实，共有 {st['value']} 条记录。"}
                return {"answer": f"经核实，查到 {facts['record_count']} 条记录。"}
            plan_calls.append(payload["question"])
            dates = [int(k) for k in payload["dates"]]
            return _plan(
                "sum", table="ledger/expense", dates=dates, measure="amount",
                filters=[{"field": "category", "op": "eq", "value": "餐饮", "negated": True}],
            )

    app = create_backend_app(
        tmp_path, admin_token="admin", enable_semantic_search=False, enable_background_worker=False,
        search_model=Model(),
    )
    admin = {"Authorization": "Bearer admin"}
    with TestClient(app, headers=admin) as client:
        client.put("/v1/apps/ledger/installation", json={
            "name": "Ledger",
            "domain": "ledger",
            "tables": {
                "expense": {
                    "data_schema": {
                        "type": "object",
                        "properties": {"amount": {"type": "integer"}, "category": {"type": "string"}},
                    },
                    "search_aliases": ["支出", "消费"],
                    "search_fields": {"amount": {"description": "金额", "sum_unit": "元"}},
                    "search_templates": {
                        "big_food": {
                            "title": "餐饮总开销",
                            "triggers": ["吃饭花了多少", "餐饮总花销"],
                            "mode": "sum",
                            "measure": "amount",
                            "filters": [{"field": "category", "op": "eq", "value": "餐饮", "negated": False}],
                        },
                    },
                },
            },
        }).raise_for_status()
        client.post("/v1/records", json={
            "entity_id": "e1", "domain": "ledger", "kind": "expense", "occurred_at": "2026-12-05",
            "summary": "午餐", "data": {"amount": 40, "category": "餐饮"},
        }).raise_for_status()
        client.post("/v1/records", json={
            "entity_id": "e2", "domain": "ledger", "kind": "expense", "occurred_at": "2026-12-08",
            "summary": "地铁", "data": {"amount": 15, "category": "交通"},
        }).raise_for_status()

        # 1. List available preset templates (built-in + App-declared)
        tpls = client.get("/v1/search/templates").json()["templates"]
        tpl_ids = {t["id"] for t in tpls}
        assert {"latest", "count", "sum", "ledger/expense/big_food"}.issubset(tpl_ids)

        # 2. Explicit template call skips Step 2 planning -> feeds Stage 3 model answer
        exp = client.post("/v1/search", json={
            "template": "latest", "template_params": {"table": "ledger/expense", "take": 1},
        }).json()
        assert exp["search_plan"]["intent_source"] == "template"
        assert exp["results"][0]["entity_id"] == "e2"
        assert exp["answer_source"] == "model" and "1 条记录" in exp["answer"]
        assert not plan_calls

        # 3. Natural-language hit on App-declared template skips Step 2 -> Stage 3 model answer
        custom = client.post("/v1/search", json={"query": "2026年12月吃饭花了多少"}).json()
        assert custom["search_plan"]["intent_source"] == "template"
        assert custom["search_plan"]["template"] == "ledger/expense/big_food"
        assert custom["structured"]["value"] == 40
        assert custom["answer_source"] == "model" and "40 元" in custom["answer"]
        assert not plan_calls

        # 4. Natural-language hit on built-in template skips Step 2 -> Stage 3 model answer
        builtin = client.post("/v1/search", json={"query": "2026年12月支出几次"}).json()
        assert builtin["search_plan"]["intent_source"] == "template"
        assert builtin["structured"]["value"] == 2
        assert builtin["answer_source"] == "model" and "2 条记录" in builtin["answer"]
        assert not plan_calls

        # 5. Complex exclusion bypasses Step 1 -> Step 2 model planning -> Stage 3 model answer
        complex_q = client.post("/v1/search", json={"query": "2026年12月除了餐饮花了多少元"}).json()
        assert complex_q["search_plan"]["intent_source"] == "model"
        assert complex_q["structured"]["value"] == 15
        assert complex_q["answer_source"] == "model" and "15 元" in complex_q["answer"]
        assert plan_calls == ["2026年12月除了餐饮花了多少元"]
        assert len(answer_calls) == 4

        # 6. MCP shares the exact same 3-stage pipeline
        state = app.state.backend
        gw = ContinuumMCPGateway(vault=state.vault, index=state.index, intent_reader=state.intent_reader)
        mcp = gw.search(caller="local_trusted", template="ledger/expense/big_food")
        assert mcp["search_plan"]["intent_source"] == "template"
        assert mcp["structured"]["value"] == 40 and mcp["answer_source"] == "model"


def test_descriptions_data_clues_and_global_domain_stage1(tmp_path):
    seen_tables = []

    class Model:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            payload = json.loads(messages[-1]["content"])
            seen_tables.append(payload["tables"])
            return _plan("count", table="workout/session", dates=[int(k) for k in payload["dates"]])

    app = create_backend_app(
        tmp_path, admin_token="admin", enable_semantic_search=False, enable_background_worker=False,
        search_model=Model(),
    )
    admin = {"Authorization": "Bearer admin"}
    with TestClient(app, headers=admin) as client:
        # Bare English multi-table app (like real OpenGym) + described app
        client.put("/v1/apps/workout/installation", json={
            "name": "Workout",
            "domain": "workout",
            "tables": {
                "exercise": {"data_schema": {"type": "object", "properties": {"key": {"type": "string"}}}},
                "session": {"data_schema": {"type": "object", "properties": {"key": {"type": "string"}}}},
                "weigh_in": {
                    "description": "每日体重称重记录",
                    "data_schema": {
                        "type": "object",
                        "properties": {"kg": {"type": "number", "description": "体重公斤数"}},
                    },
                },
            },
        }).raise_for_status()
        client.put("/v1/apps/notes/installation", json={
            "name": "Notes",
            "domain": "notes",
            "tables": {
                "memo": {
                    "data_schema": {
                        "description": "个人日常随手笔记",
                        "type": "object",
                        "properties": {"body": {"type": "string"}},
                    },
                },
            },
        }).raise_for_status()

        grant = client.post("/v1/apps", json={
            "app_id": "reader", "name": "Reader", "allowed_domains": ["workout", "notes"], "max_privacy_level": 1,
        }).json()
        reader = {"Authorization": "Bearer " + grant["api_token"]}

        for eid, dom, kind, at, summary, priv, data in (
            ("s1", "workout", "session", "2026-12-04T09:00:00+08:00", "推日 · 胸肩三头", 1, {"key": "s1"}),
            ("s2", "workout", "session", "2026-12-08T17:00:00+08:00", "拉日 · 背阔二头", 1, {"key": "s2"}),
            ("s_l0", "workout", "session", "2026-12-09T17:00:00+08:00", "绝密训练日志", 0, {"key": "s3"}),
            ("w1", "workout", "weigh_in", "2026-12-07T08:00:00+08:00", "体重 70kg", 1, {"kg": 70}),
            ("m1", "notes", "memo", "2026-12-10T10:00:00+08:00", "买咖啡豆", 1, {"body": "耶加雪菲"}),
        ):
            client.post("/v1/records", json={
                "entity_id": eid, "domain": dom, "kind": kind, "occurred_at": at,
                "summary": summary, "privacy_level": priv, "data": data,
            }).raise_for_status()

        def ask(q, headers=reader):
            r = client.post("/v1/search", headers=headers, json={"query": q, "timezone": "Asia/Shanghai"})
            r.raise_for_status()
            return r.json()

        # 1. Whole-archive Stage 1 (0 model calls!) returns true latest across authorized domains
        latest_all = ask("最新一条记录")
        assert latest_all["search_plan"]["intent_source"] == "template"
        assert latest_all["results"][0]["entity_id"] == "m1"
        assert not seen_tables

        # 2. Whole-domain Stage 1 (0 model calls!) returns true latest inside workout (skips empty exercise!)
        latest_wk = ask("最新一条workout记录")
        assert latest_wk["search_plan"]["intent_source"] == "template"
        assert latest_wk["search_plan"]["domain"] == "workout"
        assert latest_wk["results"][0]["entity_id"] == "s2"  # L1 reader must NOT see s_l0
        assert ask("最新一条workout记录", headers=admin)["results"][0]["entity_id"] == "s_l0"
        assert ask("2026年12月workout有多少条记录")["structured"]["value"] == 3
        assert ask("最近两条workout记录")["count"] == 2
        assert not seen_tables

        # 3. Topic question ("这个月练了几次？") is NOT hijacked -> goes to Stage 2 with descriptions & data clues
        counted = ask("2026年12月练了几次？")
        assert counted["search_plan"]["intent_source"] == "model"
        assert counted["structured"]["value"] == 2
        assert len(seen_tables) == 1
        cat = seen_tables[0]
        # Bare empty table shows records=0 and no samples
        assert cat["workout/exercise"]["records"] == 0
        assert "samples" not in cat["workout/exercise"]
        # Bare populated table shows records=2 and L1-only samples (NO L0 leak!)
        assert cat["workout/session"]["records"] == 2
        assert "role" not in cat["workout/session"]
        assert "拉日 · 背阔二头" in cat["workout/session"]["samples"]
        assert "绝密训练日志" not in cat["workout/session"]["samples"]
        # Described tables carry table + field desc and do NOT inject samples
        assert cat["workout/weigh_in"]["desc"] == "每日体重称重记录"
        assert cat["workout/weigh_in"]["fields"]["kg"]["desc"] == "体重公斤数"
        assert "samples" not in cat["workout/weigh_in"]
        assert cat["notes/memo"]["desc"] == "个人日常随手笔记"
        assert "samples" not in cat["notes/memo"]

        # 4. Safe non-breaking schema upgrade adding description & aliases (and older installer stays compatible)
        up = client.put("/v1/apps/workout/installation", json={
            "name": "Workout",
            "domain": "workout",
            "tables": {
                "exercise": {"data_schema": {"type": "object", "properties": {"key": {"type": "string"}}}},
                "session": {
                    "description": "每次实际完成的健身训练记录",
                    "search_aliases": ["训练记录", "训练", "练"],
                    "search_role": "fact",
                    "data_schema": {"type": "object", "properties": {"key": {"type": "string"}}},
                },
                "weigh_in": {
                    "description": "每日体重称重记录",
                    "data_schema": {
                        "type": "object",
                        "properties": {"kg": {"type": "number", "description": "体重公斤数"}},
                    },
                },
            },
        })
        up.raise_for_status()
        sess_tbl = next(t for t in up.json()["tables"] if t["kind"] == "session")
        assert sess_tbl["schema_version"] == 2
        assert sess_tbl["definition"]["description"] == "每次实际完成的健身训练记录"
        # Now "2026年12月练了几次？" hits Stage 1 directly (0 model calls!)
        seen_tables.clear()
        fast_cnt = ask("2026年12月练了几次？")
        assert fast_cnt["search_plan"]["intent_source"] == "template"
        assert fast_cnt["structured"]["value"] == 2
        assert not seen_tables
        # Older frontend re-installing without description/aliases is accepted as a no-op
        noop = client.put("/v1/apps/workout/installation", json={
            "name": "Workout",
            "domain": "workout",
            "tables": {
                "session": {"data_schema": {"type": "object", "properties": {"key": {"type": "string"}}}},
            },
        })
        noop.raise_for_status()
        assert next(t for t in noop.json()["tables"] if t["kind"] == "session")["schema_version"] == 2


def test_declared_catalog_table_searchable_without_polluting_timeline(tmp_path):
    """reference_only tables stay out of default timeline queries even without per-record roles."""
    from continuum.domain.models import AppClientRecord
    from continuum.mcp_server.gateway import ContinuumMCPGateway

    app = create_backend_app(tmp_path / "data", admin_token="adm", enable_semantic_search=False)
    with TestClient(app) as client:
        client.headers["Authorization"] = "Bearer adm"
        client.put("/v1/apps/workout/installation", json={
            "name": "Workout",
            "domain": "workout",
            "tables": {
                "session": {
                    "description": "实际完成的训练记录",
                    "search_aliases": ["训练记录"],
                    "data_schema": {"type": "object", "properties": {"name": {"type": "string"}}},
                },
                "exercise_catalog": {
                    "description": "标准健身动作目录",
                    "search_aliases": ["内置动作库", "动作目录"],
                    "reference_only": True,
                    "data_schema": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "name": {"type": "string"},
                            "body_part_zh": {"type": "string"},
                        },
                    },
                },
            },
        }).raise_for_status()

        # Write records WITHOUT passing any `role` field at all (even reference_only table!)
        client.post("/v1/records", json={
            "domain": "workout", "kind": "session", "entity_id": "sess_1",
            "occurred_at": "2026-12-08T10:00:00+08:00", "privacy_level": 1,
            "summary": "推日 · 胸肩三头", "data": {"name": "推日 · 胸肩三头"},
        }).raise_for_status()
        client.post("/v1/records", json={
            "domain": "workout", "kind": "exercise_catalog", "entity_id": "cat_0025",
            "occurred_at": "2026-12-15T12:00:00+08:00", "privacy_level": 1,
            "summary": "0025 barbell bench press | 胸部 / 胸肌 / 杠铃",
            "data": {"id": "0025", "name": "barbell bench press", "body_part_zh": "胸部"},
        }).raise_for_status()
        client.post("/v1/records", json={
            "domain": "workout", "kind": "exercise_catalog", "entity_id": "cat_0198",
            "occurred_at": "2026-12-15T12:00:00+08:00", "privacy_level": 1,
            "summary": "0198 cable pulldown | 背部 / 背阔肌 / 绳索",
            "data": {"id": "0198", "name": "cable pulldown", "body_part_zh": "背部"},
        }).raise_for_status()

        # 1. Default whole-domain timeline & count MUST NOT be polluted by newer reference_only records
        latest = client.post("/v1/search", json={"query": "最新一条workout记录"}).json()
        assert latest["results"][0]["entity_id"] == "sess_1"
        total = client.post("/v1/search", json={"query": "workout有多少条记录"}).json()
        assert total["structured"]["value"] == 1

        # 2. Explicitly targeting the reference_only table by alias hits Stage 1 and returns catalog count
        cat_count = client.post("/v1/search", json={"query": "内置动作库有多少条"}).json()
        assert cat_count["search_plan"]["intent_source"] == "template"
        assert cat_count["structured"]["value"] == 2

        # 3. Explicit HTTP search by kind or include_reference=True finds reference_only records
        cat_http = client.post("/v1/search", json={
            "query": "0025", "domains": ["workout"], "kind": "exercise_catalog", "lexical_only": True,
        }).json()
        assert [r["entity_id"] for r in cat_http["results"]] == ["cat_0025"]

        cat_inc = client.post("/v1/search", json={
            "query": "背阔肌", "domains": ["workout"], "include_reference": True, "lexical_only": True,
        }).json()
        assert [r["entity_id"] for r in cat_inc["results"]] == ["cat_0198"]

        # 4. GET /v1/records?kinds=... filters cleanly to selected tables (e.g. OpenGym sync excluding catalog)
        only_sess = client.get("/v1/records?domain=workout&kinds=session,routine").json()
        assert [r["entity_id"] for r in only_sess["records"]] == ["sess_1"]

        # 5. MCP Gateway: tools do NOT expose role/roles; default search skips reference_only; kind & include_reference find it
        bs = app.state.backend
        gw = ContinuumMCPGateway(vault=bs.vault, index=bs.index)
        app_rec = bs.index.get_app_client("workout")
        assert isinstance(app_rec, AppClientRecord)
        tools_by_name = {t["name"]: t for t in gw.tools_for_app(app_rec)}
        assert "role" not in tools_by_name["add"]["inputSchema"]["properties"]
        assert "roles" not in tools_by_name["search"]["inputSchema"]["properties"]
        assert "include_reference" in tools_by_name["search"]["inputSchema"]["properties"]

        schemas = gw.list_schemas(caller="local_trusted", domains=["workout"])
        by_kind = {t["kind"]: t for t in schemas["tables"]}
        assert by_kind["exercise_catalog"]["reference_only"] is True
        assert by_kind["session"]["reference_only"] is False
        assert "search_role" not in by_kind["exercise_catalog"]

        mcp_default = gw.search(caller="local_trusted", domains=["workout"], query="最新一条workout记录")
        assert [r["entity_id"] for r in mcp_default["results"]] == ["sess_1"]

        mcp_by_kind = gw.search(
            caller="local_trusted", domains=["workout"], kind="exercise_catalog",
            query="bench press", lexical_only=True,
        )
        assert [r["entity_id"] for r in mcp_by_kind["results"]] == ["cat_0025"]

        mcp_inc = gw.search(
            caller="local_trusted", domains=["workout"], include_reference=True,
            query="背阔肌", lexical_only=True,
        )
        assert [r["entity_id"] for r in mcp_inc["results"]] == ["cat_0198"]



