import json
from collections.abc import Mapping
from datetime import datetime
from functools import partial
from threading import Event
from time import monotonic, sleep
from typing import Any

import pytest
from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.config import default_models_dir
from continuum.mcp_server.gateway import ContinuumMCPGateway
from continuum.retrieval.structured_evidence import EvidenceField, FieldObservation
from continuum.retrieval.table_query import table_query_candidates


def _sample_evidence_fields(items: Mapping[str, str]) -> dict[str, EvidenceField]:
    """Test-local EvidenceField definitions exercising custom observers, members, and pointers."""
    counts = ("eq", "gte", "gt", "lte", "lt")

    def title(record: Mapping[str, Any], _member: str) -> FieldObservation | None:
        text = record.get("summary")
        return FieldObservation(text, ("/summary",)) if isinstance(text, str) and text.strip() else None

    def flag(key: str, record: Mapping[str, Any], _member: str) -> FieldObservation | None:
        val = record.get("data", record.get("payload", {})).get(key)
        return FieldObservation(True, (f"/data/{key}",)) if type(val) is int and val > 0 else None

    def item_metric(mode: str, record: Mapping[str, Any], member: str) -> FieldObservation | None:
        rows = record.get("data", record.get("payload", {})).get("items")
        if not isinstance(rows, list) or any(not isinstance(r, dict) or not isinstance(r.get("id"), str) for r in rows):
            return None
        found = [(i, r) for i, r in enumerate(rows) if r["id"] == member]
        if mode == "listed":
            return FieldObservation(bool(found), ("/data/items",))
        if not found:
            return None
        total = 0
        pointers = []
        for i, entry in found:
            count = entry.get("completed")
            if type(count) is not int:
                return None
            total += count
            pointers.extend((f"/data/items/{i}/id", f"/data/items/{i}/completed"))
        return FieldObservation(bool(total) if mode == "done" else total, tuple(pointers))

    return {
        "log.title": EvidenceField("study", "session", "学习记录标题", ("contains",), title),
        "log.started": EvidenceField("study", "session", "是否有开始时间戳", ("exists",), partial(flag, "started")),
        "log.done": EvidenceField("study", "session", "某项主题是否实际完成，member 为编号",
                                  ("exists",), partial(item_metric, "done"), items, False),
        "log.listed": EvidenceField("study", "session", "某项主题是否登记在清单里，member 为编号",
                                    ("exists",), partial(item_metric, "listed"), items),
        "log.units": EvidenceField("study", "session", "某项主题完成的章节数，member 为编号",
                                   counts, partial(item_metric, "units"), items, sum_unit="章",
                                   sum_presence=partial(item_metric, "listed")),
        "quiz.recorded": EvidenceField("study", "quiz", "是否有测验成绩记录", ("exists",), partial(flag, "score")),
    }


class FieldPlannerStub:
    def __init__(self):
        self.calls = []

    def complete_json(self, messages, schema, *, max_tokens):
        payload = json.loads(messages[-1]["content"])
        assert set(payload) == {"question", "fields", "members", "dates"}
        self.calls.append(payload)
        name, operator, literal, member = {
            "12月8日那次学习标题是算法吗？": ("log.title", "contains", "算法", ""),
            "12月8日的动态规划完成了两章吗？": ("log.units", "eq", "两", "m1"),
            "12月8日清单中有图论吗？": ("log.listed", "exists", "", "m2"),
            "12月8日实际完成了图论吗？": ("log.done", "exists", "", "m2"),
            "12月8日有测验记录吗？": ("quiz.recorded", "exists", "", ""),
            "列出算法学习记录。": ("log.title", "contains", "算法", ""),
        }[payload["question"]]
        return {"field": name, "op": operator, "literal": literal, "member": member, "dates": []}


def test_native_fields_prove_record_membership_and_find_lists_in_one_model_call(tmp_path):
    model = FieldPlannerStub()
    fields = _sample_evidence_fields({"m1": "dynamic programming", "m2": "graph theory"})
    app = create_backend_app(tmp_path, admin_token="field-test", enable_semantic_search=False,
                             enable_background_worker=False, evidence_model=model, evidence_fields=fields)
    admin = {"Authorization": "Bearer field-test"}
    with TestClient(app) as client:
        def write(entity, day, title, data, kind="session", privacy=1):
            response = client.post("/v1/records", headers=admin, json={
                "entity_id": entity, "domain": "study", "kind": kind, "summary": title,
                "source_id": "notes", "occurred_at": f"2026-12-{day:02d}T12:00:00+08:00", "privacy_level": privacy,
                "data": {"key": entity, **data},
            })
            response.raise_for_status()
            return response.json()["record"]

        dp = {"items": [{"id": "m1", "completed": 2}]}
        visible = write("log-8", 8, "算法 · 专题一", dp)
        write("log-5", 5, "算法 · 专题一", dp)
        write("log-9", 9, "系统 · 专题二", dp)
        write("restricted", 8, "系统 · 专题二", {"items": [{"id": "m2", "completed": 1}]}, privacy=0)
        quiz = write("quiz-8", 8, "", {"score": 95}, "quiz")
        response = client.post("/v1/apps", headers=admin, json={
            "app_id": "typed-reader", "name": "Typed Reader", "can_write": False,
            "allowed_domains": ["study"], "max_privacy_level": 1,
        })
        response.raise_for_status()
        reader = {"Authorization": f"Bearer {response.json()['api_token']}"}

        def ask(question, **extra):
            response = client.post("/v1/search/evidence", headers=reader, json={
                "query": question, "group_by": "key", "timezone": "Asia/Shanghai", **extra,
            })
            response.raise_for_status()
            return response.json()

        answer = ask("12月8日那次学习标题是算法吗？")
        assert answer["verdict"] == "yes"
        assert answer["sources_considered"] == 1
        assert answer["citations"][0]["event_id"] == visible["event_id"]
        assert "/occurred_at" in answer["citations"][0]["pointers"]
        answer = ask("12月8日的动态规划完成了两章吗？")
        assert answer["verdict"] == "yes"
        assert answer["citations"][0]["value"] == 2
        assert "/data/items/0/completed" in answer["citations"][0]["pointers"]
        assert ask("12月8日清单中有图论吗？")["verdict"] == "no"
        assert ask("12月8日实际完成了图论吗？")["verdict"] == "unknown"
        assert ask("12月8日有测验记录吗？")["citations"][0]["event_id"] == quiz["event_id"]
        assert ask("12月8日有测验记录吗？", end="2026-12-07")["verdict"] == "unknown"

        count = len(model.calls)
        answer = ask("列出算法学习记录。", mode="confirmed-list")
        assert answer["items"] == ["log-5", "log-8"]
        assert answer["recap"] == {"log-5": "yes", "log-8": "yes", "log-9": "no"}
        assert len(model.calls) == count + 1


def test_search_excludes_matching_records_and_sums_named_member_before_top_k(tmp_path):
    excluded = "2026年12月除了算法，还学了哪些内容？"
    short_exclusion = "2026年12月的非算法学了什么？"
    aggregate = "2026年12月动态规划总共完成了几章？"
    conflict = "2026年12月动态规划一共多少章？"
    grouped = "2026年12月按周分别完成了多少章动态规划？"
    average = "2026年12月平均每次完成多少章动态规划？"
    month = "2026年12月学了什么？"
    unsupported = "每周各有哪些学习，还要比较时长。"
    ordinary = "查一下学习档案"

    class Model:
        review_calls = 0

        def complete_json(self, messages, schema, *, max_tokens):
            payload = json.loads(messages[-1]["content"])
            question = payload["question"]
            source = json.loads(messages[1]["content"])
            assert question != "旅行备忘", "An exact archive hit should not invoke the model"
            assert "views" in source
            if "aggregation" in payload:
                if question == average:
                    return {"operation": "average", "quote": "平均每次完成多少章"}
                return {"operation": "sum", "quote": "总共完成了几章"}
            predicates = []
            if question == excluded:
                predicates.append({"quote": "除了算法", "field": "log.title", "op": "contains",
                                   "literal": "算法", "member": "", "negated": True})
                if "task" in payload:
                    self.review_calls += 1
                    return {"can_list": True}
            elif question == short_exclusion:
                predicates.append({"quote": "非算法", "field": "log.title", "op": "contains",
                                   "literal": "算", "member": "", "negated": True})
            elif question == month:
                predicates.append({"quote": next(iter(payload["dates"].values())), "field": "log.started",
                                   "op": "exists", "literal": "", "member": "", "negated": False})
            elif question == conflict:
                predicates.append({"quote": "动态规划", "field": "log.title", "op": "contains",
                                   "literal": "动态规划", "member": "", "negated": False})
            summed = question in (aggregate, conflict, grouped, average)
            mode = {ordinary: "search", unsupported: "unsupported", excluded: "unsupported"}.get(question, "list")
            return {
                "mode": "sum" if summed else mode,
                "view": "study/session", "dates": list(map(int, source["dates"])), "order": "all",
                "filters": predicates,
                "measure": {"quote": "动态规划" if summed else "", "field": "log.units" if summed else "",
                            "member": "m1" if summed else "", "grouping": "按周分别" if question == grouped else ""},
            }

        def close(self):
            pass

    model = Model()
    app = create_backend_app(tmp_path, admin_token="native-search-test", enable_background_worker=False,
                             search_model=model, structured_record_limit=4,
                             evidence_fields=_sample_evidence_fields({"m1": "动态规划", "m2": "图论"}))
    admin = {"Authorization": "Bearer native-search-test"}
    with TestClient(app) as client:
        def write(entity, date, title, counts, privacy=1):
            items = [{"id": member, "completed": val} for member, val in counts.items()]
            response = client.post("/v1/records", headers=admin, json={
                "entity_id": entity, "domain": "study", "kind": "session", "summary": title,
                "occurred_at": date + "T12:00:00+08:00", "source_id": "notes", "privacy_level": privacy,
                "data": {"started": 1, "items": items},
            })
            response.raise_for_status()
            return response.json()["record"]["archive_version"]

        write("old", "2026-11-29", "系统", {"m1": 6})
        write("sys", "2026-12-02", "系统", {"m2": 4})
        first = write("algo-1", "2026-12-04", "算法", {"m1": 5, "m2": 3})
        write("algo-2", "2026-12-08", "算法", {"m1": 5, "m2": 2})
        write("private", "2026-12-09", "系统", {"m1": 9}, privacy=0)

        response = client.post("/v1/apps", headers=admin, json={
            "app_id": "native-reader", "name": "Native Search Reader", "can_write": False,
            "allowed_domains": ["study", "notes"], "max_privacy_level": 1,
        })
        response.raise_for_status()
        reader = {"Authorization": f"Bearer {response.json()['api_token']}"}
        owner = client.post("/v1/auth/setup", json={
            "username": "personal-owner", "display_name": "档案本人", "password": "TestPersonalOwnerPassword!2026",
        })
        owner.raise_for_status()
        owner_headers = {"X-Continuum-CSRF": owner.json()["csrf_token"]}
        assert client.get("/v1/status").json()["structured_search"] == "idle"

        def ask(question, *, headers=reader, **options):
            response = client.post("/v1/search", headers=headers, json={
                "query": question, "timezone": "Asia/Shanghai", **options,
            })
            response.raise_for_status()
            return response.json()

        listing = ask(excluded)
        assert listing["structured"]["filters"][0]["negated"]
        assert model.review_calls == 1
        assert [row["entity_id"] for row in listing["results"]] == ["sys"]

        month_list = ask(month)
        assert month_list["structured"]["filters"] == []
        assert [row["entity_id"] for row in month_list["results"]] == ["algo-2", "algo-1", "sys"]

        summed = ask(aggregate, top_k=1)
        assert summed["structured"]["value"] == 10
        assert "动态规划" in summed["answer"] and "10 章" in summed["answer"]
        assert summed["structured"]["matched_records"] == 2
        assert [row["entity_id"] for row in summed["results"]] == ["algo-2"]
        assert summed["results"][0]["measure"]["value"] == 5
        assert "/data/items/0/completed" in summed["results"][0]["measure"]["pointers"]
        assert [row["value"] for row in summed["structured"]["contributors"]] == [5, 5]
        assert ask(aggregate, version=first)["structured"]["value"] == 5
        assert ask(aggregate, start="2027-01-01")["structured"]["value"] is None

        personal = ask(aggregate, headers=owner_headers)
        assert personal["structured"]["value"] == 19
        before_notes = personal["archive_version"]
        note = client.post("/v1/records", headers=admin, json={
            "entity_id": "travel-note", "domain": "notes", "kind": "memo", "summary": "旅行备忘",
            "occurred_at": "2026-12-09T12:00:00+08:00", "source_id": "personal-notes", "privacy_level": 0,
            "data": {"text": "旅行备忘"},
        })
        note.raise_for_status()
        across_archives = ask("旅行备忘", headers=owner_headers)
        assert "structured" not in across_archives
        assert [row["entity_id"] for row in across_archives["results"]] == ["travel-note"]
        assert ask(aggregate, headers=owner_headers, version=before_notes)["structured"]["value"] == 19
        assert ask(aggregate)["structured"]["value"] == 10
        forbidden = client.post("/v1/search", headers=reader, json={"query": "档案", "domains": ["outside"]})
        assert forbidden.status_code == 403

        unresolved = ask(unsupported)
        assert unresolved["structured"]["operation"] == "unresolved"
        assert unresolved["results"] == []
        assert ask(conflict)["structured"]["operation"] == "unresolved"
        assert ask(grouped)["structured"]["operation"] == "unresolved"
        assert ask(average)["structured"]["operation"] == "unresolved"
        assert "structured" not in ask(ordinary)
        assert "structured" not in ask("算法", lexical_only=True)

        write("different-title", "2026-12-03", "算术练习", {"m2": 2})
        short = ask(short_exclusion)
        assert short["structured"]["filters"][0]["value"] == "算法"
        assert [row["entity_id"] for row in short["results"]] == ["different-title", "sys"]
        assert ask(short_exclusion, end="2026-12-03")["structured"]["reason"] == "ambiguous_filter"

        write("incomplete", "2026-12-03", "算法", {"m1": None})
        assert ask(aggregate)["structured"]["reason"] == "range_too_large"
        assert ask(aggregate, start="2026-12-03", end="2026-12-08")["structured"]["reason"] == "missing_evidence"


@pytest.fixture
def fixed_event_clock(monkeypatch):
    now = datetime.fromisoformat("2026-12-12T16:02:00Z")
    for module in ("continuum.api.backend", "continuum.mcp_server.gateway"):
        monkeypatch.setattr(module + ".table_query_candidates", partial(table_query_candidates, now=now))


def test_ordered_lookup_uses_installed_table_definitions_while_model_busy(tmp_path, fixed_event_clock):
    release = Event()
    calls = []

    class Model:
        def complete_json(self, messages, schema, *, max_tokens):
            calls.append(messages)
            release.wait(10)

        def close(self):
            pass

    admin = {"Authorization": "Bearer order-test"}
    app = create_backend_app(tmp_path, admin_token="order-test", enable_background_worker=False,
                             enable_semantic_search=False, search_model=Model(), structured_timeout=0.15)
    question = "最近一次练习了什么 是几号？"
    with TestClient(app) as client:
        installed = client.put("/v1/apps/music/installation", headers=admin, json={
            "name": "Music Studio",
            "domain": "music",
            "tables": {
                "practice": {
                    "data_schema": {
                        "type": "object",
                        "properties": {
                            "pieces": {"type": "integer"},
                            "rounds": {"type": "integer"},
                        },
                    },
                    "search_role": "fact",
                    "search_aliases": ["练习", "练琴", "弹琴", "演奏"],
                    "search_summary_terms": ["钢琴", "吉他", "古典", "爵士"],
                    "search_summary_aspects": ["曲目", "风格"],
                    "search_fields": {
                        "rounds": {"description": "遍数", "sum_unit": "遍"},
                        "pieces": {"description": "曲目数", "sum_unit": "首曲子", "single_record": True},
                    },
                },
                "tuning": {
                    "data_schema": {"type": "object", "properties": {}},
                    "search_role": "fact",
                    "search_aliases": ["调音", "校音"],
                },
                "sheet": {
                    "data_schema": {"type": "object", "properties": {}},
                    "search_role": "entity",
                    "search_aliases": ["乐谱模板", "曲谱"],
                },
            },
        })
        installed.raise_for_status()
        grant = client.post("/v1/apps", headers=admin, json={
            "app_id": "music-reader", "name": "Reader", "allowed_domains": ["music"], "max_privacy_level": 1,
        })
        reader = {"Authorization": "Bearer " + grant.json()["api_token"]}

        def write(entity, at, kind="practice", role="fact", privacy=1, data=None, title=None):
            response = client.post("/v1/records", headers=admin, json={
                "entity_id": entity, "domain": "music", "kind": kind, "role": role, "occurred_at": at,
                "summary": title or entity, "privacy_level": privacy, "data": data or {},
            })
            response.raise_for_status()
            return response.json()["archive_version"]

        def ask(query=question, **opts):
            response = client.post("/v1/search", headers=reader, json={
                "query": query, "timezone": "Asia/Shanghai", **opts,
            })
            response.raise_for_status()
            return response.json()

        first = write("older", "2026-12-04T01:00:00Z", title="古典")
        write("latest", "2026-12-07T16:09:15Z", data={"rounds": 4, "pieces": 2})
        write("backfill", "2026-12-05T12:00:00Z")
        write("tuned", "2026-12-09", "tuning")
        write("template", "2026-12-10", "sheet", "entity")
        write("wrong-role", "2026-12-11", role="entity")
        write("private", "2026-12-12", privacy=0, title="古典")
        try:
            assert ask("什么时候买的节拍器")["structured"]["reason"] == "timeout"
            assert ask("拨片放在哪里")["structured"]["reason"] == "busy"
            assert ask("上次没练习什么")["structured"]["reason"] == "uncertain_conditions"
            assert ask("上次练琴之前做了什么")["structured"]["reason"] == "uncertain_conditions"
            assert ask("上次练琴之前的练琴是哪天")["results"][0]["entity_id"] == "backfill"
            assert ask("最近一次练习古典是几号")["results"][0]["entity_id"] == "older"
            assert ask("离今天最近的一回练习能找出来吗")["results"][0]["entity_id"] == "latest"
            assert ask("这个月练琴的情况能给我看看吗")["count"] == 3
            since = ask("上次练习古典是几号，距今多少天？")
            assert since["structured"]["value"] == 9 and since["search_plan"]["as_of"] == "2026-12-13"
            assert since["results"][0]["entity_id"] == "older"
            assert ask("我多久没练习古典了")["structured"]["value"] == 9
            assert ask("今天距离上次练习古典多少天")["structured"]["value"] == 9
            assert ask("这个月练习一共有多少首曲子")["structured"]["reason"] == "uncertain_conditions"
            assert ask("我第一次为练琴去练琴是哪天")["results"][0]["entity_id"] == "older"
            aspect = ask("想知道我最近一次练琴的是什么曲目")
            assert aspect["search_plan"]["summary_aspect"] == "曲目" and aspect["results"][0]["entity_id"] == "latest"
            assert ask("上回练习了多少首曲子")["structured"]["value"] == 2
            assert ask("本周一共练习了几次")["structured"]["value"] == 1
            assert ask("本周一的练习次数")["structured"]["value"] == 0
            assert ask("12月8日凌晨练习几次")["structured"]["value"] == 1
            morning = ask("12月8日上午练习几次")
            assert morning["structured"]["value"] == 0 and "06:00 至 11:59" in morning["answer"]
            assert ask("12月8日到12月1日练习几次")["structured"]["reason"] == "uncertain_conditions"
            rounds = ask("上次练习完成了几遍")["structured"]
            assert rounds["value"] == 4 and rounds["unit"] == "遍"
            assert "/data/rounds" in rounds["contributors"][0]["pointers"]
            incomplete = ask("最近两次练习一共弹了几遍")
            assert incomplete["structured"]["reason"] == "missing_evidence"
            assert "缺少" in incomplete["answer"] and "4 遍" not in incomplete["answer"]
            assert ask("我上次练习这首曲子是什么时候")["structured"]["reason"] == "uncertain_conditions"
            assert "计量单位" in ask("一周前完成了几遍音阶")["search_plan"]["table_choices"][0]["clarification"]
            assert ask("上次和上上次练习相隔几天", timezone="UTC")["structured"]["value"] == 2
            assert ask("第一次和最后一次练习相差几天")["structured"]["value"] == 4
            interval = "最近两次练习隔了多少天"
            missing = ask(interval, version=first)["structured"]
            assert missing["value"] is None and missing["reason"] == "insufficient_records"
            assert ask(interval, start="2026-12-06")["structured"]["value"] is None
            assert ask(interval, roles=["entity"])["structured"]["matched_records"] == 0
            assert ask(interval, evidence="cancelled")["structured"]["matched_records"] == 0
            pair = ask(interval, top_k=1, include_trace=True)
            assert pair["trace"]["reads"] == [1, 1]
            assert all(part in pair["answer"] for part in ("12月8日", "12月5日", "相隔 3 天"))
            assert pair["roles"] == ["fact"]
            assert pair["count"] == 1
            assert pair["structured"]["value"] == 3 and pair["structured"]["unit"] == "自然日"
            evidence = pair["structured"]["contributors"]
            assert [item["date"] for item in evidence] == ["2026-12-08", "2026-12-05"]
            assert app.state.backend.index.list_audit_logs(limit=1)[0].returned_ids == ["latest", "backfill"]
            assert ask("上次练习爵士")["count"] == 0
            assert ask("上上次练习了什么")["results"][0]["entity_id"] == "backfill"
            assert ask("倒数第三次练习")["results"][0]["entity_id"] == "older"
            assert ask("第二次练习")["results"][0]["entity_id"] == "backfill"
            assert [r["entity_id"] for r in ask("最近两次练习")["results"]] == ["latest", "backfill"]
            preview = ask("最近两次练习", top_k=1, include_trace=True)
            assert preview["count"] == 1 and preview["structured"]["matched_records"] == 2
            assert preview["trace"]["reads"] == [1] and preview["trace"]["available"] == 3
            assert "找到" in preview["answer"] and "2 条" in preview["answer"]
            assert ask("最近五次练习", top_k=1)["structured"]["matched_records"] == 3
            count = ask("2026年12月练习了几次", top_k=1, include_trace=True)
            assert count["trace"]["available"] == 3 and count["trace"]["reads"] == [1]
            assert count["structured"]["value"] == 3 and count["count"] == 1
            assert "2026年12月" in count["answer"] and "3 条练习记录" in count["answer"]
            assert ask("练习次数", version=first)["structured"]["value"] == 1
            result = ask()
            assert "trace" not in result
            assert all(part in result["answer"] for part in ("12月8日 00:09", "latest"))
            assert "private" not in result["answer"]
            assert result["mode"] == "structured" and "search_fallback" not in result
            assert result["search_plan"]["intent_source"] == "schema" and result["roles"] == ["fact"]
            row, = result["results"]
            assert row["entity_id"] == "latest"
            assert ask("我上一次练琴演奏了啥？")["results"][0]["entity_id"] == "latest"
            assert ask("最后一次练习是哪天", end="2026-12-07")["results"][0]["entity_id"] == "backfill"
            assert ask("上次练习是什么时候", version=first)["results"][0]["entity_id"] == "older"
            assert ask("2026年12月5日最后一次练习")["results"][0]["entity_id"] == "backfill"
            assert ask("2026年12月5日最后一次练习", start="2026-12-06")["count"] == 0
            assert ask("第一次练习")["results"][0]["entity_id"] == "older"
            assert ask("最近一次调音是哪天")["results"][0]["entity_id"] == "tuned"
            assert ask("最新的乐谱模板")["results"][0]["entity_id"] == "template"
            assert ask(roles=["entity"])["count"] == ask(evidence="cancelled")["count"] == 0
            assert ask(lexical_only=True)["mode"] == "lexical"
            assert len(calls) == 1
            state = app.state.backend
            gateway = ContinuumMCPGateway(vault=state.vault, index=state.index)
            mcp = gateway.search(caller="cloud_agent", query=question, timezone_name="Asia/Shanghai")
            assert mcp["search_plan"] == result["search_plan"]
            assert mcp["answer"] == result["answer"]
            assert mcp["results"][0]["entity_id"] == "latest" and mcp["redacted_count"] == 1
            assert gateway.search(caller="cloud_agent", query="练习次数", limit=1)["structured"]["value"] == 3
            assert gateway.search(caller="cloud_agent", query="最近两次练习")["count"] == 2
            measured = gateway.search(caller="cloud_agent", query="上次练琴完成了几遍")["structured"]
            assert measured["value"] == 4 and "/payload/rounds" in measured["contributors"][0]["pointers"]
            gap = gateway.search(caller="cloud_agent", query=interval, timezone_name="Asia/Shanghai", limit=1)
            assert gap["count"] == 1 and gap["redacted_count"] == 1
            assert gap["structured"]["contributors"] == evidence and gap["structured"]["value"] == 3
            assert gap["search_plan"] == pair["search_plan"]
            assert gap["answer"] == pair["answer"]
            assert state.index.list_audit_logs(limit=1)[0].returned_ids == [item["event_id"] for item in evidence]
        finally:
            release.set()


def test_interval_binds_each_table_and_uses_local_dates_before_subtraction(tmp_path, fixed_event_clock):
    app = create_backend_app(tmp_path, admin_token="local", enable_background_worker=False, enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer local"}) as client:
        for domain, alias in (("books", "阅读"), ("pool", "游泳")):
            table = {"data_schema": {"title": alias, "type": "object", "properties": {}}}
            install = client.put(f"/v1/apps/{domain}/installation", json={
                "name": domain, "domain": domain, "tables": {"visit": table},
            })
            install.raise_for_status()
        for domain, key, at, precision in (
            ("books", "midnight", "2026-12-12T16:01:00Z", "minute"),
            ("books", "future", "2026-12-12T17:00:00Z", "minute"),
            ("pool", "evening", "2026-12-12T15:59:00Z", "minute"),
            ("pool", "old", "2026-11-01", "month"),
        ):
            client.post("/v1/records", json={
                "domain": domain, "kind": "visit", "entity_id": key, "occurred_at": at, "time_precision": precision,
                "data": {},
            }).raise_for_status()

        def reply(query, **options):
            result = client.post("/v1/search", json={"query": query, "timezone": "Asia/Shanghai", **options})
            result.raise_for_status()
            return result.json()

        def ask(query, **options):
            return reply(query, **options)["structured"]

        question = "从上次游泳到上次阅读过去了多久"
        result = reply(question, top_k=1)
        assert "游泳是在 2026年12月12日" in result["answer"] and "阅读是在 2026年12月13日" in result["answer"]
        gap = result["structured"]
        assert gap["value"] == 1 and [e["entity_id"] for e in gap["contributors"]] == ["evening", "midnight"]
        utc = reply(question, timezone="UTC")
        assert utc["structured"]["value"] == 0 and "同一天" in utc["answer"]
        assert ask(question, domains=["books"])["reason"] == "uncertain_conditions"
        assert ask("距离上次阅读多少天了")["value"] == 0
        assert reply("上次阅读是哪天")["results"][0]["entity_id"] == "midnight"
        assert "星期日" in reply("上次阅读是星期几")["answer"]
        assert "星期六" in reply("上次阅读是周几", timezone="UTC")["answer"]
        assert reply("最新一条阅读记录")["results"][0]["entity_id"] == "future"
        assert ask("上回的阅读到现在过了多久")["value"] == 0
        assert ask("本月的游泳有多少次")["value"] == 1
        assert ask("上次游泳到今天隔了几天")["value"] == 1
        month = reply("第一次游泳")["answer"]
        assert "2026年11月" in month and "月1日" not in month
        imprecise = reply("第一次游泳距今几天")
        assert imprecise["structured"]["reason"] == "imprecise_date" and "只精确到月份" in imprecise["answer"]
        assert ask("最近两条阅读记录相隔几天")["reason"] == "insufficient_records"
        for query in ("本月有几天没游泳", "最近三次阅读分别隔了几天", "上次游泳花了多久"):
            assert ask(query)["reason"] == "uncertain_conditions"
        for day in (10, 20):
            client.post("/v1/records", json={
                "domain": "books", "kind": "visit", "entity_id": f"nov-{day}",
                "occurred_at": f"2026-11-{day}", "data": {},
            }).raise_for_status()
        assert ask("上月第一次阅读和最后一次阅读相隔几天")["value"] == 10
        assert ask("从上月第一次阅读到最近一次阅读相隔几天")["value"] == 33


def test_offline_event_intents_transfer_across_installed_apps_without_document_ranking(tmp_path, monkeypatch, fixed_event_clock):
    directory = default_models_dir() / "embeddings" / "bge-small-zh-v1.5"
    if not (directory / "model.onnx").is_file():
        pytest.skip("Local BGE encoder required")
    from continuum.retrieval.embedder import LocalONNXEmbedder

    encoder = LocalONNXEmbedder(directory)
    app = create_backend_app(tmp_path, admin_token="offline", embedder=encoder, enable_background_worker=False)
    state = app.state.backend
    monkeypatch.setattr(state.index, "rank_events", lambda *a, **kw: pytest.fail("Fact query used retrieval"))
    with TestClient(app, headers={"Authorization": "Bearer offline"}) as client:
        for domain, alias in (("pool", "游泳"), ("library", "阅读")):
            table = {"data_schema": {"type": "object", "properties": {}}, "search_aliases": [alias]}
            client.put(f"/v1/apps/{domain}/installation", json={
                "name": domain, "domain": domain, "tables": {"entry": table},
            }).raise_for_status()
            for day in (8, 4):
                client.post("/v1/records", json={
                    "domain": domain, "kind": "entry", "entity_id": f"{domain}-{day}",
                    "occurred_at": f"2026-12-{day:02d}", "data": {},
                }).raise_for_status()

        def ask(query):
            result = client.post("/v1/search", json={"query": query, "top_k": 1})
            result.raise_for_status()
            body = result.json()
            assert body["mode"] == "structured" and "search_fallback" not in body
            return body

        for query, expected in (("我前一次游泳是哪天呢", "pool-8"), ("游泳最初的那回做了什么", "pool-4"),
                                ("查下刚过去的那次阅读内容", "library-8")):
            body = ask(query)
            assert body["search_plan"]["intent_source"] == "offline"
            assert [row["entity_id"] for row in body["results"]] == [expected]
        assert ask("我一共游过几次泳")["structured"]["value"] == 2
        assert ask("我到底多久没游泳了")["structured"]["value"] == 4
        assert ask("之前最后一回去阅读是多久前的事")["structured"]["value"] == 4
        span = ask("第一次和最后一次游泳间隔多少天")["structured"]
        assert span["value"] == 4 and [row["entity_id"] for row in span["contributors"]] == ["pool-4", "pool-8"]
        for query in ("最近一次阅读花了多少钱", "上次游泳是在北京吗", "第一次和最后一次游泳哪个更久",
                      "本月一共阅读了多少天", "我这个月游泳一共有多少个项目", "最后一次是在哪里游的泳"):
            answer = ask(query)
            assert answer["structured"]["reason"] == "uncertain_conditions" and not answer["results"]


def test_search_warmup_and_timeout_keep_inference_admission_bounded(tmp_path):
    warming = Event()
    release_warm = Event()
    slow = Event()
    release_slow = Event()
    mixed_slow = Event()
    release_mixed = Event()
    calls = []

    class Model:
        def complete_json(self, messages, schema, *, max_tokens):
            question = json.loads(messages[-1]["content"])["question"]
            calls.append(question)
            if not question:
                warming.set()
                assert release_warm.wait(5)
            elif question == "上次学了什么":
                slow.set()
                assert release_slow.wait(5)
            elif question == "有哪些出行安排":
                mixed_slow.set()
                assert release_mixed.wait(5)
            return {"mode": "list", "view": "study/session", "dates": [], "order": "latest", "filters": [],
                    "measure": {"field": "", "member": "", "quote": "", "grouping": ""}}

        def close(self):
            pass

    fields = _sample_evidence_fields({"m1": "动态规划"})
    app = create_backend_app(tmp_path, admin_token="bounded-search-test", enable_background_worker=False,
                             search_model=Model(), evidence_fields=fields, structured_prewarm=True, structured_timeout=0.15)
    headers = {"Authorization": "Bearer bounded-search-test"}
    with TestClient(app) as client:
        def ask(question, **extra):
            response = client.post("/v1/search", headers=headers,
                                   json={"query": question, "domains": ["study"], **extra})
            response.raise_for_status()
            return response.json()

        def await_ready():
            deadline = monotonic() + 3
            while monotonic() < deadline:
                if client.get("/v1/status", headers=headers).json()["structured_search"] == "ready":
                    return
                sleep(0.02)
            raise AssertionError("The planner did not release its inference slot")

        try:
            assert warming.wait(2)
            assert ask("上次学了什么")["structured"]["reason"] == "warming"
            assert "structured" not in ask("算法", lexical_only=True)
            release_warm.set()
            await_ready()

            assert ask("上次学了什么")["structured"]["reason"] == "timeout"
            assert slow.is_set()
            assert ask("这个月学了什么")["structured"]["reason"] == "busy"
            assert calls == ["", "上次学了什么"]
            release_slow.set()
            await_ready()

            assert ask("上次学了什么")["structured"]["operation"] == "list"
            assert calls == ["", "上次学了什么"]

            for domain, kind in (("study", "session"), ("notes", "memo")):
                written = client.post("/v1/records", headers=headers, json={
                    "entity_id": f"budget-test-{domain}", "domain": domain, "kind": kind, "summary": "本地记录",
                    "occurred_at": "2026-12-03T12:00:00+08:00", "source_id": "budget-test", "privacy_level": 0,
                    "data": {"items": []},
                })
                written.raise_for_status()
            ordinary = ask("有哪些出行安排", domains=None)
            assert mixed_slow.is_set()
            assert ordinary["search_fallback"] == "timeout"
            assert "暂时无法核实" in ordinary["answer"]
            assert ordinary["results"] == []
            assert ask("这个月学了什么")["structured"]["reason"] == "busy"
        finally:
            release_slow.set()
            release_warm.set()
            release_mixed.set()
