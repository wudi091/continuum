import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.domain.models import PrivacyLevel, RecordRole
from continuum.domain.table_schema import TableDefinition
from continuum.mcp_server.gateway import ContinuumMCPGateway
from continuum.retrieval import intent_reader, record_search
from continuum.retrieval.calendar import resolve_calendar, search_timezone
from continuum.retrieval.intent_reader import SearchIntent, SearchIntentReader


NOW = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
ADMIN = {"Authorization": "Bearer search-test"}


def test_unavailable_planner_retains_explicit_request_filters():
    def fail(*args, **kwargs):
        raise OSError("model unavailable")

    reader = SearchIntentReader(SimpleNamespace(complete_json=fail, close=lambda: None))
    plan = record_search.plan_record_search("明天的陶艺", start="2026-12-09", evidence="planned", now=NOW,
                                            intent_reader=reader)
    assert plan.topic == "明天的陶艺" and plan.date_expression is None
    assert plan.start.date().isoformat() == "2026-12-09" and plan.evidence == "planned"


def test_literal_shortcut_and_cached_draft_reapply_scopes(tmp_path):
    calls = []

    def complete(messages, schema, *, max_tokens):
        calls.append(json.loads(messages[-1]["content"])["question"])
        return {"topic": "猫三联", "kind": "completed", "evidence_phrase": "完成",
                "dates": [], "keys": {}}

    model = SimpleNamespace(complete_json=complete, close=lambda: None)
    app = create_backend_app(tmp_path, models_dir=tmp_path, search_model=model, admin_token="search-test")
    with TestClient(app, headers=ADMIN) as client:
        state = app.state.backend
        gateway = ContinuumMCPGateway(vault=state.vault, index=state.index, intent_reader=state.intent_reader)
        for key, domain in (("a", "pets"), ("b", "clinic")):
            client.post("/v1/records", json={"domain": domain, "entity_id": key, "kind": "shot",
                                             "summary": "打了猫三联疫苗", "data": {"status": "completed"}}).raise_for_status()
        assert client.post("/v1/search", json={"query": "猫三联"}).json()["count"] == 2
        assert gateway.search(caller="local_trusted", query="猫三联", domains=["pets"])["count"] == 1
        assert not calls
        question = "完成了哪些疫苗注射？"
        for domain, expected in (("pets", "a"), ("clinic", "b")):
            result = client.post("/v1/search", json={"query": question, "domains": [domain]}).json()
            assert [r["entity_id"] for r in result["results"]] == [expected]
        client.delete("/v1/records/b").raise_for_status()
        assert client.post("/v1/search", json={"query": question, "domains": ["clinic"]}).json()["count"] == 0
        assert calls == [question]


def test_multiword_fallback_requires_every_term(archive):
    client, _ = archive
    for query, expected in (("不存在 2026", []), ("深蹲 腿日", ["log"]), ("腿日 练透", ["log"])):
        result = client.post("/v1/search", headers=ADMIN, json={"query": query, "lexical_only": True}).json()
        assert [row["entity_id"] for row in result["results"]] == expected


def test_overview_does_not_imply_pending_actions():
    def reader(*args):
        return SearchIntent(kind="planned", evidence_phrase="装修", topic="装修", dates=[], keys=[])

    for question in ("有哪些装修记录？", "哪些房间提到过装修？"):
        assert record_search.plan_record_search(question, intent_reader=reader).evidence is None
        assert record_search.plan_record_search(question, evidence="planned", intent_reader=reader).evidence == "planned"
    assert record_search.plan_record_search("有哪些计划装修的记录？", intent_reader=reader).evidence == "planned"


def test_negated_action_keeps_its_context_and_respects_manual_filters():
    def reader(*args):
        return SearchIntent(kind="completed", evidence_phrase="报销", topic="交通费 报销", dates=[], keys=[])

    question = "哪些交通费还没报销"
    plan = record_search.plan_record_search(question, intent_reader=reader)
    assert (plan.evidence, plan.evidence_source, plan.evidence_phrase) == ("planned", "phrase", "还没报销")
    manual = record_search.plan_record_search(question, intent_reader=reader, evidence="completed")
    assert (manual.evidence, manual.evidence_source, manual.evidence_phrase) == ("completed", "request", None)
    assert record_search.plan_record_search(question, intent_reader=reader, evidence="any").evidence is None
    other = record_search.plan_record_search("还没出差就已报销的交通费", intent_reader=reader)
    assert other.evidence == "completed"


def test_search_model_path_can_be_replaced(tmp_path, monkeypatch):
    directory = tmp_path / "llm"
    directory.mkdir()
    first, other = directory / "first.gguf", tmp_path / "other.gguf"
    first.touch()
    other.touch()
    monkeypatch.setattr(intent_reader.devices, "llama_runtime", lambda _: ("llama-cpp-python", None, ()))
    monkeypatch.setenv("CONTINUUM_SEARCH_MODEL", first.name)
    assert SearchIntentReader.discover(tmp_path)._path == first
    monkeypatch.setenv("CONTINUUM_SEARCH_MODEL", str(other))
    assert SearchIntentReader.discover(tmp_path)._path == other


def test_injected_search_model_grounds_plan_in_request(tmp_path):
    closed = []

    def complete(messages, schema, *, max_tokens):
        span = "十二月七日到十一号"
        assert schema["properties"]["dates"]["items"]["enum"] == [span, "十一号", "昨天"]
        return {"focus": f"{span}安排哪台仪表", "topic": "仪表", "kind": "planned",
                "evidence_phrase": "已经做完了", "keys": {}, "dates": ["昨天", "十一号", span, "明年一月"]}

    model = SimpleNamespace(complete_json=complete, close=lambda: closed.append(True))
    app = create_backend_app(tmp_path, models_dir=tmp_path, search_model=model,
                             admin_token="search-test", enable_background_worker=False)
    with TestClient(app) as client:
        response = client.post("/v1/search", headers=ADMIN, json={
            "query": "十二月七日到十一号安排哪台仪表？昨天只是发了消息。", "timezone": "Asia/Shanghai",
        })
        assert response.status_code == 200, response.text
        plan = response.json()["search_plan"]
        assert plan["date_expression"] == "十二月七日到十一号" and plan["date_windows"] is None
        assert plan["evidence"] == "planned" and plan["evidence_phrase"] is None
    assert closed == [True]


def test_incomplete_focus_recovers_both_requested_days():
    query = "只看周二和周四已经完成验收的设备"

    def complete(messages, schema, *, max_tokens):
        if list(schema["properties"]) == ["focus"]:
            return {"focus": query}
        return {"focus": "完成验收的设备", "topic": "设备 验收", "subject": "设备",
                "kind": "completed", "evidence_phrase": "完成验收", "keys": {}, "dates": []}

    reader = SearchIntentReader(SimpleNamespace(complete_json=complete, close=lambda: None))
    plan = record_search.plan_record_search(query, now=NOW, timezone_name="Asia/Shanghai", intent_reader=reader)
    assert [window.expression for window in plan.date_windows] == ["周二", "周四"]


def test_background_state_phrase_does_not_widen_a_grounded_date():
    def complete(messages, schema, *, max_tokens):
        assert "dates" in schema["properties"]
        return {"focus": "本周哪天更换", "topic": "电表 更换", "subject": "电表",
                "kind": "planned", "evidence_phrase": "交过申请", "keys": {}, "dates": ["上周"]}

    reader = SearchIntentReader(SimpleNamespace(complete_json=complete, close=lambda: None))
    plan = record_search.plan_record_search("上周交过申请的电表，本周哪天更换？", now=NOW, intent_reader=reader)
    assert plan.date_expression == "本周" and plan.date_windows is None
    assert plan.evidence_phrase is None


def intent(topic, dates=(), kind="any", keys=()):
    return SearchIntent(topic=topic, kind=kind, dates=list(dates), keys=list(keys))


@pytest.mark.parametrize(("expression", "zone", "now", "start", "end"), [
    ("本周", "Asia/Shanghai", NOW, "2026-12-07", "2026-12-13"),
    ("这一礼拜", "Asia/Shanghai", NOW, "2026-12-07", "2026-12-13"),
    ("昨儿", "Asia/Shanghai", NOW, "2026-12-08", "2026-12-08"),
    ("七号当天", "Asia/Shanghai", NOW, "2026-12-07", "2026-12-07"),
    ("本周一到下周三", "Asia/Shanghai", NOW, "2026-12-07", "2026-12-16"),
    ("最近1周", "Asia/Shanghai", NOW, "2026-12-03", "2026-12-09"),
    ("最近一个月", "Asia/Shanghai", NOW, "2026-11-10", "2026-12-09"),
    ("过去两个月", "UTC", NOW, "2026-10-10", "2026-12-09"),
    ("未来2个月", "UTC", NOW, "2026-12-09", "2027-02-08"),
    ("近1个月", "UTC", datetime(2024, 3, 31, tzinfo=timezone.utc), "2024-03-01", "2024-03-31"),
    ("下月", "UTC", NOW, "2027-01-01", "2027-01-31"),
    ("去年", "Asia/Shanghai", NOW, "2025-01-01", "2025-12-31"),
    ("二〇二四年", "UTC", NOW, "2024-01-01", "2024-12-31"),
    ("今天", "Asia/Shanghai", datetime(2026, 12, 6, 17, tzinfo=timezone.utc), "2026-12-07", "2026-12-07"),
    ("2025年12月30日到1月2日", "UTC", NOW, "2025-12-30", "2026-01-02"),
    ("早于昨天", "UTC", NOW, None, "2026-12-07"),
    ("十二月七日到十一号之间", "Asia/Shanghai", NOW, "2026-12-07", "2026-12-11"),
    ("礼拜四之后，周日之前", "Asia/Shanghai", NOW, "2026-12-11", "2026-12-12"),
    ("礼拜三过后至周六", "Asia/Shanghai", NOW, "2026-12-10", "2026-12-12"),
    ("从本礼拜三开始", "Asia/Shanghai", NOW, "2026-12-09", None),
    ("截止到昨晚", "Asia/Shanghai", NOW, None, "2026-12-08"),
    ("截止今天", "Asia/Shanghai", NOW, None, "2026-12-09"),
    ("本月五日到十日", "Asia/Shanghai", NOW, "2026-12-05", "2026-12-10"),
    ("本周", "America/New_York", datetime(2026, 3, 6, tzinfo=timezone.utc), "2026-03-02", "2026-03-08"),
])
def test_calendar_bounds(expression, zone, now, start, end):
    first, last = resolve_calendar(expression, search_timezone(zone), now=now)
    assert (first.date().isoformat() if first else None, last.date().isoformat() if last else None) == (start, end)
    assert first is None or first.hour == 0
    assert last is None or last.microsecond == 999999
    if zone == "America/New_York":
        assert last.utcoffset() - first.utcoffset() == timedelta(hours=1)


def test_date_bounds_order_the_repeated_hour_by_instant():
    plan = record_search.plan_record_search(
        "早会", timezone_name="America/New_York", start="2026-11-01T05:40:00Z", end="2026-11-01T06:15:00Z",
    )
    assert plan.start < plan.end


def test_explicit_filters_and_unresolved_model_date():
    query = "上周约的课是哪天？"
    reader = lambda *_: intent("课", ("上周五",), "planned")
    plan = record_search.plan_record_search(query, evidence="any", now=NOW, intent_reader=reader)
    assert plan.unresolved_time and plan.start is None and plan.end is None
    assert plan.evidence is None and plan.topic == query
    direct = record_search.plan_record_search(query, evidence="completed", start="2026-12-07")
    assert direct.evidence_source == "request" and direct.evidence == "completed"
    assert direct.start.date().isoformat() == "2026-12-07"


def test_empty_event_window_does_not_search_the_registration_date():
    question = "上周二登记，明天要取的是哪把光学扳手？"
    seen_days = []

    class Index:
        def query_records(self, **filters):
            assert filters["domains"] == ["tools"]
            assert filters["evidence"] == "planned"
            assert filters["max_privacy_level"] == PrivacyLevel.L1_CONTROLLED
            zone = search_timezone("Asia/Shanghai")
            day = filters["start"].astimezone(zone).day
            seen_days.append(day)
            return [], 0, []

        def rank_events(self, query, candidates, **options):
            return []

    plan = record_search.plan_record_search(
        question, now=NOW, timezone_name="Asia/Shanghai", intent_reader=lambda *_: intent("光学扳手", ("明天",), "planned"),
    )
    _, rows, _ = record_search.search_records(
        Index(), plan, domains=["tools"], roles=[RecordRole.FACT], archive_version=1,
        max_privacy_level=PrivacyLevel.L1_CONTROLLED, limit=5, embedder=object(),
    )
    assert seen_days == [10]
    assert plan.date_expression == "明天" and rows == []


def test_registration_date_alone_does_not_limit_the_event():
    question = "上周二提交了预约，明白的话帮我查这场检定是哪天开展？"

    def reader(_, candidates, read_dates):
        assert candidates == [["上周二", "周二"]]
        return intent("检定", kind="planned")

    plan = record_search.plan_record_search(question, now=NOW, timezone_name="Asia/Shanghai", intent_reader=reader)
    assert plan.date_expression is None and plan.start is None and plan.end is None
    assert plan.topic == "检定"
    direct = record_search.plan_record_search(
        "上周二有哪些检定记录？", now=NOW, intent_reader=lambda *_: intent("检定"),
    )
    assert direct.date_expression == "上周二" and direct.start == direct.end.replace(hour=0, minute=0, second=0, microsecond=0)


def test_model_date_quote_is_resolved_in_the_caller_calendar():
    plan = record_search.plan_record_search(
        "下周哪项罐体检修撤了？", now=NOW, intent_reader=lambda *_: intent("罐体检修", ("下周",), "cancelled"),
    )
    assert plan.date_expression == "下周"
    assert plan.start.date().isoformat() == "2026-12-14"


def test_calendar_uses_source_bound_when_quote_includes_narration():
    query = "截止到昨晚报送齐了哪些票据？"
    plan = record_search.plan_record_search(
        query, timezone_name="Asia/Shanghai", now=NOW,
        intent_reader=lambda *_: intent("票据", ("截止到昨晚报送齐了",), "completed"),
    )
    assert plan.date_expression == "截止到昨晚"
    assert plan.start is None and plan.end.date().isoformat() == "2026-12-08"


def test_calendar_reads_operator_adjacent_to_quote():
    plan = record_search.plan_record_search(
        "截至上个月底，哪些合同盖好章了", timezone_name="Asia/Shanghai", now=NOW,
        intent_reader=lambda *_: intent("合同", ("上个月底",), "completed"),
    )
    assert plan.date_expression == "截至上个月底"
    assert plan.start is None and plan.end.date().isoformat() == "2026-11-30"


def test_search_evidence_requires_disjoint_predicates():
    with pytest.raises(ValueError, match="disjoint"):
        TableDefinition(data_schema={"type": "object", "properties": {"phase": {"type": "number"}}},
                        search_evidence={"planned": {"phase": 1}, "completed": {"phase": 1.0}})


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(record_search, "resolve_calendar", lambda expr, zone, now=None: resolve_calendar(expr, zone, now=now or NOW))
    app = create_backend_app(tmp_path, admin_token="search-test", enable_background_worker=False)
    with TestClient(app) as client:
        schema = {"data_schema": {"type": "object", "properties": {"phase": {"type": "string"}}},
                  "search_evidence": {"planned": {"phase": "reserved"}, "completed": {"phase": "filed"}}}
        setup = client.put("/v1/apps/studio-app/installation", headers=ADMIN, json={
            "name": "Studio", "domain": "studio", "tables": {"entry": schema},
        })
        assert setup.status_code == 200, setup.text
        rows = [
            ("old", "workout", "training_plan", "2026-11-23", "健身锻炼安排：下肢力量和深蹲。", {}),
            ("sunday", "workout", "plan", "2026-12-06T15:59:59Z", "健身房练下肢。", {}),
            ("log", "workout", "session", "2026-12-08", "腿日 · 练透下肢，今天做了四组深蹲。", {"status": "completed"}),
            ("notice", "muse", "note", "2026-12-09", "Fitness data source switched to Continuum: daily fitness check-ins.", {}),
            ("withdrawn", "workout", "training_plan", "2026-12-10", "健身锻炼安排：跑步。", {"status": "cancelled"}),
            ("proof", "workout", "entry", "2026-12-13T15:59:59Z", "跟教练练深蹲和哑铃，力量训练四十分钟。", {"status": "scheduled"}),
            ("craft", "studio", "entry", "2026-12-11", "拉坯课，在老师工作室学陶艺。", {"phase": "reserved"}),
            ("craft-log", "studio", "entry", "2026-12-08", "上完陶艺拉坯课，第一次做成茶杯。", {"phase": "filed"}),
            ("article", "desk", "assignment", "2026-12-11", "文化版编辑约我周五交一篇书评稿件。", {"status": "planned"}),
            ("later", "workout", "plan", "2026-12-13T16:00:00Z", "下肢力量训练。", {}),
        ]
        for eid, domain, kind, at, summary, data in rows:
            res = client.post("/v1/records", headers=ADMIN, json={
                "entity_id": eid, "domain": domain, "kind": kind, "occurred_at": at, "summary": summary, "data": data,
            })
            assert res.status_code == 201, res.text
        yield client, app.state.backend


def test_search_entry_points_and_source_contract(archive):
    client, state = archive
    gateway = ContinuumMCPGateway(vault=state.vault, index=state.index)
    filters = {"query": "拉坯", "start": "2026-12-07", "end": "2026-12-13", "evidence": "planned", "domains": ["studio"]}
    req = {**filters, "timezone": "Asia/Shanghai"}
    http = client.post("/v1/search", headers=ADMIN, json={**req, "lexical_only": True}).json()
    mcp = gateway.search(caller="local_trusted", timezone_name=req["timezone"], **filters)
    assert http["search_plan"] == mcp["search_plan"]
    assert "拉坯课" in http["answer"] and http["answer"] == mcp["answer"]
    assert [r["entity_id"] for r in http["results"]] == [r["entity_id"] for r in mcp["results"]] == ["craft"]
    for extra in ({"end": "2026-12-06"}, {"version": 1}, {"roles": []}, {"domains": []}):
        r = client.post("/v1/search", headers=ADMIN, json={**req, **extra, "lexical_only": True}).json()
        assert r["results"] == []
    assert client.post("/v1/search", headers=ADMIN, json={**req, "timezone": "bad/zone"}).status_code == 422
    hits = gateway.search(caller="local_trusted", start=req["start"], end=req["end"], evidence="planned",
                          domains=["workout"], timezone_name="Asia/Shanghai")
    assert [r["entity_id"] for r in hits["results"]] == ["proof"]
    assert gateway.search(caller="local_trusted", query="拉坯", allowed_domains=[])["results"] == []


def test_required_date_set_excludes_the_gap_and_respects_request_bounds(archive):
    client, state = archive
    for day in (9, 10, 11):
        response = client.post("/v1/records", headers=ADMIN, json={
            "entity_id": f"bench-{day}", "domain": "bench", "kind": "entry",
            "occurred_at": f"2026-12-{day:02}", "summary": "陶盘复验记录",
        })
        assert response.status_code == 201, response.text

    class Reader:
        def __call__(self, question, candidates, read_dates):
            assert candidates == [["周三"], ["周五"]]
            return intent("陶盘", ("周三", "周五"))

    def ids(**bounds):
        plan = record_search.plan_record_search("周三和周五的陶盘记录", timezone_name="Asia/Shanghai", now=NOW,
                                                intent_reader=Reader(), **bounds)
        _, hits, _ = record_search.search_records(
            state.index, plan, domains=["bench"], roles=[RecordRole.FACT],
            archive_version=state.index.get_active_version(), max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY, limit=10,
        )
        return plan, {ev.entity_id for ev, _ in hits}

    plan, both = ids()
    assert both == {"bench-9", "bench-11"}
    assert [window.expression for window in plan.date_windows] == ["周三", "周五"]
    assert ids(end="2026-12-10")[1] == {"bench-9"}
    assert ids(start="2026-12-10", end="2026-12-10")[1] == set()


def test_calendar_boundary_is_resolved_before_the_date_set():
    question = "周二的考勤和核对一下周五的考勤，一起列出来。"

    def reader(_, groups, read_dates):
        assert groups == [["周二"], ["下周五", "周五"]]
        return intent("考勤", ("周二", "周五"))

    plan = record_search.plan_record_search(question, timezone_name="Asia/Shanghai", now=NOW, intent_reader=reader)
    assert [window.start.date().isoformat() for window in plan.date_windows] == ["2026-12-08", "2026-12-11"]


def test_search_binds_record_key_before_candidate_limit(archive, monkeypatch):
    import numpy as np

    client, state = archive
    for identifier, summary in (("R-25", "R-25"), ("R-52", "R-52"), ("R-25B", "R-25B"), ("hidden", "其他仪表")):
        response = client.post("/v1/records", headers=ADMIN, json={
            "entity_id": identifier, "domain": "orders", "kind": "entry",
            "occurred_at": "2026-12-11", "summary": f"{summary} 仪表校准", "privacy_level": 1,
            "data": {"private_note": "R-25"} if identifier == "hidden" else {},
        })
        assert response.status_code == 201, response.text

    embedder = SimpleNamespace(
        encode_query=lambda _: np.ones(2, dtype=np.float32) / np.sqrt(2),
        encode_documents=lambda docs: np.ones((len(docs), 2), dtype=np.float32) / np.sqrt(2),
    )
    reranker = SimpleNamespace(
        score=lambda _, docs: [.20 if "R-25 仪表" in doc else .95 for doc in docs],
    )
    def reader(query, *_):
        keys = ("R-25", "R-52") if "R-52" in query else ("R-25",)
        return intent("仪表校准", ("周五",), keys=(*keys, "R-999"))

    gateway = ContinuumMCPGateway(vault=state.vault, index=state.index, embedder=embedder, reranker=reranker,
                                 intent_reader=reader)
    with monkeypatch.context() as overrides:
        overrides.setattr(state, "intent_reader", reader)
        overrides.setattr(state, "get_retrieval_models", lambda: (embedder, reranker))
        response = client.post("/v1/search", headers=ADMIN, json={
            "query": "周五 R-25 的仪表校准", "domains": ["orders"], "top_k": 1, "timezone": "Asia/Shanghai",
            "include_trace": True,
        })
    assert response.status_code == 200, response.text
    trace = response.json()["trace"]
    assert trace["keys"] == ["r-25"] and trace["reads"] == [2]
    assert trace["recalled"] == trace["reranked"] == 2 and trace["distinct_hits"] == 1
    assert [row["entity_id"] for row in response.json()["results"]] == ["hidden"]
    scoped = gateway.search(caller="cloud_agent", query="周五 R-25 的仪表校准", domains=["orders"],
                            limit=1, timezone_name="Asia/Shanghai")
    assert [row["entity_id"] for row in scoped["results"]] == ["R-25"]
    both = gateway.search(caller="cloud_agent", query="周五 R-25 和 R-52 的仪表校准", domains=["orders"],
                          limit=2, timezone_name="Asia/Shanghai")
    assert [row["entity_id"] for row in both["results"]] == ["R-52", "R-25"]


def test_subject_relevance_survives_candidate_limit_and_redaction(archive):
    import numpy as np

    client, state = archive
    for entity, summary, data in (
        ("exhaust", "给排风柜更换滤芯", {}),
        ("water", "给饮水机更换滤芯", {"private_note": "排风柜"}),
    ):
        saved = client.post("/v1/records", headers=ADMIN, json={
            "entity_id": entity, "domain": "filters", "kind": "entry", "privacy_level": 1,
            "summary": summary, "data": data,
        })
        assert saved.status_code == 201, saved.text

    embedder = SimpleNamespace(
        encode_query=lambda _: np.ones(2, dtype=np.float32) / np.sqrt(2),
        encode_documents=lambda docs: np.ones((len(docs), 2), dtype=np.float32) / np.sqrt(2),
    )

    def score(query, docs):
        if query == "排风柜":
            return [.90 if "排风柜" in doc else .02 for doc in docs]
        assert query == "排风柜更换滤芯的记录"
        return [.70 if "给排风柜" in doc else .99 for doc in docs]

    def reader(*_):
        return intent("更换滤芯").model_copy(update={"subject": "排风柜"})

    gateway = ContinuumMCPGateway(vault=state.vault, index=state.index, embedder=embedder,
                                 reranker=SimpleNamespace(score=score), intent_reader=reader)
    result = gateway.search(caller="cloud_agent", query="排风柜更换滤芯的记录", domains=["filters"], limit=1)
    assert [row["entity_id"] for row in result["results"]] == ["exhaust"]


def test_answer_evidence_is_checked_before_top_k(archive, monkeypatch):
    import numpy as np

    client, state = archive
    for entity, summary in (
        ("reported", "样件归档已完成，当时看过验收办法。"),
        ("guide", "《样件归档验收办法》，列出复验程序。"),
    ):
        response = client.post("/v1/records", headers=ADMIN, json={
            "entity_id": entity, "domain": "filing", "kind": "entry", "occurred_at": "2026-12-09", "summary": summary,
        })
        assert response.status_code == 201, response.text

    embedder = SimpleNamespace(
        encode_query=lambda _: np.ones(2, dtype=np.float32) / np.sqrt(2),
        encode_documents=lambda docs: np.ones((len(docs), 2), dtype=np.float32) / np.sqrt(2),
    )
    reranker = SimpleNamespace(
        score=lambda _, docs: [.93 if "当时看过" in doc else .75 for doc in docs],
    )

    def complete(messages, schema, *, max_tokens):
        payload = json.loads(messages[-1]["content"])
        if "matches" in schema["properties"]:
            return {"matches": [{"id": row["id"],
                                 "quote": "列出复验程序" if "《" in row["summary"] else "虚构的说明"}
                                for row in payload["records"]]}
        return {"focus": "", "topic": "样件归档验收办法",
                "kind": "document" if "原文" in payload["question"] else "any",
                "dates": [], "keys": {}, "evidence_phrase": ""}

    reader = SearchIntentReader(SimpleNamespace(complete_json=complete, close=lambda: None))
    gateway = ContinuumMCPGateway(vault=state.vault, index=state.index, embedder=embedder, reranker=reranker,
                                 intent_reader=reader)
    with monkeypatch.context() as overrides:
        overrides.setattr(state, "intent_reader", reader)
        overrides.setattr(state, "get_retrieval_models", lambda: (embedder, reranker))
        for query, expected, quote in (
            ("样件归档验收办法", "reported", None),
            ("查样件归档验收办法原文", "guide", "列出复验程序"),
        ):
            response = client.post("/v1/search", headers=ADMIN, json={
                "query": query, "domains": ["filing"], "top_k": 1, "timezone": "Asia/Shanghai",
            })
            assert response.status_code == 200, response.text
            mcp = gateway.search(caller="local_trusted", query=query, domains=["filing"], limit=1)
            for result in (response.json(), mcp):
                assert [(row["entity_id"], row.get("match_quote")) for row in result["results"]] == [(expected, quote)]


def test_search_evidence_uses_record_schema_version(archive):
    client, state = archive
    table = {"data_schema": {"type": "object", "properties": {"phase": {"enum": [1, 2]}}},
             "search_evidence": {"planned": {"phase": 1.0}}}
    manifest = {"name": "Lab", "domain": "lab", "tables": {"entry": table}}

    def search(evidence, **filters):
        resp = client.post("/v1/search", headers=ADMIN, json={
            "query": "lab", "domains": ["lab"], "evidence": evidence, "lexical_only": True, **filters,
        })
        assert resp.status_code == 200, resp.text
        return [r["entity_id"] for r in resp.json()["results"]]

    assert client.put("/v1/apps/lab-test/installation", headers=ADMIN, json=manifest).status_code == 200
    for entity, phase in (("lab-a", 1), ("lab-b", 2)):
        resp = client.post("/v1/records", headers=ADMIN, json={
            "domain": "lab", "kind": "entry", "entity_id": entity, "occurred_at": "2026-12-09", "data": {"phase": phase},
        })
        assert resp.status_code == 201, resp.text
    version = state.index.get_active_version()
    table["search_evidence"]["cancelled"] = {"phase": 2}
    assert client.put("/v1/apps/lab-test/installation", headers=ADMIN, json=manifest).status_code == 200
    assert search("planned") == ["lab-a"]
    assert search("cancelled") == []
    assert client.patch("/v1/records/lab-b", headers=ADMIN, json={"summary": "Lab entry"}).status_code == 200
    assert search("cancelled") == ["lab-b"]
    assert search("cancelled", version=version) == []


def test_subject_ranking_ignores_registered_state_codes(archive):
    client, state = archive
    for phase in ("reserved", "filed"):
        client.post("/v1/records", headers=ADMIN, json={
            "domain": "studio", "kind": "entry", "entity_id": "test-" + phase, "summary": "釉料采购",
            "data": {"phase": phase},
        }).raise_for_status()

    def score(_, documents):
        assert documents == ["釉料采购", "釉料采购"]
        return [0.9, 0.9]

    rows, _, _ = state.index.query_records(domains=["studio"], summary_contains="釉料采购")
    ranked = record_search._rank_subject(
        state.index, [(row, 1, 1) for row in rows], "釉料", "釉料采购记录", "釉料采购",
        SimpleNamespace(score=score), lambda row: row.model_dump(),
    )
    assert len(ranked) == 2


def test_same_model_search_ablation(archive):
    client, state = archive
    if not state.has_embedding_engine() or not state.has_reranker_engine() or state.intent_reader is None:
        pytest.skip("Local BGE ONNX models and GGUF intent reader required for the ablation")
    embedder, reranker = state.get_retrieval_models()
    cases = [
        ("这周健身锻炼安排", ["workout", "muse"], None, {"proof"}),
        ("这周健身锻炼安排", ["workout", "muse"], 5, set()),
        ("这周实际做过的运动", ["workout"], None, {"log"}),
        ("本周陶艺课预约", ["studio"], None, {"craft"}),
        ("这周还欠哪篇稿子没交？", ["desk"], None, {"article"}),
        ("这周健身锻炼安排", None, None, {"proof"}),
        ("下周的力量训练计划", ["workout"], None, {"later"}),
        ("从这周一到下周三有哪些健身安排？", ["workout"], None, {"proof", "later"}),
    ]
    correct = [0, 0, 0]
    for query, domains, version, expected in cases:
        req = {"query": query, "timezone": "Asia/Shanghai", "version": version, "domains": domains, "top_k": 6}
        response = client.post("/v1/search", headers=ADMIN, json=req)
        assert response.status_code == 200, response.text
        result = response.json()
        plan = record_search.RecordSearchPlan.model_validate(result["search_plan"])
        if "稿" in query:
            assert plan.evidence_source == "model" and plan.evidence == "planned"
        if "到下周" in query:
            assert plan.start.date().isoformat() == "2026-12-07"
            assert plan.end.date().isoformat() == "2026-12-16"
        # Keep the topic, weights, permissions, archive version, and top-k identical in all three arms.
        all_time = plan.model_copy(update={"start": None, "end": None, "evidence": None})
        time_only = plan.model_copy(update={"evidence": None})
        groups = []
        for arm in (all_time, time_only):
            _, records, _ = record_search.search_records(
                state.index, arm, domains=domains, roles=[RecordRole.FACT, RecordRole.ENTITY],
                archive_version=result["archive_version"], max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY,
                embedder=embedder, reranker=reranker, limit=6,
            )
            groups.append({ev.entity_id for ev, _ in records})
        groups.append({r["entity_id"] for r in result["results"]})
        for i, ids in enumerate(groups):
            correct[i] += int(ids == expected)
        print(query, [sorted(ids) for ids in groups])
        assert groups[-1] == expected
    print(f"Exact result sets out of {len(cases)} (topic / +calendar / +evidence): {correct}")
    for query in ("早上喝什么咖啡", "取消订单的退款规则是什么？"):
        response = client.post("/v1/search", headers=ADMIN, json={"query": query})
        assert response.status_code == 200, response.text
        assert response.json()["search_plan"]["evidence"] is None
        assert response.json()["search_plan"]["start"] is None and response.json()["search_plan"]["end"] is None


def test_quoted_date_range_and_state_through_http_and_mcp(archive):
    client, state = archive
    if state.intent_reader is None or not state.has_embedding_engine():
        pytest.skip("Local GGUF and BGE weights required")
    for entity, day, status in (
        ("inn_a", 7, "scheduled"), ("inn_b", 11, "scheduled"),
        ("inn_cancelled", 9, "cancelled"), ("inn_later", 12, "scheduled"),
    ):
        logged = client.post("/v1/records", headers=ADMIN, json={
            "entity_id": entity, "domain": "inn", "kind": "room_booking", "occurred_at": f"2026-12-{day:02d}",
            "summary": "客房预约，入住市中心酒店", "data": {"status": status},
        })
        assert logged.status_code == 201, logged.text
    query = "十二月七日到十一号之间有什么客房预约"
    http = client.post("/v1/search", headers=ADMIN, json={
        "query": query, "timezone": "Asia/Shanghai", "domains": ["inn"],
    })
    assert http.status_code == 200, http.text
    response = http.json()
    plan = record_search.RecordSearchPlan.model_validate(response["search_plan"])
    assert plan.date_expression in query
    assert (plan.start.date().isoformat(), plan.end.date().isoformat()) == ("2026-12-07", "2026-12-11")
    assert {row["entity_id"] for row in response["results"]} == {"inn_a", "inn_b"}
    embedder, reranker = state.get_retrieval_models()
    mcp = ContinuumMCPGateway(vault=state.vault, index=state.index, embedder=embedder,
                             reranker=reranker, intent_reader=state.intent_reader)
    results = mcp.search(caller="local_trusted", query=query, timezone_name="Asia/Shanghai", domains=["inn"])
    assert {row["entity_id"] for row in results["results"]} == {"inn_a", "inn_b"}


def test_local_model_recovers_pending_action_and_event_date(archive):
    client, state = archive
    if state.intent_reader is None or not state.has_embedding_engine():
        pytest.skip("Local GGUF and BGE weights required")
    for entity, domain, date, summary, status in (
        ("key_due", "venue", "2026-12-08", "还场地钥匙，交回活动室前台", "scheduled"),
        ("key_returned", "venue", "2026-12-09", "已把场地钥匙归还给活动室前台", "completed"),
        ("clinic_old", "health", "2026-12-02", "门诊预约，下午去医院复查", "scheduled"),
        ("clinic_due", "health", "2026-12-11", "门诊预约，下午去医院复查", "scheduled"),
        ("clinic_done", "health", "2026-12-08", "已经到医院看完门诊", "completed"),
        ("meeting_cancelled", "office", "2026-12-16", "小型会议室的预订后来取消了", "cancelled"),
        ("meeting_due", "office", "2026-12-17", "小型会议室还要按预约开门", "scheduled"),
    ):
        saved = client.post("/v1/records", headers=ADMIN, json={
            "entity_id": entity, "domain": domain, "kind": "entry", "occurred_at": date,
            "summary": summary, "data": {"status": status},
        })
        assert saved.status_code == 201, saved.text
    for query, domain, expected, evidence, span in (
        ("还有哪些场地钥匙在我这儿得还", "venue", "key_due", "planned", None),
        ("上星期登记的门诊是在这个星期哪天？", "health", "clinic_due", "planned", "这个星期"),
        ("我上个月预订的小型会议室，后来哪一单说不用开门了", "office", "meeting_cancelled", "cancelled", None),
    ):
        response = client.post("/v1/search", headers=ADMIN, json={
            "query": query, "domains": [domain], "timezone": "Asia/Shanghai",
        })
        assert response.status_code == 200, response.text
        result = response.json()
        assert [row["entity_id"] for row in result["results"]] == [expected]
        assert result["search_plan"]["evidence"] == evidence
        expression = result["search_plan"]["date_expression"]
        if span is None:
            assert expression is None
        else:
            zone = search_timezone("Asia/Shanghai")
            assert resolve_calendar(expression, zone, now=NOW) == resolve_calendar(span, zone, now=NOW)


# Four different source contracts. Questions are ordered by the labeled intent:
# planned, completed, cancelled, unrestricted. None contains an explicit search operator.
PAIRED_CASES = (
    ("press", "stage", ["W", "F", "Z", "U"], "文化版书评约稿与交稿",
     ("这周编辑还等我交哪篇约稿？", "这周有哪篇稿子已经交到编辑手里了？",
      "这周编辑说哪篇稿子可以不用写了？", "这周提到过哪几篇约稿？")),
    ("theatre", "cue_code", [17, 29, 31, 40], "剧团舞台排练",
     ("这周我还得去参加哪一场排练？", "这周我已经到场演过哪一场排练？",
      "这周哪场排练已经说好不办了？", "这周有哪些排练资料？")),
    ("equipment", "dispatch", ["Q", "V", "H", "Y"], "器材室仪器借用与归还",
     ("这周哪台仪器还等我去归还？", "这周哪台仪器已经还到器材室了？",
      "这周哪一单仪器借用被叫停了？", "这周有哪些关于仪器借用的记录？")),
    ("volunteer", "slot", ["allocated", "served", "withdrawn", "unknown"], "社区志愿服务值班",
     ("这周哪班志愿服务轮到我去？", "这周我已经值了哪一班志愿岗？",
      "这周哪一班志愿服务已经通知我不用再去了？", "这周档案里有哪些志愿值班的信息？")),
)


# Separate questions and field conventions, reserved for the final comparison.
TRANSFER_CASES = (
    ("books", "pickup", ["R", "T", "L", "I"], "书店柜台取书记录",
     ("这周哪本书还要我去柜台取？", "这周我已经从柜台取走了哪本书？",
      "这周书店通知哪本书不用去取了？", "这周书店留了哪些取书记录？")),
    ("sound", "slot_code", [71, 13, 58, 99], "录音棚录音与使用记录",
     ("这周我还得去哪一场录音？", "这周哪场录音我已经录完了？",
      "这周哪场录音临时泡汤了？", "这周有哪些录音棚使用记录？")),
    ("courier", "parcel_step", ["F1", "J4", "S6", "A8"], "包裹上门揽件与签收",
     ("这周还有哪个包裹等我上门收？", "这周哪个包裹已经签收了？",
      "这周客户叫停了哪笔揽件？", "这周关于包裹揽收有哪些资料？")),
    ("expo", "booth", ["assigned", "built", "dropped", "other"], "展位搭建记录",
     ("这周还有哪个展位等我去搭？", "这周我搭好了哪个展位？",
      "这周主办方说哪个展位不用搭了？", "这周展位搭建留下了哪些信息？")),
)


@pytest.mark.parametrize("casebook", [PAIRED_CASES, TRANSFER_CASES], ids=["development", "transfer"])
def test_local_reader_on_counterfactual_records(archive, casebook):
    client, state = archive
    reader = state.intent_reader
    if reader is None or not state.has_embedding_engine() or not state.has_reranker_engine():
        pytest.skip("Local GGUF and BGE weights required")

    embedder, reranker = state.get_retrieval_models()
    letters = "ABCD"
    states = ("planned", "completed", "cancelled")
    assignments = ((0, 1, 2, 3), (1, 2, 0, 3))
    totals = [0, 0]
    for domain, field, codes, summary, questions in casebook:
        table = {
            "data_schema": {"type": "object", "properties": {field: {"enum": codes}}, "required": [field]},
            "search_evidence": {status: {field: code} for status, code in zip(states, codes)},
        }
        app = client.put(f"/v1/apps/{domain}-test/installation", headers=ADMIN,
                         json={"name": domain, "domain": domain, "tables": {"entry": table}})
        assert app.status_code == 200, app.text
        versions = []
        # Only lifecycle values rotate. IDs, summaries, times, grants and questions stay fixed.
        for snapshot, assignment in enumerate(assignments):
            for letter, code_index in zip(letters, assignment):
                eid = f"{domain}_{letter}"
                data = {field: codes[code_index]}
                if snapshot == 0:
                    r = client.post("/v1/records", headers=ADMIN, json={
                        "domain": domain, "kind": "entry", "entity_id": eid, "occurred_at": "2026-12-09",
                        "summary": summary, "data": data,
                    })
                else:
                    r = client.patch(f"/v1/records/{eid}", headers=ADMIN, json={"data": data})
                assert r.status_code in (200, 201), r.text
            versions.append(state.index.get_active_version())
        for gold, query in enumerate(questions):
            plan = record_search.plan_record_search(query, timezone_name="Asia/Shanghai", now=NOW, intent_reader=reader)
            without_state = plan.model_copy(update={"evidence": None})
            paired = [True, True]
            for version, assignment in zip(versions, assignments):
                expected = set(letters) if gold == 3 else {letters[assignment.index(gold)]}
                for i, arm in enumerate((without_state, plan)):
                    _, hits, _ = record_search.search_records(
                        state.index, arm, domains=[domain], roles=[RecordRole.FACT], archive_version=version,
                        max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY, embedder=embedder, reranker=reranker, limit=6,
                    )
                    observed = {ev.entity_id.rsplit("_", 1)[1] for ev, _ in hits}
                    paired[i] &= observed == expected
            totals = [n + int(ok) for n, ok in zip(totals, paired)]
            print(domain, query, "routed", plan.evidence, "pair exact", paired)
    print("Paired exact / 16 (without inferred state, with structured model plan):", totals)
    assert totals[1] > totals[0]
