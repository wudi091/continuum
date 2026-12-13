import json

from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app


def install(client, domain, properties, **options):
    table = {"data_schema": {"type": "object", "properties": {
        key: {"type": value} if isinstance(value, str) else value for key, value in properties.items()
    }}, **options}
    client.put(f"/v1/apps/{domain}/installation", json={
        "domain": domain, "name": domain, "tables": {"entry": table},
    }).raise_for_status()


def add(client, domain, key, data, date="2026-03-01", privacy=1):
    client.post("/v1/records", json={"domain": domain, "kind": "entry", "entity_id": key,
                "data": data, "privacy_level": privacy, "occurred_at": date}).raise_for_status()


def ask(client, question, headers=None, **options):
    result = client.post("/v1/search", headers=headers, json={"query": question, "timezone": "Asia/Shanghai", **options})
    result.raise_for_status()
    return result.json()


def projects(client):
    install(client, "projects", {"name": "string", "aliases": "array"})
    install(client, "ledger", {"project_code": "string", "amount": "integer",
                               "direction": {"type": "string", "enum": ["in", "out"]}},
            search_fields={"amount": {"description": "支出金额", "sum_unit": "元"}})
    install(client, "work", {"task_id": "string", "hours": "integer"})
    install(client, "tasks", {"title": "string", "project": "string", "stage": "string", "code": "string"},
            search_evidence={"planned": {"stage": "todo"}, "completed": {"stage": "done"}})
    add(client, "projects", "p1", {"name": "Orion", "aliases": ["A", "shared"]}, "2024-01-01")
    add(client, "projects", "p2", {"name": "Nova", "aliases": ["B", "shared"]}, "2024-01-01")
    for i, (code, amount) in enumerate([("A", 20), ("A", 30), ("B", 41), ("shared", 100)]):
        add(client, "ledger", f"bill{i}", {"amount": amount, "project_code": code, "direction": "out"})
    add(client, "ledger", "income", {"amount": 1000, "project_code": "B", "direction": "in"})
    add(client, "ledger", "old", {"amount": 800, "project_code": "B", "direction": "out"}, "2026-02-01")
    for i, (name, stage) in enumerate([("Orion", "todo"), ("A", "done"), ("B", "todo")]):
        add(client, "tasks", f"t{i}", {"project": name, "stage": stage, "title": f"Task {i}", "code": f"T{i}"})
        add(client, "work", f"w{i}", {"task_id": f"T{i}", "hours": i + 2})


def test_natural_report_ranks_sums_and_grounds_tasks_at_one_snapshot(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        projects(client)
        question = "2026年3月哪个项目花钱最多？投入了多少工时？有哪些任务还没完成？"
        result = ask(client, question)
        assert all(part in result["answer"] for part in ("Orion", "支出最高", "50 元", "5 小时", "Task 0", "未计入"))
        answer = result["structured"]
        assert answer["operation"] == "report" and answer["total_groups"] == 2
        group, = answer["groups"]
        assert group["key"] == "p1" and group["label"] == "Orion"
        assert [m["value"] for m in group["metrics"].values()] == [50, 5, 1]
        assert answer["issues"] == {"ambiguous": 1}
        assert answer["columns"]["m0"]["unit"] == "元"
        assert [r["entity_id"] for r in result["results"]] == ["t0"]
        query = answer["query"]
        assert [s["domain"] for s in query["metrics"]["m1"]["links"]] == ["tasks", "projects"]
        assert query["version"] == result["archive_version"]
        add(client, "ledger", "tie", {"project_code": "B", "amount": 9, "direction": "out"})
        tied = ask(client, question)
        assert tied["structured"]["matched_groups"] == 2
        assert "并列最高" in tied["answer"] and "Nova" in tied["answer"]
        assert {r["entity_id"]: r["group_key"] for r in tied["results"]} == {"t0": "p1", "t2": "p2"}
        assert ask(client, question, version=query["version"]) == result
        details = client.post("/v1/records/aggregate", json={**query, "details": {"key": "p1"}}).json()
        assert len(details["records"]) == 5
        assert ask(client, question, end="2026-02-01")["structured"]["operation"] == "unresolved"
        assert ask(client, question, lexical_only=True)["mode"] != "report"
        token = client.post("/v1/apps", json={"app_id": "limited", "name": "Limited",
                            "allowed_domains": ["ledger", "work", "projects"]}).json()["api_token"]
        limited = ask(client, question, headers={"Authorization": "Bearer " + token})
        assert limited["structured"]["operation"] == "unresolved" and not limited["results"]
        assert "tasks" not in str(limited)
        install(client, "other", {"project": "string", "cost": "integer"})
        assert ask(client, question)["structured"]["operation"] == "unresolved"


def test_report_uses_installed_labels_and_rejects_unsupported_bindings(tmp_path):
    class Model:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            assert "private warehouse" not in str(messages)
            fields = json.loads(messages[-1]["content"])["目录"]
            sales = next(key for key, description in fields.items() if "销售额" in description)
            return {phrase: sales if phrase == "成交额" else "f999" for phrase in schema["properties"]}

    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False, search_model=Model())
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        install(client, "shop", {"shop_id": {"type": "integer", "title": "门店编号"},
                                 "sales": {"type": "integer", "title": "销售额"}})
        install(client, "footfall", {"store": {"type": "integer", "title": "门店"},
                                     "visitors": {"type": "integer", "title": "客流量"}})
        add(client, "shop", "sale", {"shop_id": 7, "sales": 50})
        add(client, "footfall", "count", {"store": 7, "visitors": 130})
        install(client, "hidden", {"store": {"type": "integer", "title": "门店"},
                                   "secret": {"type": "integer", "title": "private warehouse"}})
        scope = ["shop", "footfall"]
        report = ask(client, "按门店汇总销售额和客流量", domains=scope)["structured"]
        assert ask(client, "各门店的销售额和客流量", domains=scope)["structured"] == report
        assert [metric["value"] for metric in report["groups"][0]["metrics"].values()] == [50, 130]
        assert report["model_assisted"] is False
        assert report["bindings"]["m0"]["match"] == "field"
        # A model may only bind a phrase to a field from the authorized catalog.
        guessed = ask(client, "按门店汇总成交额和客流量", domains=scope)["structured"]
        assert guessed["model_assisted"] and guessed["groups"] == report["groups"]
        assert guessed["bindings"]["m0"]["match"] == "model"
        assert guessed["bindings"]["m1"]["match"] == "field"
        invalid = ask(client, "按门店汇总折扣和客流量", domains=scope)["structured"]
        assert invalid["operation"] == "unresolved"
        install(client, "second", {"store": {"type": "integer", "title": "门店"},
                                   "amount_sold": {"type": "integer", "title": "销售额"}})
        add(client, "second", "other_sale", {"store": 7, "amount_sold": 30})
        question = "按门店汇总成交额和客流量"
        scope.append("second")
        prompt = ask(client, question, domains=scope)["structured"]["clarification"]
        assert {s["domain"] for s in prompt["sources"]} == {"shop", "second"}
        selected = next(s for s in prompt["sources"] if s["domain"] == "second")
        answer = ask(client, question, domains=scope, report_sources={"成交额": selected})["structured"]
        assert answer["bindings"]["m0"]["match"] == "model_selected"
        assert answer["groups"][0]["metrics"]["m0"]["value"] == 30


def test_report_reuses_only_the_callers_saved_path_and_rechecks_permissions(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        install(client, "projects", {"name": "string", "aliases": "array"})
        install(client, "legacy", {"ref": "string", "amount": "integer"})
        install(client, "work", {"project": "string", "hours": "integer"})
        add(client, "projects", "p", {"name": "Atlas", "aliases": ["A"]})
        add(client, "legacy", "expense", {"ref": "A", "amount": 32})
        add(client, "work", "time", {"project": "Atlas", "hours": 6})
        question = "按项目汇总支出和工时"
        assert ask(client, question)["structured"]["operation"] == "unresolved"
        metric = {"domain": "legacy", "kind": "entry", "op": "sum", "field": "amount", "group_by": "ref",
                  "links": [{"domain": "projects", "kind": "entry", "match": ["aliases"]}]}
        client.put("/v1/kv/admin/report:custom", json={"value": {"metrics": {"m0": metric}}}).raise_for_status()
        answer = ask(client, question)["structured"]
        assert [m["value"] for m in answer["groups"][0]["metrics"].values()] == [32, 6]
        assert answer["bindings"]["m0"]["saved_route"]
        limited = ask(client, question, domains=["legacy", "work"])
        assert limited["structured"]["operation"] == "unresolved"
        token = client.post("/v1/apps", json={"app_id": "viewer", "name": "Viewer",
                            "allowed_domains": ["legacy", "work", "projects"]}).json()["api_token"]
        other = ask(client, question, headers={"Authorization": "Bearer " + token})
        assert other["structured"]["operation"] == "unresolved"
        client.delete("/v1/kv/admin/report:custom").raise_for_status()
        assert ask(client, question)["structured"]["operation"] == "unresolved"


def test_report_applies_row_conditions_then_group_operations_and_ranking(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        projects(client)

        def values(question):
            answer = ask(client, "2026年3月" + question)["structured"]
            assert answer["operation"] == "report", answer
            return {g["label"]: [m["value"] for m in g["metrics"].values()] for g in answer["groups"]}

        assert values("哪个项目最耗时间，花了多少钱？") == {"Orion": [5, 50]}
        assert values("按项目统计最大单笔支出和平均工时") == {"Orion": [30, 2.5], "Nova": [41, 4]}
        assert values("按项目汇总单笔超过25元的支出和全部工时") == {"Orion": [30, 5], "Nova": [41, 4]}
        assert values("按项目汇总支出和工时，只要工时大于4小时的项目") == {"Orion": [50, 5]}
        assert values("按项目统计支出和工时，工时在四小时以上，支出四十五元以下") == {"Nova": [41, 4]}
        assert values("按项目统计支出和工时，支出不到一万元，工时满五个小时") == {"Orion": [50, 5]}
        assert values("哪些项目单笔超过25元的支出高于中位数，工时偏低？") == {"Nova": [41, 4]}
        mixed = ask(client, "2026年3月哪些项目工时超过3小时且支出低于均值？")["structured"]
        assert mixed["query"]["relative"]["conditions"] == {"m1": "lt"}
        assert mixed["query"]["having"] == {"m0": {"gt": 3}}
        assert [row["label"] for row in mixed["groups"]] == ["Nova"]
        assert values("按项目统计收入和工时") == {"Orion": [None, 5], "Nova": [1000, 4]}
        assert values("按项目统计每小时支出和任务完成率") == {"Orion": [10, 50], "Nova": [10.25, 0]}
        assert values("只看A项目的支出和工时") == {"Orion": [50, 5]}
        assert values("按项目汇总支出和工时，排除Nova") == {"Orion": [50, 5]}
        assert values("支出最多的项目是哪一个？它用了多少工时？") == {"Orion": [50, 5]}
        for query in ("交通费和工时", "工资支出", "工时，只看shared", "支出和工时，不含交通费"):
            assert ask(client, "按项目汇总" + query)["structured"]["operation"] == "unresolved"

        add(client, "ledger", "equal", {"amount": 30, "project_code": "A", "direction": "out"})
        report = ask(client, "2026年3月按项目统计最大单笔支出和最小单笔支出，只看Orion")["structured"]
        details = client.post("/v1/records/aggregate", json={**report["query"], "details": {"key": "p1"}}).json()
        records = {r["event_id"]: r["entity_id"] for r in details["records"]}
        for cell, expected in zip(report["groups"][0]["metrics"].values(), ({"bill1", "equal"}, {"bill0"}), strict=True):
            assert cell["count"] == 3
            assert {records[key] for key in cell["sample_event_ids"]} == expected


def test_report_clarifies_each_ambiguous_source_and_rechecks_followups(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        projects(client)
        question = "2026年3月按项目统计支出和工时"
        initial = ask(client, question)["search_plan"]
        install(client, "other", {"project": "string", "cost": {"type": "integer", "title": "支出"}, "hours": "integer"})
        add(client, "other", "extra", {"project": "Orion", "cost": 90, "hours": 10})
        follow = ask(client, "只看前1名", previous_query=question, report_sources=initial["report_sources"])
        assert [m["value"] for m in follow["structured"]["groups"][0]["metrics"].values()] == [50, 5]
        result = ask(client, question)
        choices = {}
        for phrase, domain in (("支出", "other"), ("工时", "work")):
            prompt = result["structured"]["clarification"]
            assert prompt["phrase"] == phrase and result["search_plan"]["report_sources"] == choices
            assert len(prompt["sources"]) == 2
            choices[phrase] = next(s for s in prompt["sources"] if s["domain"] == domain)
            result = ask(client, question, report_sources=choices)
        assert [m["value"] for m in result["structured"]["groups"][0]["metrics"].values()] == [90, 5]
        assert result["structured"]["bindings"]["m0"]["match"] == "selected"
        context = {"previous_query": question, "report_sources": result["search_plan"]["report_sources"]}
        assert ask(client, "只看前1名", **context)["structured"]["groups"][0]["label"] == "Orion"
        assert "clarification" in ask(client, "按项目汇总支出", **context)["structured"]
        limited = ask(client, "环比", domains=["ledger", "projects", "tasks", "work"], **context)
        assert limited["structured"]["operation"] == "unresolved" and "other" not in str(limited)
        forged = {"支出": choices["工时"], "工时": choices["工时"]}
        assert ask(client, question, report_sources=forged)["structured"]["operation"] == "unresolved"


def test_followup_replans_visible_periods_and_unit_conversions(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        install(client, "ledger", {"project": "string", "amount": "integer",
                                   "category": {"type": "string", "enum": ["交通", "餐饮"]}},
                search_fields={"amount": {"description": "支出", "sum_unit": "元"}})
        install(client, "logs", {"project": "string", "minutes": "integer"})
        for i, (date, value, category) in enumerate([("2024-03-01", 40, "交通"), ("2025-02-28", 20, "交通"),
                                                    ("2025-03-01", 50, "交通"), ("2025-03-02", 10, "餐饮")]):
            add(client, "ledger", f"bill{i}", {"project": "A", "amount": value, "category": category}, date)
        add(client, "logs", "work", {"project": "A", "minutes": 90}, "2025-03-01")
        add(client, "logs", "zero", {"project": "B", "minutes": 0}, "2025-03-01")
        add(client, "ledger", "bill4", {"project": "B", "amount": 1, "category": "餐饮"}, "2025-03-01")
        previous = "2025年3月按项目统计支出和工时"

        def follow(phrase):
            return ask(client, phrase, previous_query=previous)["structured"]

        for mode, baseline, change in (("同比", 40, 50), ("环比", 20, 200)):
            group = follow(mode)["groups"][0]["metrics"]["m0"]
            assert (group["value"], group["previous"], group["change_percent"]) == (60, baseline, change)
        assert follow("那2025年2月呢？")["groups"][0]["metrics"]["m0"]["value"] == 20
        assert follow("把交通费排除掉")["groups"][0]["metrics"]["m0"]["value"] == 10
        assert follow("只看前1名")["matched_groups"] == 1
        assert follow("只要工时超过1小时的项目")["matched_groups"] == 1
        assert ask(client, "环比", previous_query=previous, domains=["logs"])["structured"]["operation"] == "unresolved"
        answer = ask(client, "2025年3月按项目汇总每小时的支出和交通费")["structured"]
        assert [g["metrics"]["m0"]["value"] for g in answer["groups"]] == [40, None]
        hourly = answer["groups"][0]["metrics"]["m0"]
        assert (hourly["numerator"], hourly["denominator"], answer["query"]["ratios"]["m0"]["factor"]) == (60, 90, 60)
        assert answer["groups"][1]["metrics"]["m0"]["reason"] == "zero_denominator"
        assert answer["bindings"]["m1"]["match"] == "category"
        assert answer["groups"][0]["metrics"]["m1"]["value"] == 50
        replay = client.post("/v1/records/aggregate", json=answer["query"]).json()
        assert replay["groups"][0]["metrics"]["m0"]["value"] == 40


def test_report_preserves_fen_thresholds_and_full_february_across_leap_years(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        install(client, "bills", {"project": "string", "amount_fen": "integer"})
        add(client, "bills", "one", {"project": "A", "amount_fen": 29}, "2025-02-01")
        add(client, "bills", "old", {"project": "A", "amount_fen": 16}, "2024-02-29")
        for phrase in ("单笔不超过0.29元的支出", "支出，只要支出等于0.29元的项目"):
            group, = ask(client, "2025年2月按项目统计" + phrase)["structured"]["groups"]
            assert group["metrics"]["m0"]["value"] == 29
        group, = ask(client, "2025年2月按项目统计支出同比")["structured"]["groups"]
        assert group["metrics"]["m0"]["previous"] == 16


def test_partial_values_are_traceable_but_do_not_decide_rank_threshold_or_change(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        projects(client)
        add(client, "ledger", "missing", {"project_code": "A", "direction": "out"})
        add(client, "ledger", "before", {"project_code": "A", "direction": "out", "amount": 20}, "2026-02-10")
        add(client, "ledger", "old_missing", {"project_code": "B", "direction": "out"}, "2026-02-10")
        question = "2026年3月按项目汇总支出和每小时支出"
        result = ask(client, question + "环比")
        assert "支出暂时无法确定" in result["answer"] and "50 元" not in result["answer"]
        answer = result["structured"]
        assert answer["coverage"]["m0"] == {"included": 3, "filtered": 1, "missing": 1, "excluded_groups": 0}
        assert answer["ungrouped"]["m0"] == 1
        first, second = [g["metrics"] for g in answer["groups"]]
        assert first["m0"]["value"] == 50 and first["m0"]["reason"] == "missing_values"
        assert first["m1"]["value"] is None and first["m1"]["reason"] == "missing_values"
        assert first["m0"]["change_reason"] == "current_incomplete"
        assert second["m0"]["change_reason"] == "previous_incomplete"
        assert first["m0"]["change_percent"] is second["m0"]["change_percent"] is None
        page = client.post("/v1/records/aggregate", json={**answer["query"], "details": {"key": "p1"}}).json()
        row = next(r for r in page["records"] if r["entity_id"] == "missing")
        assert row["missing_metrics"] == ["m0", "m1_top"]
        ranked = ask(client, "2026年3月哪个项目支出最多")["structured"]
        assert ranked["ranking"]["incomplete"] == 1 and ranked["groups"][0]["label"] == "Nova"
        filtered = ask(client, question + "，只要支出超过45元的项目")["structured"]
        assert filtered["group_filter"] == {"incomplete": 1, "rejected": 1} and not filtered["groups"]


def test_bad_model_choice_does_not_poison_later_queries(tmp_path):
    class Model:
        calls = 0

        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            self.calls += 1
            return {phrase: "f999" if self.calls == 1 else "f0" for phrase in schema["properties"]}

    model = Model()
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False, search_model=model)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        install(client, "work", {"project": "string", "hours": "integer"})
        add(client, "work", "one", {"project": "A", "hours": 2})
        question = "按项目汇总人力时数"
        assert ask(client, question)["structured"]["operation"] == "unresolved"
        for _ in range(2):
            answer = ask(client, question)["structured"]
            assert answer["model_assisted"] and answer["groups"][0]["metrics"]["m0"]["value"] == 2
        assert model.calls == 2
        assert ask(client, "按项目汇总支出")["structured"]["operation"] == "unresolved"


def test_sentence_reader_uses_visible_measures_and_verifies_quotes_and_conditions(tmp_path):
    class Reader:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            request = json.loads(messages[-1]["content"])
            assert set(request["指标"]) == {"出库量", "退回量"}
            assert "秘密" not in str(messages) and "东仓" not in str(messages)
            if "待核对" in request:
                name, = request["待核对"]
                return {name: "出了多少货" if "改述" in request["问题"] else ""}
            quote = "发货" if "改述" in request["问题"] else "出了多少货"
            if "核实" in request["问题"]:
                quote = "凭空添加"
            items = [{"quote": quote, "metric": "出库量"}, {"quote": "退回量", "metric": "退回量"}]
            if "漏项" in request["问题"]:
                items.pop()
            return {"items": items, "sort": "出库量", "order": "降序", "unresolved": ""}

    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False, search_model=Reader())
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        for domain, title in (("dispatch", "出库量"), ("returns", "退回量"), ("secret", "秘密")):
            install(client, domain, {"warehouse": {"type": "string", "title": "仓库"},
                                     "quantity": {"type": "integer", "title": title}})
        for i, (name, sent, back) in enumerate([("东仓", 80, 3), ("西仓", 50, 5), ("南仓", 70, 6)]):
            add(client, "dispatch", f"s{i}", {"warehouse": name, "quantity": sent})
            add(client, "returns", f"b{i}", {"warehouse": name, "quantity": back})
        scope = ["dispatch", "returns"]
        question = "2026年3月只保留退回量不少于五的仓库，出了多少货，按出库量从少到多排。"
        result = ask(client, question, domains=scope)
        answer = result["structured"]
        assert answer["model_assisted"] and answer["interpretation"][0]["quote"] == "退回量"
        assert [g["key"] for g in answer["groups"]] == ["西仓", "南仓"]
        assert answer["query"]["having"] == {"m0": {"gte": 5}}
        assert answer["ranking"]["metric"] == "m1" and not answer["ranking"]["descending"]
        assert ask(client, question, domains=scope, version=result["archive_version"]) == result
        assert ask(client, question + "改述", domains=scope)["structured"] == answer
        for extra in ("核实", "漏项", "成本不超过150元"):
            assert ask(client, question + extra, domains=scope)["structured"]["operation"] == "unresolved"


def test_sentence_reader_preserves_row_exclusion_and_rejects_invented_thresholds(tmp_path):
    class Reader:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            request = json.loads(messages[-1]["content"])
            if "待核对" in request:
                return {"工时": "工时满五小时的项目"}
            if "满五小时" in request["问题"]:
                return {"items": [{"quote": "钱花得少的", "metric": "支出"}],
                        "sort": "工时", "order": "降序", "unresolved": ""}
            return {"items": [{"quote": "单笔不到二十五块", "metric": "支出"},
                              {"quote": "搭进去的时间", "metric": "工时"}],
                    "sort": "", "order": "", "unresolved": ""}

    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False, search_model=Reader())
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        projects(client)
        question = "2026年3月单笔不到二十五块的就别算了，剩下的支出按项目加起来，也看看各自搭进去的时间"
        answer = ask(client, question)["structured"]
        assert answer["query"]["metrics"]["m0"]["where"]["amount"] == {"gte": 25}
        assert [m["value"] for m in answer["groups"][0]["metrics"].values()] == [30, 5]
        assert ask(client, question.replace("二十五", "三十"))["structured"]["operation"] == "unresolved"
        ranked = ask(client, "2026年3月工时满五小时的项目，钱花得少的放在前面")["structured"]
        assert ranked["query"]["having"] == {"m0": {"gte": 5}}
        assert ranked["ranking"]["metric"] == "m1" and not ranked["ranking"]["descending"]
        for part in ("排除工时不足五小时且支出低于四十元的项目", "支出高于均值，工时低于中位数"):
            assert ask(client, "2026年3月按项目算算支出和工时，" + part)["structured"]["operation"] == "unresolved"


def test_relative_report_compares_complete_peers_before_filtering_and_replays_at_snapshot(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        projects(client)
        for key, cost, hours, stage in [("C", 60, 6, "todo"), ("D", 1000, 20, "done"), ("E", 9999, None, None)]:
            add(client, "projects", key, {"name": key, "aliases": []})
            add(client, "ledger", "bill" + key, {"project_code": key, "amount": cost, "direction": "out"})
            if hours:
                add(client, "tasks", "task" + key, {"project": key, "stage": stage, "title": key, "code": "t" + key})
                add(client, "work", "work" + key, {"task_id": "t" + key, "hours": hours})

        question = "2026年3月哪些项目投入了不少精力，花的钱也多，结果却没什么进展？"
        result = ask(client, question, top_k=1)
        answer = result["structured"]
        assert not answer["model_assisted"]
        assert [c["title"] for c in answer["columns"].values()] == ["工时", "支出", "任务完成率"]
        assert answer["query"]["relative"] == {"statistic": "median", "conditions": {"m0": "gt", "m1": "gt", "m2": "lt"}}
        assert answer["benchmark"] == {"population": 4, "defaulted": True, "thresholds": {"m0": 5.5, "m1": 55, "m2": 25}}
        assert answer["group_filter"] == {"incomplete": 1, "rejected": 3}
        group, = answer["groups"]
        assert group["key"] == "C" and [cell["value"] for cell in group["metrics"].values()] == [6, 60, 0]
        plan = result["search_plan"]
        mean = ask(client, "改用均值", previous_query=plan["topic"], report_sources=plan["report_sources"])["structured"]
        assert mean["benchmark"] == {"population": 4, "defaulted": False, "thresholds": {"m0": 8.75, "m1": 287.75, "m2": 37.5}}
        assert mean["groups"] == []
        query = answer["query"]
        url = "/v1/records/aggregate"
        replay = client.post(url, json=query).json()
        assert [row["key"] for row in replay["groups"]] == ["C"]
        assert client.post(url, json={**query, "relative": {"statistic": "mean", "conditions": {"bad": "lt"}}}).status_code == 422
        add(client, "ledger", "later", {"project_code": "A", "direction": "out", "amount": 500})
        assert ask(client, question, top_k=1, version=query["version"]) == result
        assert not ask(client, question)["structured"]["groups"]
        assert ask(client, question, domains=["projects", "work", "tasks"])["structured"]["operation"] == "unresolved"


def test_peer_thresholds_on_dynamic_fields_preserve_ties_and_absolute_conditions(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        for domain, title in (("usage", "用电量"), ("people", "入驻人数")):
            install(client, domain, {"site": {"type": "string", "title": "楼宇"}, "n": {"type": "integer", "title": title}})
        for key, power, people in [("A", 110, 40), ("B", 200, 30), ("C", 80, 50), ("D", 700, 90), ("E", 125, 15)]:
            add(client, "usage", "u" + key, {"site": key, "n": power})
            add(client, "people", "p" + key, {"site": key, "n": people})

        def report(text):
            return ask(client, "2026年3月" + text)["structured"]

        strict = report("各楼宇用电量高于中位数但入驻人数低于中位数")
        assert [g["key"] for g in strict["groups"]] == ["B"]
        ties = report("按楼宇看，用电量不低于中位数，入驻人数不高于中位数")
        assert [g["key"] for g in ties["groups"]] == ["B", "E"]
        assert all("楼宇看" not in x["quote"] for x in ties["interpretation"])
        absolute = report("找出入驻人数低于中位数的楼宇，用电量至少一百五十")
        assert absolute["benchmark"]["population"] == 5
        assert [g["key"] for g in absolute["groups"]] == ["B"]
        single = report("各楼宇用电量高于均值，只看A")
        assert single["benchmark"]["population"] == 1 and not single["groups"]
