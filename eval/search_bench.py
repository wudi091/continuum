"""Run with python -m eval.search_bench [--model] [--reports] [--scale 100000 1000000] [--apps 1 10 50]."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from heapq import nlargest
from math import ceil
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.domain.models import EventRecord


def post(client, path, **body):
    response = client.post(path, json=body)
    response.raise_for_status()
    return response.json()


def measure(client, cases, headers=None):
    elapsed, exact, recall, reciprocal, false_hits = [], [], [], [], []
    by_mode = {}
    for request, expected in cases:
        start = perf_counter()
        response = client.post("/v1/search", headers=headers, json={"top_k": 5, **request})
        elapsed.append((perf_counter() - start) * 1000)
        response.raise_for_status()
        body = response.json()
        by_mode.setdefault(body["mode"], []).append(elapsed[-1])
        ids = [row["entity_id"] for row in body["results"]]
        exact.append(set(ids) == expected and not body.get("search_fallback"))
        if expected:
            recall.append(len(expected.intersection(ids)) / len(expected))
            reciprocal.append(next((1 / rank for rank, key in enumerate(ids, 1) if key in expected), 0))
        else:
            false_hits.append(bool(ids))
        if not exact[-1]:
            print(request, sorted(expected), ids, body.get("search_fallback"))
    result = dict(cases=len(exact), exact=sum(exact), median_ms=round(median(elapsed), 2),
                  p95_ms=round(sorted(elapsed)[ceil(.95 * len(elapsed)) - 1], 2))
    if recall:
        result.update(recall_at_5=round(mean(recall), 4), mrr_at_5=round(mean(reciprocal), 4))
    if false_hits:
        result.update(empty_queries=len(false_hits), false_hits=sum(false_hits))
    if len(by_mode) > 1:
        result["modes"] = {mode: dict(count=len(times), first_ms=round(times[0], 2),
                                      median_ms=round(median(times), 2)) for mode, times in by_mode.items()}
    print(json.dumps(result), flush=True)
    return all(exact)


def contracts(client):
    token = post(client, "/v1/apps", app_id="viewer", name="Viewer", allowed_domains=["work"],
                 max_privacy_level=1, can_write=False)["api_token"]
    topics = "交通费 读书会 钢琴课 维修单 体检单 采购单 课程表 项目书 保险单 签收单 摄影课 游泳馆 合同书 印刷费 物料单 邮寄费 录音棚 装修费 租赁单 会议室 订货单 服务费 研讨会 搬家费 验收单".split()
    cases = []
    for i, topic in enumerate(topics):
        def write(key, date, status, domain="work", privacy=1):
            return post(client, "/v1/records", entity_id=key, occurred_at=date, domain=domain, kind="entry",
                        summary=topic, privacy_level=privacy, data={"status": status})["archive_version"]

        first, second, third = (f"{i}-{n}" for n in range(3))
        version = write(first, "2026-11-30", "completed")
        write(second, "2026-12-01", "planned")
        write(third, "2026-12-02", "cancelled")
        write(f"hidden-{i}", "2026-12-03", "scheduled", privacy=0)
        write(f"other-{i}", "2026-12-04", "completed", domain="home")
        for filters, gold in [
            ({}, {first, second, third}), ({"version": version}, {first}),
            ({"evidence": "planned"}, {second}), ({"evidence": "completed"}, {first}),
            ({"evidence": "cancelled"}, {third}), ({"start": "2026-12-01"}, {second, third}),
            ({"end": "2026-11-30"}, {first}), ({"start": "2026-11-30", "end": "2026-12-01"}, {first, second}),
            ({"start": "2026-12-03"}, set()), ({"version": version, "evidence": "planned"}, set()),
            ({"domains": []}, set()), ({"query": topic + "副本"}, set()),
        ]:
            cases.append(({"query": topic, "lexical_only": True, **filters}, gold))
    print("Structured filters and visibility", flush=True)
    return measure(client, cases, {"Authorization": f"Bearer {token}"})


def real_model(client):
    state = client.app.state.backend
    if not (state.intent_reader and state.has_embedding_engine() and state.has_reranker_engine()):
        raise RuntimeError("Model benchmark requires a search reader, embedder and reranker")
    records = [
        ("dent1", 3, "completed", "去口腔医院洗了牙，已付款。"),
        ("dent2", 18, "planned", "预约了口腔医院复诊，检查智齿。"),
        ("dent3", 15, "cancelled", "取消了口腔医院拔牙预约。"),
        ("rail", 5, "completed", "上海到杭州的高铁票已报销，金额73元。"),
        ("cab", 6, "planned", "待报销的出租车发票，金额42元。"),
        ("cat", 7, "completed", "带豆包去宠物医院打了猫三联疫苗。"),
        ("book", 8, "completed", "已经把《深入理解计算机系统》还给小陈。"),
        ("gym", 9, "completed", "泳池自由泳一千米。"),
        ("gym2", 11, "cancelled", "泳池关闭，取消游泳训练。"),
        ("gym3", 19, "planned", "计划去游泳馆练习蛙泳。"),
    ]
    for key, day, status, summary in records:
        post(client, "/v1/records", entity_id=key, domain="journal", kind="entry", summary=summary,
             occurred_at=f"2026-12-{day:02d}T04:00:00Z", data={"status": status})
    state.run_embedding_sync()
    cases = [({"query": question, "timezone": "Asia/Shanghai"}, expected) for question, expected in [
        ("猫三联", {"cat"}), ("高铁票", {"rail"}), ("下次看牙有什么安排", {"dent2"}),
        ("我取消了哪次牙科预约", {"dent3"}), ("哪些交通费还没报销", {"cab"}),
        ("我还给小陈什么书", {"book"}), ("2026年12月9日做了什么运动", {"gym"}),
        ("已经完成的游泳训练", {"gym"}), ("护照到期时间", set()), ("买咖啡花了多少钱", set()),
    ]]
    print("Local model first pass", flush=True)
    first = measure(client, cases)
    print("Local model repeated questions", flush=True)
    passed = measure(client, cases) and first
    for domain, kind, key, title, unit, values, question in [
        ("reading", "session", "pages", "本次读书页数", "页", [20, 35], "我一共读了多少页书？"),
        ("ledger", "entry", "amount", "每笔支出金额", "元", [48, 66], "支出金额总共是多少元？"),
    ]:
        table = {"data_schema": {"type": "object", "properties": {key: {"type": "integer"}}},
                 "search_fields": {key: {"description": title, "sum_unit": unit}}}
        installation = client.put(f"/v1/apps/{domain}/installation", json={
            "name": domain, "domain": domain, "tables": {kind: table},
        })
        installation.raise_for_status()
        auth = {"Authorization": "Bearer " + installation.json()["api_token"]}
        for local_id, value in enumerate(values):
            client.post("/v1/records", headers=auth, json={"domain": domain, "kind": kind,
                        "local_id": str(local_id), "data": {key: value}}).raise_for_status()
        result = client.post("/v1/search", headers=auth, json={"query": question})
        result.raise_for_status()
        answer = result.json().get("structured", {})
        print(domain, answer.get("value"), answer.get("unit"), flush=True)
        passed &= (answer.get("value") == sum(values) and answer.get("unit") == unit
                   and len(answer.get("contributors", [])) == len(values))
    return passed


def conversational_reports(client):
    """Score ordered groups and their labeled values, including unsupported requests."""
    if not client.app.state.backend.intent_reader:
        raise RuntimeError("Conversational reports require a configured search model")
    expected = {"A": {"播放次数": 1200, "收藏次数": 35}, "B": {"播放次数": 900, "收藏次数": 60},
                "C": {"合格品数量": 200, "返工件数": 7}, "D": {"合格品数量": 150, "返工件数": 19},
                "E": {"报名人数": 128, "到课人数": 92, "退课人数": 7},
                "F": {"报名人数": 91, "到课人数": 86, "退课人数": 1},
                "G": {"报名人数": 132, "到课人数": 75, "退课人数": 10},
                "H": {"售票张数": 1320, "入场人次": 1070}, "I": {"售票张数": 1480, "入场人次": 960},
                "J": {"售票张数": 980, "入场人次": 870},
                "K": {"乘车人次": 110, "运营里程": 40}, "L": {"乘车人次": 200, "运营里程": 30},
                "M": {"乘车人次": 80, "运营里程": 50}, "N": {"乘车人次": 700, "运营里程": 90},
                "O": {"乘车人次": 125, "运营里程": 15},
                "东": {"销售额": 3200, "客流量": 90}, "西": {"销售额": 2500, "客流量": 150}}
    # Keep the grouping identical across all 64 store metrics, including plausible distractors.
    distractors = ["门店热度", "交易笔数", "营业面积", "退款金额", "平台补贴", "折扣金额", "预约人数",
                   "库存量", "商品总数", "成交件数", "配送费", "新增会员数", *(f"业务指标{i}" for i in range(50))]
    for i, title in enumerate(distractors):
        expected["东"][title], expected["西"][title] = i + 1, 2 * i + 5
    for domain, dimension, title in (("plays", "节目", "播放次数"), ("saves", "节目", "收藏次数"),
                                     ("inspection", "生产线", "合格品数量"), ("rework", "生产线", "返工件数"),
                                     ("campus0", "校区", "报名人数"), ("campus1", "校区", "到课人数"),
                                     ("campus2", "校区", "退课人数"), ("tickets", "场馆", "售票张数"),
                                     ("visits", "场馆", "入场人次"), ("shop", "门店", "销售额"),
                                     ("footfall", "门店", "客流量"),
                                     ("bus0", "线路", "乘车人次"), ("bus1", "线路", "运营里程"),
                                     *((f"other{i}", "门店", title) for i, title in enumerate(distractors))):
        fields = {"ref": {"type": "string", "title": dimension}, "total": {"type": "integer", "title": title}}
        client.put(f"/v1/apps/{domain}/installation", json={
            "name": domain, "domain": domain, "tables": {"entry": {"data_schema": {"type": "object", "properties": fields}}},
        }).raise_for_status()
        for group_index, (key, values) in enumerate(expected.items()):
            if title not in values:
                continue
            half = values[title] // 2
            for i, amount in enumerate((half, values[title] - half)):
                post(client, "/v1/records", entity_id=f"{domain}-{group_index}-{i}", domain=domain, kind="entry",
                     occurred_at="2026-03-01", data={"ref": key, "total": amount})
    cases = [
        ("这批节目里，哪一档节目被播放得最多？顺便说说有多少人次点了收藏。", "A", ("播放次数", True, 1)),
        ("各个节目一共播了多少回、被收藏了几次，收藏次数从高到低排一下。", "BA", ("收藏次数", True, None)),
        ("播放次数低于一千的节目，各自被收藏了多少次？", "B", None),
        ("能不能按节目帮我盘点下，分别有多少次播放，又收获了多少次收藏？", "AB", None),
        ("哪个节目被存进收藏夹的次数最少？总共播放过几次？", "A", ("收藏次数", False, 1)),
        ("生产线里，哪条生产线回炉重做的最多？它出了多少合格品？", "D", ("返工件数", True, 1)),
        ("把各条生产线的情况摊开给我看看，过检了多少件，又有多少件需要返工？", "CD", None),
        ("只要合格品数量超过一百八十的生产线，各自有几件东西得重新做？", "C", None),
        ("想知道哪条生产线做出来的合格品最少，返工的又有多少件？", "D", ("合格品数量", False, 1)),
        ("按生产线比较下，先看看合格品有多少，再看看要返工的有几件，按返工件数从少到多排。", "CD", ("返工件数", False, None)),
        ("帮我对比各档节目的付费订阅转化率，还有播放次数。", None, None),
        ("哪个生产线的合格率最高，还要看每件产品的平均成本。", None, None),
        ("我想知道哪所校区来的学生最多，它有多少人报了名，又有多少人退了课？", "E", ("到课人数", True, 1)),
        ("按校区帮忙拉一份对比，多少人报了名，实际上课的有几位，后来退课的又有多少人？", "EFG", None),
        ("报名人数满一百的校区，都有多少人来听课？到课人数从少到多排。", "GE", ("到课人数", False, None), "报名人数", "到课人数"),
        ("把各校区报名和退课的人数放在一块儿看，退课人数在五人以上的才要。", "EG", None, "报名人数", "退课人数"),
        ("各个校区的退课原因是什么？退课人数占报名人数几成？", None, None),
        ("哪座场馆票卖得最多？顺便查一下实际进去了多少人次。", "I", ("售票张数", True, 1)),
        ("先别管其他的，麻烦按场馆把票卖了多少张、进场多少人次放一块儿，按入场人次从高到低排。", "HIJ", ("入场人次", True, None)),
        ("售票张数超过一千的场馆，哪个进来的人最少？", "I", ("入场人次", False, 1)),
        ("各场馆分别卖出了多少张票？进场人次也带上，售票张数低于一千四百才列。", "HJ", None),
        ("哪个场馆每张票平均赚了多少钱？还想知道它的净利润。", None, None),
        ("哪个门店卖得最好？顺带看看来了多少人。", "东", ("销售额", True, 1), "销售额", "客流量"),
        ("把这些门店按客流量从高到低排，每个门店分别卖了多少钱？", "西东", ("客流量", True, None), "销售额", "客流量"),
        ("哪些校区报名人数高于中位数，到课人数却低于中位数？", "G", None, "报名人数", "到课人数"),
        ("哪些场馆售票张数高于均值，入场人次低于均值？", "I", None),
        ("各条线路里，乘车人次偏少，但运营里程偏长的挑出来。", "M", None),
        ("有没有那种坐车的人很多，跑的路却很短的线路？", "L", None),
        ("按线路统计，乘车人次不低于中位数，运营里程不高于中位数。", "LO", None),
        ("哪些线路乘车人次超过均值，运营里程也超过均值？", "N", None),
    ]
    elapsed = []
    correct = 0
    for question, keys, expected_rank, *subset in cases:
        start = perf_counter()
        response = post(client, "/v1/search", query="2026年3月" + question, timezone="Asia/Shanghai")
        elapsed.append(perf_counter() - start)
        answer = response.get("structured") or {}
        if keys is None:
            ok = answer.get("operation") == "unresolved" and answer.get("reason") == "report"
        else:
            actual = [(g["key"], {col["title"]: g["metrics"][key]["value"] for key, col in answer["columns"].items()})
                      for g in answer.get("groups", [])]
            rank = answer.get("ranking")
            actual_rank = rank and (answer["columns"][rank["metric"]]["title"], rank["descending"], rank["limit"])
            wanted = [(key, {title: expected[key][title] for title in subset or expected[key]}) for key in keys]
            ok = actual_rank == expected_rank and actual == wanted
        correct += ok
        if not ok:
            print(question, answer.get("message", response["mode"]), flush=True)
    print(f"Conversational reports: {correct}/{len(cases)} exact, median {median(elapsed):.2f}s, max {max(elapsed):.2f}s")
    return correct == len(cases)


def multi_app(client, count):
    grants = []
    for i in range(count):
        domain = f"tenant{i}"
        title = {0: "销售额", 1: "客流量"}.get(i, f"指标{i}")
        response = client.put(f"/v1/apps/app{i}/installation", json={
            "name": domain, "domain": domain, "tables": {"entry": {"data_schema": {
                "type": "object", "properties": {"value": {"type": "integer", "title": title},
                                                "code": {"type": "string", "title": "项目编号"}},
                "required": ["value", "code"],
            }}},
        })
        response.raise_for_status()
        grants.append((domain, {"Authorization": "Bearer " + response.json()["api_token"]}))

    def exchange(sequence):
        domain, headers = grants[sequence % count]
        code = f"{domain}-{(sequence // count) % 2}"
        record = dict(domain=domain, kind="entry", summary="shared topic", data={"value": sequence, "code": code},
                      idempotency_key=str(sequence // count))
        start = perf_counter()
        write = client.post("/v1/records", headers=headers, json=record)
        write.raise_for_status()
        after_write = perf_counter()
        read = client.post("/v1/search", headers=headers, json={"query": "shared", "lexical_only": True})
        read.raise_for_status()
        elapsed = perf_counter() - after_write
        if write.status_code != 201 or {row["domain"] for row in read.json()["results"]} != {domain}:
            raise AssertionError(f"Write or scoped search failed for {domain}")
        return after_write - start, elapsed

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        samples = list(pool.map(exchange, range(max(200, count * 4))))
    duration = perf_counter() - start
    for i, (domain, headers) in enumerate(grants):
        expected = len(range(i, len(samples), count))
        page = client.get("/v1/records", headers=headers)
        page.raise_for_status()
        if page.json()["total"] != expected:
            raise AssertionError(f"Incorrect count for {domain}")
    print(f"{count} apps, 8 clients, {len(samples)} write/search pairs, {len(samples)/duration:.1f} pairs/s")
    for label, values in zip(("write", "search"), zip(*samples)):
        print(label, "median/p95 ms", round(1000 * median(values), 2),
              round(1000 * sorted(values)[ceil(.95 * len(values)) - 1], 2), flush=True)
    # Each App has independent codes for the same two projects. Reconcile every cell and source row.
    client.put("/v1/apps/directory/installation", json={
        "name": "Directory", "domain": "directory", "tables": {"project": {"data_schema": {
            "type": "object", "properties": {"aliases": {"type": "array"}},
        }}},
    }).raise_for_status()
    for project in range(2):
        post(client, "/v1/records", domain="directory", kind="project", entity_id=f"p{project}", role="entity",
             data={"aliases": [f"{domain}-{project}" for domain, _ in grants]})
    link = {"domain": "directory", "kind": "project", "match": ["aliases"]}
    metrics = {domain: dict(domain=domain, kind="entry", field="value", op="sum", group_by="code", links=[link])
               for domain, _ in grants}
    url = "/v1/records/aggregate"
    start = perf_counter()
    result = post(client, url, metrics=metrics)
    elapsed = perf_counter() - start
    if result["issues"] or [row["key"] for row in result["groups"]] != ["p0", "p1"]:
        raise AssertionError("Incorrect cross-App grouping")
    for project, group in enumerate(result["groups"]):
        expected_rows = []
        for i, (domain, _) in enumerate(grants):
            expected = range(i + project * count, len(samples), 2 * count)
            measure = group["metrics"][domain]
            if (measure["value"], measure["count"]) != (sum(expected), len(expected)):
                raise AssertionError(f"Incorrect {domain} totals for {group['key']}")
            expected_rows.extend(expected)
        before = None
        actual = []
        while True:
            page = post(client, url, metrics=metrics, version=result["archive_version"],
                        details={"key": group["key"], "before": before, "limit": 100})
            actual.extend(row["data"]["value"] for row in page["records"])
            before = page["next_cursor"]
            if not before:
                break
        if sorted(actual) != sorted(expected_rows):
            raise AssertionError(f"Source rows differ for {group['key']}")
    print(f"Linked report: {2 * count} cells, {len(samples)} source rows verified, summary {1000 * elapsed:.2f} ms")
    if count >= 2:
        start = perf_counter()
        answer = post(client, "/v1/search", query="按项目汇总销售额和客流量")["structured"]
        planned = perf_counter() - start
        for actual, expected in zip(answer["groups"], result["groups"], strict=True):
            if actual["key"] != expected["key"] or list(actual["metrics"].values()) != [
                expected["metrics"]["tenant0"], expected["metrics"]["tenant1"]
            ]:
                raise AssertionError("Natural-language result differs from explicit report")
        print(f"Natural query: 2 metrics selected across {count} sources, verified in {1000 * planned:.2f} ms")
    return True


def scale(client, count):
    state = client.app.state.backend
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    start = perf_counter()
    for base in range(0, count, 5000):
        state.vault.commit_batch([
            EventRecord(event_id=f"ev{i}", domain="journal", event_type="entry", source_id="bench",
                        event_time_start=now, event_time_end=now, text_summary=f"meeting notes for project {i:09d}")
            for i in range(base, min(count, base + 5000))
        ])
    state.index.sync_from_vault(state.vault)
    print(f"{count} records, ingestion {perf_counter() - start:.2f}s, trigram={state.index._trigrams}", flush=True)
    cases = [({"query": f"project {key:09d}", "lexical_only": True}, {f"ev{key}"})
             for key in range(0, count, max(1, count // 100))]
    print("Selective lookups", flush=True)
    passed = measure(client, cases)
    print("Common term, latest five", flush=True)
    latest = set(nlargest(5, (f"ev{i}" for i in range(count))))
    passed = measure(client, [({"query": "meeting", "lexical_only": True}, latest)] * 20) and passed
    print("No matching records", flush=True)
    return measure(client, [({"query": f"missing {i}", "lexical_only": True}, set()) for i in range(20)]) and passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", nargs="+", type=int, default=[])
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--reports", action="store_true")
    parser.add_argument("--apps", nargs="+", type=int, default=[])
    args = parser.parse_args()
    runs = [(contracts, ())]
    if args.model:
        runs.append((real_model, ()))
    if args.reports:
        runs.append((conversational_reports, ()))
    runs.extend((scale, (n,)) for n in args.scale)
    runs.extend((multi_app, (n,)) for n in args.apps)
    passed = True
    for run, params in runs:
        with TemporaryDirectory(dir=Path.cwd()) as root:
            app = create_backend_app(root, admin_token="bench", enable_semantic_search=run in (real_model, conversational_reports),
                                     enable_background_worker=False)
            with TestClient(app, headers={"Authorization": "Bearer bench"}) as client:
                passed = run(client, *params) and passed
    raise SystemExit(0 if passed else 1)
