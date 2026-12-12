from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app


URL = "/v1/records/aggregate"


def test_filtered_decimal_measures_reconcile_with_source_records(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        for i, (direction, amount) in enumerate([("out", 0.1), ("out", 0.2), ("in", 90), ("out", 50)]):
            client.post("/v1/records", json={
                "entity_id": f"bill{i}", "domain": "ledger", "kind": "entry",
                "data": {"project": "p", "direction": direction, "amount": amount},
            }).raise_for_status()
        expense = {"domain": "ledger", "kind": "entry", "group_by": "project", "field": "amount",
                   "op": "sum", "where": {"direction": {"eq": "out"}, "amount": {"gt": 0, "lt": 1}}}
        metrics = {"total": expense, "average": {**expense, "op": "avg"}}
        result = client.post(URL, json={"metrics": metrics}).json()
        values = result["groups"][0]["metrics"]
        assert values["total"]["value"] == 0.3
        assert values["average"]["value"] == 0.15
        details = client.post(URL, json={"metrics": metrics, "details": {"key": "p"}}).json()
        assert sorted(record["entity_id"] for record in details["records"]) == ["bill0", "bill1"]


def test_project_report_follows_visible_aliases_and_preserves_historical_paths(tmp_path):
    app = create_backend_app(tmp_path, admin_token="admin", enable_semantic_search=False)
    with TestClient(app, headers={"Authorization": "Bearer admin"}) as client:
        def grant(name, domains):
            token = client.post("/v1/apps", json={"app_id": name, "name": name, "can_write": False,
                                                    "allowed_domains": domains}).json()["api_token"]
            return {"Authorization": "Bearer " + token}

        visible = ["ledger", "time", "projects", "tasks"]
        reader = grant("reader", visible)
        restricted = grant("restricted", visible[:-1])

        def add(key, domain, data, *, role="fact", privacy=1):
            client.post("/v1/records", json={
                "entity_id": key, "domain": domain, "kind": "entry", "data": data, "role": role,
                "privacy_level": privacy, "occurred_at": "2025-01-01" if role != "fact" else "2026-03-02",
            }).raise_for_status()

        add("p1", "projects", {"name": "Alpha", "aliases": ["A", "A", "甲", "shared", 7],
                               "private_note": "secret"}, role="entity")
        add("p2", "projects", {"name": "Beta", "aliases": ["shared", "7"]}, role="entity")
        add("p3", "projects", {"name": "Hidden", "aliases": ["A", "secret"]}, role="entity", privacy=0)
        add("t1", "tasks", {"code": "T1", "project": "甲"}, role="catalog")
        add("t2", "tasks", {"code": "T2", "project": "A"}, role="catalog")
        for i, value in enumerate(["A", 7, "7", "shared", "secret", None]):
            add(f"e{i}", "ledger", {"code": value, "cost": i + 1})
        for i, value in enumerate(["T1", "T1", "T2"]):
            add(f"h{i}", "time", {"task": value, "hours": i + 1})

        project = {"domain": "projects", "kind": "entry", "match": ["aliases", "name", "private_note"]}
        task = {"domain": "tasks", "kind": "entry", "match": ["code"], "value": "project"}
        request = {"start": "2026-03-01", "entity_label": "name", "metrics": {
            "cost": {"domain": "ledger", "kind": "entry", "op": "sum", "field": "cost",
                     "group_by": "code", "links": [project]},
            "hours": {"domain": "time", "kind": "entry", "op": "sum", "field": "hours",
                      "group_by": "task", "links": [task, project]},
        }}

        def run(**options):
            response = client.post(URL, headers=reader, json={**request, **options})
            assert response.status_code == 200, response.text
            return response.json()

        assert client.post(URL, headers=restricted, json=request).status_code == 403
        initial = run()
        alpha, beta = initial["groups"]
        assert alpha["label"] == "Alpha" and alpha["key"] == "p1"
        assert alpha["metrics"]["cost"]["value"] == 3 and alpha["metrics"]["hours"]["value"] == 6
        assert beta["metrics"]["cost"]["value"] == 3 and beta["metrics"]["hours"]["value"] is None
        assert initial["issues"] == {"unmatched": 1, "ambiguous": 1, "missing_key": 1}
        assert all("label" not in group for group in run(entity_label="private_note")["groups"])
        for reason, key in (("ambiguous", "e3"), ("unmatched", "e4"), ("missing_key", "e5")):
            assert [r["entity_id"] for r in run(details={"issue": reason})["records"]] == [key]
        detail = run(details={"key": "p1"})
        assert len(detail["records"]) == 5
        work = next(r for r in detail["records"] if r["entity_id"] == "h2")
        assert [step["entity_id"] for step in work["links"]["hours"]] == ["t2", "p1"]
        assert work["links"]["hours"][0]["value"] == "A"
        # A second measure over the same data must not duplicate a problem record.
        duplicate = {**request["metrics"], "largest": {**request["metrics"]["cost"], "op": "max"}}
        assert run(metrics=duplicate)["issues"] == initial["issues"]
        conflict = run(metrics=duplicate, details={"issue": "ambiguous"})["records"]
        assert len(conflict) == 1 and conflict[0]["metrics"] == ["cost", "largest"]
        for match in (["  "], ["name", " name "]):
            invalid = {**request["metrics"]["cost"], "links": [{**project, "match": match}]}
            assert client.post(URL, headers=reader, json={"metrics": {"cost": invalid}}).status_code == 422
        for details in ({}, {"key": "p1", "issue": "unmatched"}):
            assert client.post(URL, headers=reader, json={**request, "details": details}).status_code == 422
        client.patch("/v1/records/p1", json={"data": {"name": "Renamed", "aliases": ["甲", 7]}}).raise_for_status()
        changed = run()["groups"][0]
        assert changed["label"] == "Renamed" and changed["key"] == "p1"
        assert changed["metrics"]["cost"]["value"] == 2 and changed["metrics"]["hours"]["value"] == 3
        unmatched = run(details={"issue": "unmatched"})["records"]
        failed = next(r for r in unmatched if r["entity_id"] == "h2")
        assert failed["links"]["hours"][0]["value"] == "A"
        client.delete("/v1/records/t1").raise_for_status()
        assert run()["groups"][0]["metrics"]["hours"]["value"] is None
        client.post("/v1/rebuild").raise_for_status()
        assert run(version=initial["archive_version"]) == initial
        assert run(version=initial["archive_version"], details={"key": "p1"}) == detail
        client.delete("/v1/apps/reader").raise_for_status()
        assert client.post(URL, headers=reader, json=request).status_code in (401, 403)
