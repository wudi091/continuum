from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from continuum.api.server import create_app


def test_gui_and_api_endpoints_end_to_end(tmp_path: Path) -> None:
    app = create_app(workspace=tmp_path / "gui_ws", models_dir=tmp_path / "models", seed_demo=True)
    client = TestClient(app)

    # 1. HTML GUI page renders cleanly
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Continuum" in r_home.text
    assert "/api/review" in r_home.text

    # 2. State endpoint lists v1..v4 & rule_only model
    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    st = r_state.json()
    assert st["active_version"] == 4
    assert len(st["versions"]) == 4
    assert "rule_only" in st["models"]

    # 3. Timeline privacy filtering (L0 vs L1)
    r_l0 = client.get("/api/timeline", params={"version": 1, "privacy": 0})
    r_l1 = client.get("/api/timeline", params={"version": 1, "privacy": 1})
    assert r_l0.status_code == 200 and r_l1.status_code == 200
    l0_ids = {e["event_id"] for e in r_l0.json()["events"]}
    l1_ids = {e["event_id"] for e in r_l1.json()["events"]}
    assert "ev_diary_l0_secret" in l0_ids
    assert "ev_diary_l0_secret" not in l1_ids

    # 4. Blob raw evidence inspection
    pod_ev = next(e for e in r_l0.json()["events"] if e["event_id"] == "ev_pod_ep4_draft")
    blob_id = pod_ev["evidence_refs"][0]["blob_id"]
    r_blob = client.get(f"/api/blobs/{blob_id}")
    assert r_blob.status_code == 200
    assert "Ep4 Script" in r_blob.json()["preview"]

    # 5. Review endpoint + DAG cache hit on repeat call
    payload = {
        "question": "最近两周训练量下降了吗？体重怎么变？",
        "archive_version": 1,
        "max_privacy_level": 0,
        "model_id": "rule_only",
    }
    rev1 = client.post("/api/review", json=payload)
    assert rev1.status_code == 200
    d1 = rev1.json()
    assert d1["trace"]["cache_hits"] == []
    assert len(d1["trace"]["executed_nodes"]) == 5
    assert d1["review"]["citation_guard_passed"] is True

    rev2 = client.post("/api/review", json=payload)
    assert rev2.status_code == 200
    d2 = rev2.json()
    assert len(d2["trace"]["cache_hits"]) == 5
    assert d2["trace"]["executed_nodes"] == []

    # 6. Diff endpoint v1 -> v2 pinpoints ev_pull_1201
    diff_res = client.post(
        "/api/diff",
        json={
            "question": "最近两周训练量下降了吗？体重怎么变？",
            "from_version": 1,
            "to_version": 2,
            "max_privacy_level": 0,
            "model_id": "rule_only",
        },
    )
    assert diff_res.status_code == 200
    diff_body = diff_res.json()["diff"]
    assert diff_body["added_evidence_event_ids"] == ["ev_pull_1201"]
    assert len(diff_body["changed_claims"]) == 1

    # 7. Rebuild & cache clear
    rb = client.post("/api/rebuild")
    assert rb.status_code == 200
    assert rb.json()["active_version"] == 4
    assert client.get("/api/state").json()["cache_entries"] == 0
