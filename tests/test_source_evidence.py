import json

from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app


class EvidenceModelStub:
    def __init__(self):
        self.documents = []
        self.invalid_citation = False
        self.relation = "direct"
        self.aligned = True
        self.omit_companion = False
        self.state_scope = "event"

    def complete_json(self, messages, schema, *, max_tokens):
        payload = json.loads(messages[-1]["content"])
        self.documents = payload["来源集"]
        fields = schema["properties"]
        if "列表问题" in payload:
            return {"object": "棱镜", "target": "已入柜", "quantity": "stated"}
        if self.invalid_citation:
            return {"target": "棱镜已入柜", "basis": "指向不存在的片段", "support": [999], "refute": []}
        if "待核反证" in payload:
            return {"basis": "原文描述入柜状态", "relation": self.relation, "refute": payload["待核反证"]}
        if "待排查" in payload:
            return {"basis": "对齐入柜动作", "different": [] if self.aligned else payload["待排查"]}
        if "待核状态" in payload:
            return {"target_scope": "event", "source_scope": self.state_scope}
        if "量词命题" in payload:
            return {"quantity": "other"}
        if "分句" in payload:
            return {"basis": "没有直接反驳目标动作的分句", "refute": []}
        if "dates" in fields:
            return {"dates": [row[0] for doc in self.documents for row in doc.get("日期", []) if "14" in row[2]]}
        documents = self.documents
        if self.omit_companion and len(documents) > 1:
            documents = [doc for doc in documents if doc["来源"] != "receipts"]
        fragments = [piece for doc in documents for piece in doc["片段"]]
        result = {"basis": "原文有入柜状态", "support": [i for i, text in fragments if "已入柜" in text],
                  "refute": [i for i, text in fragments if "未入柜" in text]}
        if "target" in fields:
            result["target"] = "棱镜已入柜"
        return result


def test_source_evidence_binds_quotes_to_visible_revisions(tmp_path):
    model = EvidenceModelStub()
    app = create_backend_app(tmp_path, enable_semantic_search=False, enable_background_worker=False,
                             admin_token="local-test", evidence_model=model)
    admin = {"Authorization": "Bearer local-test"}
    with TestClient(app) as client:
        def write(entity, subject, text, floor=1):
            response = client.post("/v1/records", headers=admin, json={
                "entity_id": entity, "domain": "workroom", "kind": "entry", "source_id": entity,
                "occurred_at": "2026-12-10T14:00:00+08:00", "summary": text,
                "data": {"item": subject}, "privacy_level": floor,
            })
            response.raise_for_status()
            return response.json()["record"]

        first = write("receipts", "CB-760", "值班签收。 棱镜已入柜。")
        audit = write("stocktake", "CB-760", "复查棱镜仍在台面，未入柜。")
        independent = write("other", "CB-761", "备用棱镜已入柜。")
        hidden = write("private", "CB-761", "受限的复核记录，备用棱镜未入柜。", floor=0)
        version = hidden["archive_version"]
        response = client.post("/v1/apps", headers=admin, json={
            "app_id": "limited", "name": "Limited", "allowed_domains": ["workroom"],
            "max_privacy_level": 1, "can_write": False,
        })
        response.raise_for_status()
        limited = {"Authorization": f"Bearer {response.json()['api_token']}"}

        def query(text, *, headers=limited, **kwargs):
            response = client.post("/v1/search/evidence", headers=headers, json={
                "query": text, "group_by": "item", "timezone": "Asia/Shanghai", **kwargs,
            })
            response.raise_for_status()
            return response.json()

        result = query("ＣＢ－７６０ 的棱镜收好了吗？")
        assert result["verdict"] == "conflict"
        assert {c["event_id"] for c in result["citations"]} == {first["event_id"], audit["event_id"]}
        for citation in result["citations"]:
            record = first if citation["state"] == "yes" else audit
            assert record["summary"][citation["start"]:citation["end"]] == citation["quote"]
        supporting = [citation for citation in result["citations"] if citation["state"] == "yes"]
        model.relation = "other"
        assert query("CB-760 的棱镜收好了吗？")["citations"] == supporting
        model.relation = "direct"
        model.aligned = False
        assert query("CB-760 的棱镜收好了吗？")["citations"] == supporting
        model.aligned = True
        model.relation = "opposite_state"
        model.state_scope = "record"
        assert query("CB-760 的棱镜收好了吗？")["citations"] == supporting
        model.relation = "direct"
        model.state_scope = "event"

        model.omit_companion = True
        result = query("列出已经入柜的棱镜", mode="confirmed-list")
        model.omit_companion = False
        assert result["items"] == ["CB-761"]
        assert result["recap"] == {"CB-760": "conflict", "CB-761": "yes"}
        assert first["event_id"] in {c["event_id"] for c in result["citations"]}
        assert hidden["event_id"] not in {c["event_id"] for c in result["citations"]}
        assert "受限" not in json.dumps(model.documents, ensure_ascii=False)
        assert query("CB-761 收好了吗？", headers=admin)["verdict"] == "conflict"

        response = client.delete("/v1/records/other", headers=admin, params={"expected_revision": 1})
        response.raise_for_status()
        assert query("CB-761 收好了吗？")["verdict"] == "unknown"
        assert query("CB-761 收好了吗？", version=version)["citations"][0]["event_id"] == independent["event_id"]
        denied = client.post("/v1/search/evidence", headers=limited, json={"query": "棱镜", "domains": ["other"]})
        assert denied.status_code == 403

        written = write("calendar", "CB-764", "开箱日从 12 月 8 日改到 12 月 14 日。")
        result = query("CB-764 哪天开箱？", mode="schedule")
        assert result["dates"] == ["2026-12-14"]
        assert result["citations"][0]["event_id"] == written["event_id"]

        model.invalid_citation = True
        invalid = client.post("/v1/search/evidence", headers=limited, json={
            "query": "CB-760 收好了吗？", "group_by": "item",
        })
        assert invalid.status_code == 503
