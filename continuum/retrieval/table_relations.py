"""Generic declarative cross-table relation engine (expansion + reverse filtering).

100% app-agnostic: all link paths, target tables, fallback tables, and display fields come
exclusively from registered `TableDefinition.relations`. Enforces bi-temporal snapshot
isolation (`archive_version`), caller domain permissions (`allowed_domains`), and caller
privacy floor (`max_privacy_level`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from continuum.domain.models import EventRecord, PrivacyLevel
from continuum.domain.table_schema import RegisteredTable, TableRelation
from continuum.index.sqlite_index import SQLiteReadIndex


_SENSITIVE_KEYS = frozenset(
    {"raw_text", "secret", "password", "token", "api_key", "phone", "id_card", "address", "private_note"}
)


def parse_table_ref(default_domain: str, ref: str) -> tuple[str, str]:
    """Resolve 'kind' or 'domain/kind' into (domain, kind)."""
    raw = ref.strip()
    if "/" in raw:
        dom, kind = raw.split("/", 1)
        return dom.strip(), kind.strip()
    return default_domain, raw


def _walk_path(node: Any, parts: Sequence[str], out: list[str]) -> None:
    if node is None:
        return
    if not parts:
        if isinstance(node, list):
            for item in node:
                if item is not None and not isinstance(item, (dict, list, bool)):
                    s = str(item).strip()
                    if s:
                        out.append(s)
        elif not isinstance(node, (dict, bool)):
            s = str(node).strip()
            if s:
                out.append(s)
        return

    head, rest = parts[0], parts[1:]
    is_array = head.endswith("[]")
    key = head[:-2] if is_array else head

    if key:
        if not isinstance(node, Mapping) or key not in node:
            return
        nxt = node[key]
    else:
        nxt = node

    if is_array:
        if isinstance(nxt, list):
            for item in nxt:
                _walk_path(item, rest, out)
    else:
        if isinstance(nxt, list) and rest:
            for item in nxt:
                _walk_path(item, rest, out)
        else:
            _walk_path(nxt, rest, out)


def extract_path_values(payload: Mapping[str, Any] | None, path: str) -> list[str]:
    """Extract deduplicated non-empty scalar string keys along a dot / '[]' path."""
    if not payload or not path:
        return []
    parts = [p for p in path.strip().split(".") if p]
    raw: list[str] = []
    _walk_path(payload, parts, raw)
    return list(dict.fromkeys(raw))


def extract_dot_value(payload: Mapping[str, Any] | None, path: str) -> Any:
    """Extract a single nested value by dot path (no array fan-out)."""
    cur: Any = payload
    for part in path.strip().split("."):
        if not part:
            continue
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _target_key_of(ev: EventRecord, target_field: str) -> str | None:
    if target_field == "entity_id":
        return (ev.entity_id or ev.event_id or "").strip() or None
    val = extract_dot_value(ev.payload, target_field)
    if val is None or isinstance(val, (dict, list, bool)):
        return None
    s = str(val).strip()
    return s or None


def _domain_allowed(domain: str, allowed_domains: Sequence[str] | None) -> bool:
    return allowed_domains is None or domain in set(allowed_domains)


def _format_target_item(
    key: str,
    ev: EventRecord,
    *,
    display_fields: Sequence[str],
    privacy_floor: PrivacyLevel,
    matched: bool = False,
) -> dict[str, Any]:
    if privacy_floor >= PrivacyLevel.L2_AGGREGATE:
        out: dict[str, Any] = {
            "key": key,
            "entity_id": ev.entity_id or ev.event_id,
            "domain": ev.domain,
            "kind": ev.event_type,
        }
        if matched:
            out["matched"] = True
        return out

    compact_data: dict[str, Any] = {}
    if display_fields:
        for fpath in display_fields:
            top = fpath.split(".", 1)[0].lower()
            if privacy_floor > PrivacyLevel.L0_LOCAL_ONLY and top in _SENSITIVE_KEYS:
                continue
            val = extract_dot_value(ev.payload, fpath)
            if val is not None:
                compact_data[fpath] = val
    else:
        for k, v in (ev.payload or {}).items():
            if privacy_floor > PrivacyLevel.L0_LOCAL_ONLY and k.lower() in _SENSITIVE_KEYS:
                continue
            if not isinstance(v, (dict, list)):
                compact_data[k] = v

    out = {
        "key": key,
        "entity_id": ev.entity_id or ev.event_id,
        "domain": ev.domain,
        "kind": ev.event_type,
        "summary": (ev.text_summary or "")[:180],
    }
    if compact_data:
        out["data"] = compact_data
    if matched:
        out["matched"] = True
    return out


def _target_specs(default_domain: str, rel: TableRelation) -> list[tuple[str, str, str]]:
    """Return ordered list of (domain, kind, target_field) starting with primary target then fallbacks."""
    primary_dom, primary_kind = parse_table_ref(default_domain, rel.target_table)
    specs = [(primary_dom, primary_kind, rel.target_field)]
    fb_field = rel.fallback_field or rel.target_field
    for fb in rel.fallback_tables:
        fb_dom, fb_kind = parse_table_ref(default_domain, fb)
        specs.append((fb_dom, fb_kind, fb_field))
    return specs


def lookup_target_records_by_keys(
    index: SQLiteReadIndex,
    default_domain: str,
    rel: TableRelation,
    keys: Iterable[str],
    *,
    archive_version: int,
    max_privacy_level: PrivacyLevel,
    allowed_domains: Sequence[str] | None = None,
    scan_limit: int = 5000,
) -> dict[str, EventRecord]:
    """Batch-resolve target records for `keys` across primary and fallback tables (zero N+1)."""
    wanted = {str(k).strip() for k in keys if str(k).strip()}
    if not wanted:
        return {}

    resolved: dict[str, EventRecord] = {}
    remaining = set(wanted)
    for dom, kind, field in _target_specs(default_domain, rel):
        if not remaining or not _domain_allowed(dom, allowed_domains):
            continue
        rows, _, _ = index.query_records(
            domains=[dom],
            event_type=kind,
            roles=None,
            archive_version=archive_version,
            max_privacy_level=max_privacy_level,
            limit=scan_limit,
            count_total=False,
        )
        for ev in rows:
            tkey = _target_key_of(ev, field)
            if tkey and tkey in remaining:
                resolved[tkey] = ev
                remaining.discard(tkey)
                if not remaining:
                    break
    return resolved


def _record_matches_terms(ev: EventRecord, terms: Sequence[str]) -> bool:
    if not terms:
        return True
    hay_parts = [ev.entity_id or "", ev.text_summary or "", " ".join(ev.tags or [])]
    for k, v in (ev.payload or {}).items():
        if isinstance(v, (str, int, float)):
            hay_parts.append(str(v))
        elif isinstance(v, list):
            hay_parts.extend(str(x) for x in v if isinstance(x, (str, int, float)))
        elif isinstance(v, Mapping):
            for sk, sv in v.items():
                if isinstance(sv, (str, int, float)):
                    hay_parts.append(str(sv))
    hay = " ".join(hay_parts).lower()
    return all(t in hay for t in terms)


def _record_matches_where(ev: EventRecord, where: Mapping[str, Any]) -> bool:
    for field, expected in where.items():
        actual = extract_dot_value(ev.payload, field)
        if isinstance(expected, str) and isinstance(actual, str):
            if actual.strip().lower() != expected.strip().lower():
                return False
        elif isinstance(actual, list):
            if expected not in actual:
                return False
        elif actual != expected:
            return False
    return True


def find_matching_target_keys(
    index: SQLiteReadIndex,
    default_domain: str,
    rel: TableRelation,
    *,
    related_query: str | None = None,
    related_where: Mapping[str, Any] | None = None,
    archive_version: int,
    max_privacy_level: PrivacyLevel,
    allowed_domains: Sequence[str] | None = None,
    scan_limit: int = 5000,
) -> dict[str, EventRecord]:
    """Find target records matching multi-term `related_query` and/or `related_where`."""
    terms = [t.strip().lower() for t in (related_query or "").split() if t.strip()]
    has_where = bool(related_where)
    if not terms and not has_where:
        return {}

    matched: dict[str, EventRecord] = {}
    for dom, kind, field in _target_specs(default_domain, rel):
        if not _domain_allowed(dom, allowed_domains):
            continue
        rows, _, _ = index.query_records(
            domains=[dom],
            event_type=kind,
            roles=None,
            archive_version=archive_version,
            max_privacy_level=max_privacy_level,
            limit=scan_limit,
            count_total=False,
        )
        for ev in rows:
            if has_where and not _record_matches_where(ev, related_where or {}):
                continue
            if terms and not _record_matches_terms(ev, terms):
                continue
            tkey = _target_key_of(ev, field)
            if tkey and tkey not in matched:
                matched[tkey] = ev
    return matched


def expand_serialized_records(
    index: SQLiteReadIndex,
    rows: list[dict[str, Any]],
    *,
    schemas_by_id: Mapping[str, RegisteredTable],
    archive_version: int,
    max_privacy_level: PrivacyLevel,
    allowed_domains: Sequence[str] | None = None,
    matched_keys_by_rel: Mapping[tuple[str, str], set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Attach `resolved_relations` to serialized records in batch (zero N+1, never mutates raw data)."""
    if not rows or not schemas_by_id:
        return rows

    # Pass 1: collect all needed lookup keys per (table_id, rel_name)
    needed: dict[tuple[str, str], tuple[RegisteredTable, TableRelation, set[str]]] = {}
    row_keys: list[dict[str, list[str]]] = []
    for row in rows:
        dom = str(row.get("domain") or "")
        kind = str(row.get("kind") or row.get("event_type") or "")
        tid = f"{dom}/{kind}"
        tbl = schemas_by_id.get(tid)
        payload = row.get("data") if isinstance(row.get("data"), Mapping) else row.get("payload")
        if tbl is None or not tbl.definition.relations or not isinstance(payload, Mapping):
            row_keys.append({})
            continue
        extracted: dict[str, list[str]] = {}
        for rname, rel in tbl.definition.relations.items():
            vals = extract_path_values(payload, rel.source_path)
            if vals:
                extracted[rname] = vals
                bucket = needed.setdefault((tid, rname), (tbl, rel, set()))
                bucket[2].update(vals)
        row_keys.append(extracted)

    if not needed:
        return rows

    # Pass 2: batch-resolve all target records once per relation
    resolved_cache: dict[tuple[str, str], dict[str, EventRecord]] = {}
    for (tid, rname), (tbl, rel, key_set) in needed.items():
        resolved_cache[(tid, rname)] = lookup_target_records_by_keys(
            index,
            tbl.domain,
            rel,
            key_set,
            archive_version=archive_version,
            max_privacy_level=max_privacy_level,
            allowed_domains=allowed_domains,
        )

    # Pass 3: attach compact resolved_relations onto each row
    for row, extracted in zip(rows, row_keys):
        if not extracted:
            continue
        dom = str(row.get("domain") or "")
        kind = str(row.get("kind") or row.get("event_type") or "")
        tid = f"{dom}/{kind}"
        tbl = schemas_by_id[tid]
        out_rels: dict[str, list[dict[str, Any]]] = {}
        for rname, vals in extracted.items():
            rel = tbl.definition.relations[rname]
            targets = resolved_cache.get((tid, rname), {})
            mset = (matched_keys_by_rel or {}).get((tid, rname), set())
            items: list[dict[str, Any]] = []
            for key in vals:
                ev = targets.get(key)
                if ev is None:
                    continue
                items.append(
                    _format_target_item(
                        key,
                        ev,
                        display_fields=rel.display_fields,
                        privacy_floor=max_privacy_level,
                        matched=key in mset,
                    )
                )
            if items:
                out_rels[rname] = items
        if out_rels:
            row["resolved_relations"] = out_rels
    return rows


def reverse_search_via_relations(
    index: SQLiteReadIndex,
    *,
    schemas: Sequence[RegisteredTable],
    related_query: str | None = None,
    related_where: Mapping[str, Any] | None = None,
    relation_name: str | None = None,
    roles: list[Any] | None = None,
    exclude_tables: list[tuple[str, str]] | None = None,
    start: Any = None,
    end: Any = None,
    time_windows: Any = None,
    tags: list[str] | None = None,
    archive_version: int,
    max_privacy_level: PrivacyLevel,
    allowed_domains: Sequence[str] | None = None,
    limit: int = 20,
    scan_limit: int = 2048,
) -> tuple[list[EventRecord], dict[tuple[str, str], set[str]]]:
    """Find source records referencing target records that match `related_query` / `related_where`."""
    excl = set(exclude_tables or [])
    candidate_rels: list[tuple[RegisteredTable, str, TableRelation, set[str]]] = []
    matched_keys_by_rel: dict[tuple[str, str], set[str]] = {}

    for tbl in schemas:
        if not tbl.definition.relations:
            continue
        if (tbl.domain, tbl.kind) in excl:
            continue
        if not _domain_allowed(tbl.domain, allowed_domains):
            continue
        for rname, rel in tbl.definition.relations.items():
            if relation_name and rname != relation_name:
                continue
            hits = find_matching_target_keys(
                index,
                tbl.domain,
                rel,
                related_query=related_query,
                related_where=related_where,
                archive_version=archive_version,
                max_privacy_level=max_privacy_level,
                allowed_domains=allowed_domains,
            )
            if hits:
                kset = set(hits.keys())
                candidate_rels.append((tbl, rname, rel, kset))
                matched_keys_by_rel[(f"{tbl.domain}/{tbl.kind}", rname)] = kset

    if not candidate_rels:
        return [], {}

    # Group candidate relations by source table so each source table is scanned at most once
    by_table: dict[tuple[str, str], list[tuple[TableRelation, set[str]]]] = {}
    for tbl, _rname, rel, kset in candidate_rels:
        by_table.setdefault((tbl.domain, tbl.kind), []).append((rel, kset))

    matched_events: list[EventRecord] = []
    seen_eids: set[str] = set()
    for (dom, kind), rel_checks in by_table.items():
        rows, _, _ = index.query_records(
            domains=[dom],
            event_type=kind,
            roles=roles,
            start=start,
            end=end,
            time_windows=time_windows,
            tags=tags,
            archive_version=archive_version,
            max_privacy_level=max_privacy_level,
            sort="-occurred_at",
            limit=scan_limit,
            count_total=False,
        )
        for ev in rows:
            eid = ev.entity_id or ev.event_id
            if eid in seen_eids:
                continue
            for rel, kset in rel_checks:
                vals = extract_path_values(ev.payload, rel.source_path)
                if any(v in kset for v in vals):
                    matched_events.append(ev)
                    seen_eids.add(eid)
                    break

    matched_events.sort(key=lambda e: (e.event_time_start, e.entity_id or e.event_id), reverse=True)
    return matched_events[:limit], matched_keys_by_rel
