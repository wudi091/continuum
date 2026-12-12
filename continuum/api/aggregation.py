"""Group metrics from independent App tables at a single archive version."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from heapq import merge
from itertools import chain
from math import isfinite
from operator import ge, gt, le, lt
from statistics import mean, median
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from continuum.domain.models import AppClientRecord, EventRecord
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.retrieval.calendar import search_bound, search_timezone
from continuum.retrieval.relations import Issue, Link, Relations, record_value


class Metric(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    domain: str = Field(min_length=1, max_length=64)
    kind: str = Field(min_length=1, max_length=64)
    op: Literal["count", "sum", "avg", "min", "max"]
    field: str | None = Field(default=None, min_length=1, description="Numeric path in record data")
    group_by: str | None = Field(default=None, min_length=1, description="Shared key in this table's data")
    links: list[Link] = Field(default_factory=list, description="Follow the group key to a common entity table.")
    where: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_measure(self):
        if (self.op == "count") != (self.field is None):
            raise ValueError("count takes no field; other operations require a numeric field")
        if self.links and (not self.group_by or self.links[-1].value != "$id"):
            raise ValueError("Linked metrics need a group_by key and must end at an entity ID")
        return self

    def input_value(self, row: dict) -> int | float | None:
        value = 1 if self.field is None else record_value(row, self.field)
        return value if type(value) in (int, float) else None


class DetailPage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str | int | bool | None = None
    keys: list[str | int | bool] | None = Field(default=None, min_length=1, max_length=50)
    issue: Issue | None = None
    before: tuple[datetime, str] | None = None
    limit: int = Field(default=30, ge=1, le=200)


class Ratio(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    numerator: str
    denominator: str
    factor: float = 1

    def result(self, values: dict) -> dict:
        top, bottom = values[self.numerator], values[self.denominator]
        missing = top["missing"] + bottom["missing"]
        result = {"value": None, "missing": missing, "count": top["count"] + bottom["count"],
                  "numerator": top["value"], "denominator": bottom["value"]}
        if missing:
            result["reason"] = "missing_values"
        elif bottom["value"] is None:
            result["reason"] = "no_denominator"
        elif bottom["value"] == 0:
            result["reason"] = "zero_denominator"
        elif top["value"] is None:
            result["reason"] = "no_numerator"
        else:
            value = float(Decimal(str(top["value"])) * Decimal(str(self.factor)) / Decimal(str(bottom["value"])))
            if not isfinite(value):
                raise ValueError("Ratio exceeds the supported numeric range")
            result["value"] = value
        return result


class PeerFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statistic: Literal["median", "mean"]
    conditions: dict[str, Literal["gt", "lt", "gte", "lte"]] = Field(min_length=1)

    def apply(self, rows, counts):
        # Use one complete cohort for every metric, before thresholds, ranking or pagination.
        complete = [row for row in rows if all("reason" not in row["metrics"][k] for k in self.conditions)]
        counts["incomplete"] += len(rows) - len(complete)
        info = {"population": len(complete), "thresholds": {}}
        if len(complete) < 2:
            return [], info
        statistic = median if self.statistic == "median" else mean
        operators = {"gt": gt, "lt": lt, "gte": ge, "lte": le}
        matched = complete
        for name, op in self.conditions.items():
            def value(row):
                return Fraction(str(row["metrics"][name]["value"]))

            threshold = statistic(value(row) for row in complete)
            info["thresholds"][name] = int(threshold) if threshold.denominator == 1 else float(threshold)
            matched = [row for row in matched if operators[op](value(row), threshold)]
        counts["rejected"] += len(complete) - len(matched)
        return matched, info


class AggregateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metrics: dict[str, Metric] = Field(min_length=1)
    ratios: dict[str, Ratio] = Field(default_factory=dict)
    having: dict[str, dict[Literal["gt", "gte", "eq", "lt", "lte"], int | float]] = Field(default_factory=dict)
    relative: PeerFilter | None = None
    include_groups: list[str] = Field(default_factory=list)
    exclude_groups: list[str] = Field(default_factory=list)
    entity_label: str | None = Field(default=None, min_length=1, description="Display field on the final entity table")
    start: str | None = None
    end: str | None = None
    timezone: str = "UTC"
    version: int | None = Field(default=None, ge=0)
    details: DetailPage | None = Field(default=None, description="Return a group or issue's source records, newest first")

    @model_validator(mode="after")
    def validate_groups(self):
        if self.metrics.keys() & self.ratios.keys() or any(
            r.numerator not in self.metrics or r.denominator not in self.metrics for r in self.ratios.values()
        ):
            raise ValueError("Ratios must use two existing base metrics and have a distinct name")
        if self.having.keys() - self.metrics.keys() - self.ratios.keys():
            raise ValueError("Unknown measure in group filter")
        if len({metric.group_by is None for metric in self.metrics.values()}) > 1:
            raise ValueError("Specify group_by for every metric or omit it for all metrics")
        destinations = {(m.links[-1].domain, m.links[-1].kind) if m.links else None for m in self.metrics.values()}
        if len(destinations) != 1 or (self.entity_label and None in destinations):
            raise ValueError("All linked metrics must resolve to the same entity table")
        grouped = next(iter(self.metrics.values())).group_by is not None
        if self.relative and (not grouped or self.relative.conditions.keys() - self.metrics.keys() - self.ratios.keys()):
            raise ValueError("Relative comparisons require known, grouped measures")
        if not grouped and (self.include_groups or self.exclude_groups):
            raise ValueError("Selecting groups requires a group key")
        if self.details:
            selectors = [self.details.key, self.details.keys, self.details.issue]
            if grouped and selectors.count(None) != 2:
                raise ValueError("Grouped details require one selector: key, keys or issue")
            if not grouped and any(value is not None for value in selectors):
                raise ValueError("Ungrouped details do not take a key or issue")
        return self

    def domains(self) -> list[str]:
        domains = {metric.domain for metric in self.metrics.values()}
        domains.update(link.domain for metric in self.metrics.values() for link in metric.links)
        return sorted(domains)


@dataclass
class _Measure:
    count: int = 0
    missing: int = 0
    value: int | float | Decimal | None = None
    examples: list[str] = field(default_factory=list)

    def add(self, metric: Metric, row: dict) -> None:
        value = metric.input_value(row)
        if value is None:
            self.missing += 1
            return
        # Accumulate fractional amounts in base 10 and round only when returning a JSON number.
        if type(value) is float and metric.op in ("sum", "avg"):
            value = Decimal(str(value))
        self.count += 1
        if metric.op in ("min", "max"):
            if self.value is not None:
                if (metric.op == "min" and value > self.value) or (metric.op == "max" and value < self.value):
                    return
                if value != self.value:
                    self.examples.clear()
            self.value = value
        else:
            self.value = value if self.value is None else self.value + value
        if len(self.examples) < 3:
            self.examples.append(row["event_id"])

    def result(self, op: str) -> dict:
        value = self.count if op == "count" else self.value
        if op == "avg" and self.count:
            value = Decimal(value) / self.count
        if isinstance(value, Decimal):
            value = float(value)
            if not isfinite(value):
                raise ValueError("Aggregate exceeds the supported numeric range")
        result = {"value": value, "count": self.count, "missing": self.missing, "sample_event_ids": self.examples}
        if self.missing:
            result["reason"] = "missing_values"
        elif value is None:
            result["reason"] = "no_data"
        return result


def aggregate(index: SQLiteReadIndex, req: AggregateRequest, client: AppClientRecord,
              project: Callable[[EventRecord, AppClientRecord], tuple[dict, int]]) -> dict:
    zone = search_timezone(req.timezone)
    start = search_bound(req.start, zone, upper=False)
    end = search_bound(req.end, zone, upper=True)
    if start and end and start > end:
        raise ValueError("Invalid time range")
    current = index.get_active_version()
    version = current if req.version is None else req.version
    if version > current:
        raise ValueError("Requested archive version does not exist")

    sources = {}
    for name, metric in req.metrics.items():
        sources.setdefault((metric.domain, metric.kind), {})[name] = metric
    links = (link for metric in req.metrics.values() for link in metric.links)
    relations = Relations(index, links, version, client, project, req.entity_label)
    final_links = {m.links[-1] for m in req.metrics.values() if m.links}
    include = relations.select_groups(req.include_groups, final_links)
    exclude = relations.select_groups(req.exclude_groups, final_links)
    labels = {}
    issues = defaultdict(int)
    grouped = next(iter(req.metrics.values())).group_by is not None
    groups = defaultdict(lambda: defaultdict(_Measure))
    if not grouped:
        groups[(type(None), None)] = defaultdict(_Measure)
    ungrouped = dict.fromkeys(req.metrics, 0)
    coverage = {name: {"filtered": 0, "excluded_groups": 0, "included": 0, "missing": 0} for name in req.metrics}
    redactions = relations.redactions
    details = req.details
    selected = {(type(k), k) for k in details.keys or [details.key]} if details else set()
    paging = {"before": details.before, "batch_size": max(32, details.limit + 1)} if details else {}
    streams = (index.iter_metric_records(domain, kind, version, client.max_privacy_level, start, end, **paging)
               for domain, kind in sources)
    # Only detail pages need global ordering. Totals can release each table's batch before opening the next.
    events = (merge(*streams, key=lambda ev: (ev.event_time_start, ev.event_id), reverse=True)
              if details else chain.from_iterable(streams))
    records = []
    next_cursor = None
    for event in events:
        row, hidden = project(event, client)
        redactions += hidden
        data = row["data"]
        matched = {}
        provenance = {}
        record_issues = set()
        for name, metric in sources[event.domain, event.event_type].items():
            if metric.where and not index._matches_where(data, metric.where):
                coverage[name]["filtered"] += 1
                continue
            key = None
            issue = None
            path = []
            if metric.group_by:
                key, path, issue = relations.resolve(record_value(row, metric.group_by), metric.links)
            if not issue and ((include and key not in include) or key in exclude):
                coverage[name]["excluded_groups"] += 1
                continue
            if details:
                if issue != details.issue or (type(key), key) not in selected:
                    continue
                matched[name] = key
                if path:
                    provenance[name] = [
                        {"domain": link.domain, "kind": link.kind, "matched_by": target.matched_by, "value": target.value,
                         "entity_id": target.entity_id, "event_id": target.event_id}
                        for link, target in zip(metric.links, path)
                    ]
            elif issue:
                ungrouped[name] += 1
                record_issues.add(issue)
            else:
                if path and path[-1].label:
                    labels[key] = path[-1].label
                groups[(type(key), key)][name].add(metric, row)
        # Count each source once per reason, in agreement with the detail page.
        for issue in record_issues:
            issues[issue] += 1
        if matched:
            if len(records) == details.limit:
                next_cursor = (records[-1]["occurred_at"], records[-1]["event_id"])
                break
            missing = [name for name in matched if req.metrics[name].input_value(row) is None]
            records.append({**row, "metrics": list(matched), **({"missing_metrics": missing} if missing else {}),
                            **({"links": provenance} if provenance else {}),
                            **({"group_keys": matched} if details.keys else {})})
    if details:
        index.record_audit(caller=f"app:{client.app_id}", tool_name="http:records.aggregate.details",
                           archive_version=version, max_privacy_level=client.max_privacy_level,
                           returned_ids=[record["event_id"] for record in records], redacted_count=redactions)
        return {"archive_version": version, "records": records, "next_cursor": next_cursor}
    rows = []
    empty = _Measure()
    group_filter = {"incomplete": 0, "rejected": 0}
    for key_type, key in sorted(groups, key=lambda item: (item[0].__name__, item[1])):
        group = groups[key_type, key]
        values = {name: group.get(name, empty).result(metric.op) for name, metric in req.metrics.items()}
        for name, measure in group.items():
            coverage[name]["included"] += measure.count
            coverage[name]["missing"] += measure.missing
        values.update({name: ratio.result(values) for name, ratio in req.ratios.items()})
        rows.append({"key": key, "metrics": values, **({"label": labels[key]} if key in labels else {})})
    extra = {}
    if req.relative:
        rows, extra["benchmark"] = req.relative.apply(rows, group_filter)
    if req.having:
        selected_rows = []
        for row in rows:
            values = row["metrics"]
            if any("reason" in values[name] for name in req.having):
                group_filter["incomplete"] += 1
            elif not index._matches_where({k: v["value"] for k, v in values.items()}, req.having):
                group_filter["rejected"] += 1
            else:
                selected_rows.append(row)
        rows = selected_rows
    index.record_audit(caller=f"app:{client.app_id}", tool_name="http:records.aggregate",
                       archive_version=version, max_privacy_level=client.max_privacy_level,
                       returned_ids=list(dict.fromkeys(eid for row in rows for cell in row["metrics"].values()
                                                      for eid in cell.get("sample_event_ids", ()))),
                       redacted_count=redactions)
    return {"archive_version": version, "groups": rows, "ungrouped": ungrouped, "issues": dict(issues),
            "coverage": coverage, "group_filter": group_filter, **extra}
