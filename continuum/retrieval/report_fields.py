"""Find common dimensions in installed, authorized table contracts."""

import re
from collections import defaultdict
from typing import NamedTuple

from continuum.domain.table_schema import RegisteredTable
from continuum.retrieval.relations import Link


class Route(NamedTuple):
    key: str
    links: tuple[Link, ...] = ()


class ReportError(ValueError):
    """A report needs a more specific question or a declared mapping."""


_SUBJECTS = {"project": "项目", "task": "任务", "todo": "任务", "customer": "客户", "client": "客户",
             "account": "账户", "category": "分类", "team": "团队", "member": "成员", "department": "部门"}
_SUFFIX = re.compile(r"(?:_?(?:id|code|name|key)|编号|编码|名称|别名)$", re.I)


def subject(name: str) -> str:
    name = _SUFFIX.sub("", name).casefold()
    return _SUBJECTS.get(name, _SUBJECTS.get(name.removesuffix("s"), name))


def table_subjects(table: RegisteredTable) -> set[str]:
    names = [table.kind, table.definition.data_schema.get("title", "")]
    if table.kind in ("entry", "record", "item", "row"):
        names.append(table.domain)
    return {subject(name) for name in names if name and subject(name)}


def fields(table: RegisteredTable, types: set[str]):
    for key, spec in table.definition.data_schema["properties"].items():
        if not isinstance(spec, dict):
            continue
        declared = spec.get("type")
        if types.intersection(declared if isinstance(declared, list) else [declared]):
            yield key, spec


def label_field(table: RegisteredTable) -> str:
    props = table.definition.data_schema["properties"]
    return next((key for key in ("name", "title", "名称", "标题") if key in props), "$id")


def _match(table: RegisteredTable) -> tuple[str, ...]:
    names = table_subjects(table)
    keys = [key for key, _ in fields(table, {"string", "integer", "array"})
            if key.casefold() in ("id", "code", "key", "name", "title", "aliases", "alias", "编号", "名称", "别名")
            or subject(key) in names]
    return ("$id", *keys)


def routes(tables: list[RegisteredTable], dimension: str, preferred: dict) -> tuple[dict, str | None]:
    """Propagate known routes backwards through unique foreign keys, one hop at a time."""
    by_name = defaultdict(list)
    for table in tables:
        for name in table_subjects(table):
            by_name[name].append((table.domain, table.kind))
    targets = by_name[dimension]
    if len(targets) > 1:
        raise ReportError(f"有多个{dimension}主表，请限定档案库。")
    target = targets[0] if targets else None
    catalog = {(t.domain, t.kind): t for t in tables}
    found = {}
    pending = defaultdict(list)
    for source, table in catalog.items():
        if source == target:
            found[source] = {Route("$id", (Link(domain=table.domain, kind=table.kind),))}
            continue
        if source in preferred:
            found[source] = preferred[source]
            continue
        direct = set()
        for key, spec in fields(table, {"string", "integer"}):
            names = {subject(key), subject(spec.get("title", ""))}
            if key in table.definition.search_fields:
                names.add(subject(table.definition.search_fields[key].description))
            ref = table.definition.references.get(key)
            if ref:
                destination = (table.domain, ref)
            elif dimension in names:
                destination = target
            else:
                choices = {item for name in names for item in by_name.get(name, []) if item != source}
                if len(choices) != 1:
                    continue
                destination, = choices
            if destination == target:
                links = ()
                if target:
                    match = ("$id",) if ref else _match(catalog[target])
                    links = (Link(domain=target[0], kind=target[1], match=match),)
                direct.add(Route(key, links))
            elif target and destination in catalog:
                pending[source].append((key, destination, ref))
        if direct:
            found[source] = direct

    while pending:
        next_level = {}
        for source, edges in pending.items():
            if source in found:
                continue
            choices = set()
            for key, destination, ref in edges:
                for route in found.get(destination, ()):
                    match = ("$id",) if ref else _match(catalog[destination])
                    step = Link(domain=destination[0], kind=destination[1], match=match, value=route.key)
                    choices.add(Route(key, (step, *route.links)))
                    if len(choices) > 1:
                        break
            if choices:
                next_level[source] = choices
        if not next_level:
            break
        found.update(next_level)
    return found, label_field(catalog[target]) if target else None
